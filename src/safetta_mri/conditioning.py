"""Sampling-operator conditioning components for SafeTTA-MRI.

The encoder in this module consumes the *full* one-dimensional phase-encode
sampling mask.  Reconstruction code is responsible for keeping any held-out
measurements out of its image and data-consistency inputs; a binary mask does
not contain measured k-space values and is therefore safe to use as operator
metadata.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import prod
from numbers import Real

import torch
from torch import Tensor, nn

__all__ = [
    "BoundedFiLM",
    "OperatorConditionEncoder",
    "SamplingOperatorEncoder",
    "bounded_film",
]


OPERATOR_ENCODER_BEHAVIOR_DESCRIPTOR_VERSION = "cartesian-mask-coordinate-logr-acs-meanpool-v1"


Metadata = Tensor | Real | Sequence[Real]


def _require_positive_integer(value: int, name: str) -> None:
    """Raise ``ValueError`` unless ``value`` is a positive, non-boolean int."""

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")


def _broadcast_metadata(
    value: Metadata,
    *,
    name: str,
    leading_shape: torch.Size,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Convert operator metadata and broadcast it over mask leading axes."""

    if isinstance(value, Tensor) and value.is_complex():
        raise ValueError(f"{name} must be real-valued.")

    try:
        tensor = torch.as_tensor(value, device=device, dtype=dtype)
    except (TypeError, ValueError, RuntimeError) as error:
        raise TypeError(f"{name} must be real numeric data.") from error

    # Accept the common explicit feature form ``[..., 1]`` in addition to a
    # scalar or a tensor broadcastable to the mask's leading dimensions.
    if tensor.ndim == len(leading_shape) + 1 and tensor.shape[-1] == 1:
        tensor = tensor.squeeze(-1)

    try:
        return torch.broadcast_to(tensor, leading_shape)
    except RuntimeError as first_error:
        # For masks with multiple leading axes, a prefix-shaped tensor (for
        # example, [batch] for a [batch, slices, width] mask) is also useful.
        prefix = tuple(leading_shape[: tensor.ndim])
        if tensor.ndim <= len(leading_shape) and tuple(tensor.shape) == prefix:
            expanded_shape = tuple(tensor.shape) + (1,) * (len(leading_shape) - tensor.ndim)
            try:
                return torch.broadcast_to(tensor.reshape(expanded_shape), leading_shape)
            except RuntimeError:
                pass
        raise ValueError(
            f"{name} with shape {tuple(tensor.shape)} is not broadcastable to "
            f"mask leading shape {tuple(leading_shape)}."
        ) from first_error


class SamplingOperatorEncoder(nn.Module):
    """Encode a Cartesian sampling operator into a low-dimensional latent.

    The binary mask and its normalized phase-encode coordinates are processed
    by a small one-dimensional convolutional network.  Global average pooling
    makes the representation independent of the number of phase-encode lines.
    The pooled representation is concatenated with ``log(R_eff)`` and the ACS
    fraction before projection to the requested latent dimension.

    Parameters
    ----------
    latent_dim:
        Number of output features.  The protocol default is 32.
    hidden_channels:
        Width of both one-dimensional convolutional layers.
    kernel_size:
        Odd convolution kernel size.  Odd kernels preserve the input width
        under symmetric padding.

    Input shapes
    ------------
    full_mask:
        Binary tensor with shape ``[..., width]``.  Values must be finite and
        equal to zero or one (within floating-point tolerance).
    effective_acceleration:
        Positive finite scalar or tensor broadcastable to ``full_mask.shape[:-1]``.
    acs_fraction:
        Finite scalar or broadcastable tensor in the closed interval ``[0, 1]``.

    Returns
    -------
    Tensor
        Operator latent with shape ``[..., latent_dim]``.  A mask without
        leading axes produces a one-dimensional latent of shape ``[latent_dim]``.

    Notes
    -----
    ``effective_acceleration`` is supplied explicitly because practical masks
    can include calibration lines and rounding effects.  The encoder does not
    infer it from the nominal acceleration label.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_channels: int = 24,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        _require_positive_integer(latent_dim, "latent_dim")
        _require_positive_integer(hidden_channels, "hidden_channels")
        _require_positive_integer(kernel_size, "kernel_size")
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd; got {kernel_size}.")

        self.latent_dim = latent_dim
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.behavior_descriptor_version = OPERATOR_ENCODER_BEHAVIOR_DESCRIPTOR_VERSION
        padding = kernel_size // 2

        self.mask_cnn = nn.Sequential(
            nn.Conv1d(2, hidden_channels, kernel_size, padding=padding),
            nn.GELU(),
            nn.Conv1d(
                hidden_channels,
                hidden_channels,
                kernel_size,
                padding=padding,
            ),
            nn.GELU(),
        )
        projection_width = max(hidden_channels, latent_dim)
        self.projection = nn.Sequential(
            nn.Linear(hidden_channels + 2, projection_width),
            nn.GELU(),
            nn.Linear(projection_width, latent_dim),
        )

    def forward(
        self,
        full_mask: Tensor,
        effective_acceleration: Metadata,
        acs_fraction: Metadata,
    ) -> Tensor:
        """Return the latent representation of a full sampling mask.

        Validation is deliberately performed at this boundary so malformed
        masks or metadata cannot silently enter training or test-time
        adaptation.
        """

        if not isinstance(full_mask, Tensor):
            raise TypeError("full_mask must be a torch.Tensor.")
        if full_mask.ndim < 1:
            raise ValueError("full_mask must have shape [..., width], not a scalar.")
        if full_mask.is_complex():
            raise ValueError("full_mask must be real-valued.")
        if full_mask.shape[-1] < 2:
            raise ValueError("full_mask width must be at least two.")
        if full_mask.numel() == 0:
            raise ValueError("full_mask must not contain an empty dimension.")

        parameter = self.mask_cnn[0].weight
        mask = full_mask.to(dtype=parameter.dtype)
        if not bool(torch.isfinite(mask).all().item()):
            raise ValueError("full_mask must contain only finite values.")
        binary = torch.isclose(
            mask, torch.zeros((), device=mask.device, dtype=mask.dtype), atol=1e-6, rtol=0.0
        ) | torch.isclose(
            mask,
            torch.ones((), device=mask.device, dtype=mask.dtype),
            atol=1e-6,
            rtol=0.0,
        )
        if not bool(binary.all().item()):
            raise ValueError("full_mask values must be binary (zero or one).")

        leading_shape = full_mask.shape[:-1]
        acceleration = _broadcast_metadata(
            effective_acceleration,
            name="effective_acceleration",
            leading_shape=leading_shape,
            device=mask.device,
            dtype=parameter.dtype,
        )
        acs = _broadcast_metadata(
            acs_fraction,
            name="acs_fraction",
            leading_shape=leading_shape,
            device=mask.device,
            dtype=parameter.dtype,
        )
        if not bool(torch.isfinite(acceleration).all().item()):
            raise ValueError("effective_acceleration must contain only finite values.")
        if not bool((acceleration >= 1.0).all().item()):
            raise ValueError("effective_acceleration must be at least one.")
        if not bool(torch.isfinite(acs).all().item()):
            raise ValueError("acs_fraction must contain only finite values.")
        if not bool(((acs >= 0.0) & (acs <= 1.0)).all().item()):
            raise ValueError("acs_fraction must lie in the closed interval [0, 1].")

        width = mask.shape[-1]
        flat_count = prod(leading_shape) if leading_shape else 1
        flat_mask = mask.reshape(flat_count, width)
        ky_coordinate = torch.linspace(
            -1.0,
            1.0,
            width,
            device=mask.device,
            dtype=parameter.dtype,
        ).expand(flat_count, -1)
        mask_and_coordinate = torch.stack((flat_mask, ky_coordinate), dim=1)

        spatial_features = self.mask_cnn(mask_and_coordinate)
        pooled = spatial_features.mean(dim=-1)
        operator_metadata = torch.stack(
            (
                torch.log(acceleration.reshape(flat_count)),
                acs.reshape(flat_count),
            ),
            dim=-1,
        )
        latent = self.projection(torch.cat((pooled, operator_metadata), dim=-1))
        if not bool(torch.isfinite(latent).all().item()):
            raise RuntimeError("sampling-operator encoder produced a non-finite latent.")
        return latent.reshape((*tuple(leading_shape), self.latent_dim))


# Descriptive alias retained for method-level terminology used in the paper.
OperatorConditionEncoder = SamplingOperatorEncoder


def bounded_film(
    features: Tensor,
    gamma: Tensor,
    beta: Tensor,
    modulation_strength: float = 0.1,
) -> Tensor:
    """Apply bounded feature-wise linear modulation.

    The operation is

    ``(1 + s * tanh(gamma)) * features + s * tanh(beta)``,

    where ``s`` defaults to 0.1.  ``gamma`` and ``beta`` must already be shaped
    for PyTorch broadcasting against ``features``.
    """

    if not 0.0 < modulation_strength <= 1.0:
        raise ValueError("modulation_strength must lie in (0, 1].")
    return (
        1.0 + modulation_strength * torch.tanh(gamma)
    ) * features + modulation_strength * torch.tanh(beta)


class BoundedFiLM(nn.Module):
    """Predict and apply bounded FiLM parameters from an operator latent.

    A zero-initialized affine map makes the module exactly the identity at
    initialization.  During optimization, scale and shift changes remain
    bounded by ``modulation_strength`` through ``tanh``.

    Parameters
    ----------
    latent_dim:
        Size of the final axis of the conditioning latent.
    num_features:
        Number of feature channels to modulate.
    channel_dim:
        Channel axis in the feature tensor.  The default of 1 follows NCHW
        convolutional features.  Conditioning leading axes must match the
        feature axes preceding ``channel_dim``.
    modulation_strength:
        Maximum multiplicative deviation from one and additive shift magnitude;
        defaults to 0.1 as specified by the SafeTTA-MRI protocol.

    Examples
    --------
    For ``features`` shaped ``[batch, channels, height, width]``, pass a latent
    shaped ``[batch, latent_dim]``.  For volume/slice features shaped
    ``[batch, slices, channels, height, width]``, use ``channel_dim=2`` and a
    latent shaped ``[batch, slices, latent_dim]``.
    """

    def __init__(
        self,
        latent_dim: int,
        num_features: int,
        *,
        channel_dim: int = 1,
        modulation_strength: float = 0.1,
    ) -> None:
        super().__init__()
        _require_positive_integer(latent_dim, "latent_dim")
        _require_positive_integer(num_features, "num_features")
        if isinstance(channel_dim, bool) or not isinstance(channel_dim, int):
            raise TypeError("channel_dim must be an integer.")
        if not 0.0 < modulation_strength <= 1.0:
            raise ValueError("modulation_strength must lie in (0, 1].")

        self.latent_dim = latent_dim
        self.num_features = num_features
        self.channel_dim = channel_dim
        self.modulation_strength = float(modulation_strength)
        self.to_gamma_beta = nn.Linear(latent_dim, 2 * num_features)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Restore the exact identity-friendly FiLM initialization."""

        nn.init.zeros_(self.to_gamma_beta.weight)
        nn.init.zeros_(self.to_gamma_beta.bias)

    def forward(self, features: Tensor, latent: Tensor) -> Tensor:
        """Modulate ``features`` using FiLM parameters predicted from ``latent``."""

        if not isinstance(features, Tensor) or not isinstance(latent, Tensor):
            raise TypeError("features and latent must both be torch.Tensor objects.")
        if features.ndim < 1:
            raise ValueError("features must have at least one dimension.")

        channel_dim = self.channel_dim
        if channel_dim < 0:
            channel_dim += features.ndim
        if channel_dim < 0 or channel_dim >= features.ndim:
            raise ValueError(
                f"channel_dim {self.channel_dim} is invalid for a "
                f"{features.ndim}-dimensional feature tensor."
            )
        if features.shape[channel_dim] != self.num_features:
            raise ValueError(
                f"features has {features.shape[channel_dim]} channels at axis "
                f"{channel_dim}, expected {self.num_features}."
            )

        expected_latent_shape = (*tuple(features.shape[:channel_dim]), self.latent_dim)
        if tuple(latent.shape) != expected_latent_shape:
            raise ValueError(
                f"latent must have shape {expected_latent_shape}, got {tuple(latent.shape)}."
            )
        if latent.device != self.to_gamma_beta.weight.device:
            raise ValueError("latent and BoundedFiLM parameters must share a device.")

        affine_input = latent.to(dtype=self.to_gamma_beta.weight.dtype)
        gamma, beta = self.to_gamma_beta(affine_input).chunk(2, dim=-1)
        broadcast_shape = (
            tuple(features.shape[:channel_dim])
            + (self.num_features,)
            + (1,) * (features.ndim - channel_dim - 1)
        )
        gamma = gamma.reshape(broadcast_shape).to(dtype=features.dtype)
        beta = beta.reshape(broadcast_shape).to(dtype=features.dtype)
        return bounded_film(
            features,
            gamma,
            beta,
            modulation_strength=self.modulation_strength,
        )
