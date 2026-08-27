"""Compact sampling-conditioned unrolled reconstruction backbone.

The public reconstruction API deliberately accepts only the measurements and
mask assigned to the network/data-consistency partition.  It has no argument
for optimization- or guard-set measurements.  The full acquisition operator
may influence reconstruction only through a real-valued latent produced by the
operator encoder in :mod:`safetta_mri.conditioning`.

All image and k-space tensors use native PyTorch complex dtypes.  Learned image
regularization converts a complex image to two real channels locally, applies a
small residual CNN, and converts its correction back to a complex image.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from safetta_mri.conditioning import BoundedFiLM
from safetta_mri.operators import multi_coil_adjoint, multi_coil_forward

__all__ = [
    "CompactConditionedUnrolledSENSE",
    "CompactConditionedVarNet",
    "CompactVarNet",
    "ComplexResidualRegularizer",
    "ConditionedCascade",
    "LatentDataConsistencyStep",
    "OpCondVarNet",
]


MODEL_BEHAVIOR_DESCRIPTOR_VERSION = "compact-conditioned-unrolled-sense-behavior-v2"


def _require_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")


def _real_to_complex_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype == torch.float32:
        return torch.complex64
    if dtype == torch.float64:
        return torch.complex128
    raise TypeError(
        f"CompactConditionedVarNet parameters must use torch.float32 or torch.float64, got {dtype}."
    )


def _complex_to_two_channels(image: Tensor) -> Tensor:
    """Convert ``[B,H,W]`` complex data to contiguous ``[B,2,H,W]`` data."""

    return torch.view_as_real(image.resolve_conj()).movedim(-1, 1).contiguous()


def _two_channels_to_complex(channels: Tensor) -> Tensor:
    """Convert contiguous ``[B,2,H,W]`` real data to ``[B,H,W]`` complex data."""

    return torch.view_as_complex(channels.movedim(1, -1).contiguous())


def _canonical_input_mask(
    input_mask: Tensor,
    *,
    batch: int,
    coils: int,
    height: int,
    width: int,
    device: torch.device,
) -> Tensor:
    """Validate and expand a Cartesian input mask to Boolean ``[B,H,W]``.

    Accepted forms are a shared line mask ``[W]``, a shared spatial mask
    ``[H,W]``, per-example line masks ``[B,W]`` or ``[B,1,W]``, a spatial mask
    ``[B,H,W]``, and an explicitly singleton/identical coil form
    ``[B,1,H,W]`` or ``[B,C,H,W]``.  Coil-specific sampling patterns are
    rejected because this backbone models one Cartesian operator per example.
    """

    if not isinstance(input_mask, Tensor):
        raise TypeError("input_mask must be a torch.Tensor.")
    if input_mask.device != device:
        raise ValueError("input_mask and input_kspace must share a device.")
    if input_mask.ndim == 0:
        raise ValueError("input_mask must have at least one dimension.")
    if input_mask.is_complex():
        raise TypeError("input_mask must be Boolean or real numeric.")
    supported_non_float = input_mask.dtype == torch.bool or input_mask.dtype in {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }
    if not input_mask.dtype.is_floating_point and not supported_non_float:
        raise TypeError("input_mask must be Boolean or real numeric.")
    if input_mask.dtype.is_floating_point and not bool(torch.isfinite(input_mask).all().item()):
        raise ValueError("input_mask must contain only finite values.")
    if not bool(((input_mask == 0) | (input_mask == 1)).all().item()):
        raise ValueError("input_mask must be binary and contain only zeros and ones.")

    mask = input_mask.to(dtype=torch.bool)
    shape = tuple(mask.shape)
    if shape == (width,):
        return mask.reshape(1, 1, width).expand(batch, height, width)
    if shape == (height, width):
        return mask.unsqueeze(0).expand(batch, height, width)
    if shape == (batch, width):
        return mask.unsqueeze(1).expand(batch, height, width)
    if shape == (batch, 1, width):
        return mask.expand(batch, height, width)
    if shape == (batch, height, width):
        return mask
    if shape == (1, height, width):
        return mask.expand(batch, height, width)
    if shape == (batch, 1, height, width):
        return mask[:, 0]
    if shape == (batch, coils, height, width):
        spatial_mask = mask[:, 0]
        if not bool((mask == spatial_mask.unsqueeze(1)).all().item()):
            raise ValueError("input_mask must be identical across coils.")
        return spatial_mask
    raise ValueError(
        "input_mask has unsupported shape. Expected [W], [H,W], [B,W], "
        "[B,1,W], [B,H,W], [B,1,H,W], or [B,C,H,W] for "
        f"B={batch}, C={coils}, H={height}, W={width}; got {shape}."
    )


class ComplexResidualRegularizer(nn.Module):
    """A lightweight two-channel residual CNN with bottleneck FiLM.

    FiLM is applied explicitly after the bottleneck convolution and activation.
    The final convolution is initialized with a small standard deviation, so a
    newly constructed block is close to an identity residual update without
    disconnecting earlier layers from the first backward pass.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_channels: int = 24,
        bottleneck_channels: int = 32,
        *,
        film_strength: float = 0.1,
    ) -> None:
        super().__init__()
        _require_positive_integer(latent_dim, "latent_dim")
        _require_positive_integer(hidden_channels, "hidden_channels")
        _require_positive_integer(bottleneck_channels, "bottleneck_channels")

        self.latent_dim = latent_dim
        self.hidden_channels = hidden_channels
        self.bottleneck_channels = bottleneck_channels
        self.input_conv = nn.Conv2d(2, hidden_channels, kernel_size=3, padding=1)
        self.bottleneck_conv = nn.Conv2d(
            hidden_channels,
            bottleneck_channels,
            kernel_size=3,
            padding=1,
        )
        self.bottleneck_film = BoundedFiLM(
            latent_dim,
            bottleneck_channels,
            modulation_strength=film_strength,
        )
        self.decode_conv = nn.Conv2d(
            bottleneck_channels,
            hidden_channels,
            kernel_size=3,
            padding=1,
        )
        self.output_conv = nn.Conv2d(hidden_channels, 2, kernel_size=3, padding=1)
        self.activation = nn.GELU()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize a stable near-zero residual while retaining gradient flow."""

        for layer in (self.input_conv, self.bottleneck_conv, self.decode_conv):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.normal_(self.output_conv.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.output_conv.bias)
        self.bottleneck_film.reset_parameters()

    def forward(self, image: Tensor, operator_latent: Tensor) -> Tensor:
        """Predict a complex residual correction for ``image``."""

        if not isinstance(image, Tensor) or image.ndim != 3:
            actual = type(image).__name__ if not isinstance(image, Tensor) else tuple(image.shape)
            raise ValueError(f"image must be a tensor with shape [B,H,W], got {actual}.")
        parameter = self.input_conv.weight
        expected_complex_dtype = _real_to_complex_dtype(parameter.dtype)
        if image.dtype != expected_complex_dtype:
            raise TypeError(
                f"image dtype must be {expected_complex_dtype} for this model, got {image.dtype}."
            )
        if image.device != parameter.device:
            raise ValueError("image and regularizer parameters must share a device.")
        expected_latent_shape = (image.shape[0], self.latent_dim)
        if tuple(operator_latent.shape) != expected_latent_shape:
            raise ValueError(
                f"operator_latent must have shape {expected_latent_shape}, "
                f"got {tuple(operator_latent.shape)}."
            )

        features = self.activation(self.input_conv(_complex_to_two_channels(image)))
        bottleneck = self.activation(self.bottleneck_conv(features))
        bottleneck = self.bottleneck_film(bottleneck, operator_latent)
        decoded = self.activation(self.decode_conv(bottleneck))
        return _two_channels_to_complex(self.output_conv(decoded))


class LatentDataConsistencyStep(nn.Module):
    """Map an operator latent to a strictly positive, bounded DC step size.

    ``z=0`` yields exactly ``base_step``.  A small zero-centered weight
    initialization permits weak conditioning at construction time while keeping
    every cascade close to the same stable base step.  A sigmoid enforces the
    absolute interval ``(minimum_step, maximum_step)`` for all parameters and
    latent values.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        *,
        base_step: float = 0.1,
        minimum_step: float = 1e-4,
        maximum_step: float = 1.0,
        modulation_bound: float = 0.5,
    ) -> None:
        super().__init__()
        _require_positive_integer(latent_dim, "latent_dim")
        if not 0.0 < minimum_step < base_step < maximum_step:
            raise ValueError(
                "step bounds must satisfy 0 < minimum_step < base_step < maximum_step."
            )
        if not math.isfinite(modulation_bound) or modulation_bound <= 0.0:
            raise ValueError("modulation_bound must be positive and finite.")

        self.latent_dim = latent_dim
        self.base_step = float(base_step)
        self.minimum_step = float(minimum_step)
        self.maximum_step = float(maximum_step)
        self.modulation_bound = float(modulation_bound)
        base_fraction = (base_step - minimum_step) / (maximum_step - minimum_step)
        base_logit = math.log(base_fraction / (1.0 - base_fraction))
        self.base_logit = nn.Parameter(torch.tensor(base_logit, dtype=torch.float32))
        self.latent_projection = nn.Linear(latent_dim, 1, bias=False)
        nn.init.normal_(self.latent_projection.weight, mean=0.0, std=5e-3)

    def forward(self, operator_latent: Tensor) -> Tensor:
        """Return per-example step sizes shaped ``[B,1,1]``."""

        if not isinstance(operator_latent, Tensor) or operator_latent.ndim != 2:
            raise ValueError("operator_latent must be a tensor with shape [B,latent_dim].")
        if operator_latent.shape[-1] != self.latent_dim:
            raise ValueError(
                f"operator_latent final dimension must be {self.latent_dim}, "
                f"got {operator_latent.shape[-1]}."
            )
        if operator_latent.device != self.base_logit.device:
            raise ValueError("operator_latent and DC-step parameters must share a device.")
        if operator_latent.dtype != self.base_logit.dtype:
            raise TypeError(
                f"operator_latent dtype must be {self.base_logit.dtype}, "
                f"got {operator_latent.dtype}."
            )
        if not bool(torch.isfinite(operator_latent).all().item()):
            raise ValueError("operator_latent must contain only finite values.")

        offset = self.modulation_bound * torch.tanh(self.latent_projection(operator_latent))
        fraction = torch.sigmoid(self.base_logit + offset)
        step = self.minimum_step + (self.maximum_step - self.minimum_step) * fraction
        return step.reshape(operator_latent.shape[0], 1, 1)


class ConditionedCascade(nn.Module):
    """One masked DC gradient step followed by a conditioned residual CNN."""

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_channels: int = 24,
        bottleneck_channels: int = 32,
        *,
        film_strength: float = 0.1,
        base_dc_step: float = 0.1,
        minimum_dc_step: float = 1e-4,
        maximum_dc_step: float = 1.0,
        dc_modulation_bound: float = 0.5,
    ) -> None:
        super().__init__()
        self.dc_step = LatentDataConsistencyStep(
            latent_dim,
            base_step=base_dc_step,
            minimum_step=minimum_dc_step,
            maximum_step=maximum_dc_step,
            modulation_bound=dc_modulation_bound,
        )
        self.regularizer = ComplexResidualRegularizer(
            latent_dim,
            hidden_channels,
            bottleneck_channels,
            film_strength=film_strength,
        )

    def forward(
        self,
        image: Tensor,
        input_kspace: Tensor,
        sensitivity_maps: Tensor,
        input_mask: Tensor,
        operator_latent: Tensor,
    ) -> Tensor:
        """Apply DC first, then add the learned residual correction."""

        predicted_kspace = multi_coil_forward(image, sensitivity_maps, input_mask)
        dc_residual = predicted_kspace - input_kspace
        dc_gradient = multi_coil_adjoint(dc_residual, sensitivity_maps, input_mask)
        dc_image = image - self.dc_step(operator_latent) * dc_gradient
        return dc_image + self.regularizer(dc_image, operator_latent)


class CompactConditionedVarNet(nn.Module):
    """Compact sampling-conditioned multi-coil unrolled SENSE reconstructor.

    The historical class name is retained for checkpoint/API compatibility; it
    does not claim architectural identity with canonical End-to-End VarNet.

    Parameters default to the preregistered six-cascade, 32-dimensional latent
    backbone.  The roughly one-hundred-thousand-parameter default regularizer is
    deliberately small enough for 2-D development on an 8 GB GPU.

    Forward inputs
    --------------
    input_kspace:
        Network/DC measurements only, shape ``[B,C,H,W]``.  Entries outside
        ``input_mask`` must be exactly zero; this catches accidental passage of
        optimization or guard measurements at the API boundary.
    sensitivity_maps:
        ACS-derived complex sensitivity maps, shape ``[B,C,H,W]``.
    input_mask:
        Binary mask identifying only the network/DC measurements.  Common line
        and spatial forms are accepted and canonicalized to ``[B,H,W]``.
    operator_latent:
        Real latent with shape ``[B,latent_dim]`` derived from the *full binary
        operator mask*.  It contains no k-space measurement values.

    Returns
    -------
    Tensor
        Reconstructed complex image with shape ``[B,H,W]``.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        num_cascades: int = 6,
        hidden_channels: int = 24,
        bottleneck_channels: int = 32,
        *,
        film_strength: float = 0.1,
        base_dc_step: float = 0.1,
        minimum_dc_step: float = 1e-4,
        maximum_dc_step: float = 1.0,
        dc_modulation_bound: float = 0.5,
    ) -> None:
        super().__init__()
        _require_positive_integer(latent_dim, "latent_dim")
        _require_positive_integer(num_cascades, "num_cascades")
        _require_positive_integer(hidden_channels, "hidden_channels")
        _require_positive_integer(bottleneck_channels, "bottleneck_channels")
        if not math.isfinite(film_strength) or not 0.0 < film_strength <= 1.0:
            raise ValueError("film_strength must lie in (0, 1].")
        if not 0.0 < minimum_dc_step < base_dc_step < maximum_dc_step:
            raise ValueError(
                "DC step bounds must satisfy 0 < minimum_dc_step < base_dc_step < maximum_dc_step."
            )
        if not math.isfinite(dc_modulation_bound) or dc_modulation_bound <= 0.0:
            raise ValueError("dc_modulation_bound must be positive and finite.")
        self.latent_dim = latent_dim
        self.num_cascades = num_cascades
        self.hidden_channels = hidden_channels
        self.bottleneck_channels = bottleneck_channels
        self.film_strength = float(film_strength)
        self.base_dc_step = float(base_dc_step)
        self.minimum_dc_step = float(minimum_dc_step)
        self.maximum_dc_step = float(maximum_dc_step)
        self.dc_modulation_bound = float(dc_modulation_bound)
        self.behavior_descriptor_version = MODEL_BEHAVIOR_DESCRIPTOR_VERSION
        self.cascades = nn.ModuleList(
            [
                ConditionedCascade(
                    latent_dim,
                    hidden_channels,
                    bottleneck_channels,
                    film_strength=film_strength,
                    base_dc_step=base_dc_step,
                    minimum_dc_step=minimum_dc_step,
                    maximum_dc_step=maximum_dc_step,
                    dc_modulation_bound=dc_modulation_bound,
                )
                for _ in range(num_cascades)
            ]
        )

    def _validated_inputs(
        self,
        input_kspace: Tensor,
        sensitivity_maps: Tensor,
        input_mask: Tensor,
        operator_latent: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        """Validate the leakage-sensitive reconstruction boundary."""

        if not isinstance(input_kspace, Tensor):
            raise TypeError("input_kspace must be a torch.Tensor.")
        if input_kspace.ndim != 4:
            raise ValueError(
                f"input_kspace must have shape [B,C,H,W], got {tuple(input_kspace.shape)}."
            )
        batch, coils, height, width = input_kspace.shape
        if min(batch, coils, height, width) <= 0:
            raise ValueError("input_kspace must not contain an empty dimension.")

        parameter = self.cascades[0].regularizer.input_conv.weight
        expected_complex_dtype = _real_to_complex_dtype(parameter.dtype)
        if input_kspace.dtype != expected_complex_dtype:
            raise TypeError(
                f"input_kspace dtype must be {expected_complex_dtype} for this model, "
                f"got {input_kspace.dtype}."
            )
        if input_kspace.device != parameter.device:
            raise ValueError("input_kspace and model parameters must share a device.")
        if not bool(torch.isfinite(input_kspace).all().item()):
            raise ValueError("input_kspace must contain only finite values.")

        if not isinstance(sensitivity_maps, Tensor):
            raise TypeError("sensitivity_maps must be a torch.Tensor.")
        if tuple(sensitivity_maps.shape) != tuple(input_kspace.shape):
            raise ValueError(
                "sensitivity_maps must have the same [B,C,H,W] shape as "
                f"input_kspace; got {tuple(sensitivity_maps.shape)} and "
                f"{tuple(input_kspace.shape)}."
            )
        if sensitivity_maps.dtype != input_kspace.dtype:
            raise TypeError("sensitivity_maps and input_kspace dtypes must match.")
        if sensitivity_maps.device != input_kspace.device:
            raise ValueError("sensitivity_maps and input_kspace must share a device.")
        if not bool(torch.isfinite(sensitivity_maps).all().item()):
            raise ValueError("sensitivity_maps must contain only finite values.")

        canonical_mask = _canonical_input_mask(
            input_mask,
            batch=batch,
            coils=coils,
            height=height,
            width=width,
            device=input_kspace.device,
        )
        outside_input = input_kspace.masked_select(~canonical_mask.unsqueeze(1))
        if torch.count_nonzero(outside_input).item() != 0:
            raise ValueError(
                "input_kspace contains values outside input_mask; pass only the "
                "network/data-consistency measurement partition."
            )

        if operator_latent is not None:
            if not isinstance(operator_latent, Tensor):
                raise TypeError("operator_latent must be a torch.Tensor.")
            expected_latent_shape = (batch, self.latent_dim)
            if tuple(operator_latent.shape) != expected_latent_shape:
                raise ValueError(
                    f"operator_latent must have shape {expected_latent_shape}, "
                    f"got {tuple(operator_latent.shape)}."
                )
            if operator_latent.dtype != parameter.dtype:
                raise TypeError(
                    f"operator_latent dtype must be {parameter.dtype}, got {operator_latent.dtype}."
                )
            if operator_latent.device != input_kspace.device:
                raise ValueError("operator_latent and input_kspace must share a device.")
            if not bool(torch.isfinite(operator_latent).all().item()):
                raise ValueError("operator_latent must contain only finite values.")

        return canonical_mask, operator_latent

    def initial_reconstruction(
        self,
        input_kspace: Tensor,
        sensitivity_maps: Tensor,
        input_mask: Tensor,
    ) -> Tensor:
        """Return the masked multi-coil adjoint initialization ``A* y``."""

        canonical_mask, _ = self._validated_inputs(
            input_kspace,
            sensitivity_maps,
            input_mask,
            operator_latent=None,
        )
        return multi_coil_adjoint(input_kspace, sensitivity_maps, canonical_mask)

    def forward(
        self,
        input_kspace: Tensor,
        sensitivity_maps: Tensor,
        input_mask: Tensor,
        operator_latent: Tensor,
    ) -> Tensor:
        """Reconstruct from the network/DC partition and full-operator latent."""

        canonical_mask, validated_latent = self._validated_inputs(
            input_kspace,
            sensitivity_maps,
            input_mask,
            operator_latent,
        )
        # The non-optional forward argument guarantees this after validation.
        assert validated_latent is not None
        image = multi_coil_adjoint(input_kspace, sensitivity_maps, canonical_mask)
        for cascade in self.cascades:
            image = cascade(
                image,
                input_kspace,
                sensitivity_maps,
                canonical_mask,
                validated_latent,
            )
        return image


# Method-terminology aliases.  All names intentionally expose the same strict
# four-input reconstruction boundary.
CompactConditionedUnrolledSENSE = CompactConditionedVarNet
CompactVarNet = CompactConditionedVarNet
OpCondVarNet = CompactConditionedVarNet
