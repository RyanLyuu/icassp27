"""Operator-initialization systems and adaptation bridge for SafeTTA-MRI."""

from __future__ import annotations

from typing import Protocol

import torch
from torch import Tensor, nn

from safetta_mri.conditioning import Metadata, SamplingOperatorEncoder
from safetta_mri.model import CompactConditionedVarNet

__all__ = [
    "CapacityMatchedGlobalInitializer",
    "ConditionedReconstructionSystem",
    "FixedDescriptorOperatorInitializer",
    "LatentReconstructionAdapter",
    "OperatorInitializer",
    "RACSOnlyOperatorInitializer",
    "SpatialOperatorInitializer",
]


class OperatorInitializer(Protocol):
    """Common initializer boundary used by core and extension systems."""

    latent_dim: int

    def __call__(
        self,
        full_mask: Tensor,
        effective_acceleration: Metadata,
        acs_fraction: Metadata,
    ) -> Tensor: ...


class SpatialOperatorInitializer(nn.Module):
    """Initialize the latent from the realized full spatial sampling operator."""

    def __init__(self, encoder: SamplingOperatorEncoder | None = None) -> None:
        super().__init__()
        self.encoder = encoder or SamplingOperatorEncoder()
        self.latent_dim = self.encoder.latent_dim

    def forward(
        self,
        full_mask: Tensor,
        effective_acceleration: Metadata,
        acs_fraction: Metadata,
    ) -> Tensor:
        return self.encoder(full_mask, effective_acceleration, acs_fraction)


class FixedDescriptorOperatorInitializer(nn.Module):
    """Architecture/raw-parameter-count control using one fixed operator descriptor.

    This control contains exactly the same :class:`SamplingOperatorEncoder` architecture as
    :class:`SpatialOperatorInitializer`.  Instead of encoding the realized operator, it encodes
    a registered, versioned Cartesian descriptor for every sample.  Consequently, the two
    controls match in raw parameter count and module architecture while this initializer is
    invariant to realized mask values and metadata.

    Only the leading shape and device of ``full_mask`` cross this control boundary.  The
    realized mask values and the two realized metadata arguments are deliberately not read.
    """

    FIXED_DESCRIPTOR_NAME = "cartesian_stride4_acs4_width64"
    FIXED_DESCRIPTOR_VERSION = 1

    def __init__(self, encoder: SamplingOperatorEncoder | None = None) -> None:
        super().__init__()
        if encoder is not None and not isinstance(encoder, SamplingOperatorEncoder):
            raise TypeError("encoder must be a SamplingOperatorEncoder")
        self.encoder = encoder or SamplingOperatorEncoder()
        self.latent_dim = self.encoder.latent_dim

        descriptor_width = 64
        descriptor_acs_lines = 4
        fixed_mask = torch.zeros(descriptor_width, dtype=torch.bool)
        fixed_mask[::4] = True
        acs_start = (descriptor_width - descriptor_acs_lines) // 2
        fixed_mask[acs_start : acs_start + descriptor_acs_lines] = True

        self.register_buffer("fixed_descriptor_mask", fixed_mask, persistent=True)
        self.register_buffer(
            "fixed_descriptor_effective_acceleration",
            torch.tensor(descriptor_width / int(fixed_mask.sum().item())),
            persistent=True,
        )
        self.register_buffer(
            "fixed_descriptor_acs_fraction",
            torch.tensor(descriptor_acs_lines / descriptor_width),
            persistent=True,
        )
        self.register_buffer(
            "fixed_descriptor_version",
            torch.tensor(self.FIXED_DESCRIPTOR_VERSION, dtype=torch.int64),
            persistent=True,
        )

    def forward(
        self,
        full_mask: Tensor,
        effective_acceleration: Metadata,
        acs_fraction: Metadata,
    ) -> Tensor:
        del effective_acceleration, acs_fraction
        if not isinstance(full_mask, Tensor):
            raise TypeError("full_mask must be a torch.Tensor")
        if full_mask.ndim < 1:
            raise ValueError("full_mask must have shape [..., width]")
        if full_mask.shape[-1] < 2:
            raise ValueError("full_mask width must be at least two")
        if full_mask.numel() == 0:
            raise ValueError("full_mask must not contain an empty dimension")

        parameter_device = self.encoder.mask_cnn[0].weight.device
        if full_mask.device != parameter_device:
            raise ValueError("full_mask and initializer parameters must share a device")
        if self.fixed_descriptor_mask.device != parameter_device:
            raise RuntimeError(
                "fixed descriptor buffers and encoder parameters must share a device"
            )

        leading_shape = tuple(full_mask.shape[:-1])
        fixed_mask = self.fixed_descriptor_mask
        if leading_shape:
            fixed_mask = fixed_mask.reshape((1,) * len(leading_shape) + (-1,)).expand(
                *leading_shape, -1
            )
        return self.encoder(
            fixed_mask,
            self.fixed_descriptor_effective_acceleration,
            self.fixed_descriptor_acs_fraction,
        )


class RACSOnlyOperatorInitializer(nn.Module):
    """Encode realized ``(R_eff, ACS)`` metadata without the realized mask pattern.

    The initializer owns exactly the same :class:`SamplingOperatorEncoder` topology and
    trainable parameter shapes as :class:`SpatialOperatorInitializer`. For an observed mask
    of width ``W``, it deterministically substitutes a fully sampled Cartesian descriptor of
    width ``W``. This is a legal binary descriptor, exposes the encoder's fixed coordinate
    channel, and contains no information about the observed spatial support. The realized
    effective acceleration and ACS fraction are passed through unchanged.

    Only the shape and device of ``full_mask`` are inspected. Its values are deliberately
    unread, so this control cannot accidentally recover the observed sampling pattern.
    """

    DESCRIPTOR_NAME = "fully_sampled_cartesian_observed_width"
    DESCRIPTOR_RULE = "all_phase_encode_lines_sampled_at_observed_width"
    DESCRIPTOR_VERSION = 1

    def __init__(self, encoder: SamplingOperatorEncoder | None = None) -> None:
        super().__init__()
        if encoder is not None and not isinstance(encoder, SamplingOperatorEncoder):
            raise TypeError("encoder must be a SamplingOperatorEncoder")
        self.encoder = encoder or SamplingOperatorEncoder()
        self.latent_dim = self.encoder.latent_dim
        self.register_buffer(
            "r_acs_descriptor_version",
            torch.tensor(self.DESCRIPTOR_VERSION, dtype=torch.int64),
            persistent=True,
        )

    def forward(
        self,
        full_mask: Tensor,
        effective_acceleration: Metadata,
        acs_fraction: Metadata,
    ) -> Tensor:
        if not isinstance(full_mask, Tensor):
            raise TypeError("full_mask must be a torch.Tensor")
        if full_mask.ndim < 1:
            raise ValueError("full_mask must have shape [..., width]")
        if full_mask.shape[-1] < 2:
            raise ValueError("full_mask width must be at least two")
        if full_mask.numel() == 0:
            raise ValueError("full_mask must not contain an empty dimension")

        parameter_device = self.encoder.mask_cnn[0].weight.device
        if full_mask.device != parameter_device:
            raise ValueError("full_mask and initializer parameters must share a device")
        if self.r_acs_descriptor_version.device != parameter_device:
            raise RuntimeError(
                "R/ACS descriptor buffers and encoder parameters must share a device"
            )

        width = int(full_mask.shape[-1])
        descriptor = torch.ones(width, dtype=torch.bool, device=parameter_device)
        leading_shape = tuple(full_mask.shape[:-1])
        if leading_shape:
            descriptor = descriptor.reshape((1,) * len(leading_shape) + (-1,)).expand(
                *leading_shape, -1
            )
        return self.encoder(descriptor, effective_acceleration, acs_fraction)


# Backward-compatible import name.  The implementation is an architecture/raw-parameter-count
# control, not a claim of matched functional capacity.
CapacityMatchedGlobalInitializer = FixedDescriptorOperatorInitializer


class ConditionedReconstructionSystem(nn.Module):
    """Compose one factorial initializer with the shared compact reconstruction backbone."""

    def __init__(
        self,
        initializer: nn.Module,
        backbone: CompactConditionedVarNet | None = None,
    ) -> None:
        super().__init__()
        if not hasattr(initializer, "latent_dim"):
            raise TypeError("initializer must declare latent_dim")
        latent_dim = int(initializer.latent_dim)  # type: ignore[attr-defined]
        self.initializer = initializer
        self.backbone = backbone or CompactConditionedVarNet(latent_dim=latent_dim)
        if self.backbone.latent_dim != latent_dim:
            raise ValueError("initializer and backbone latent dimensions must match")
        self.latent_dim = latent_dim

    def operator_latent(
        self,
        full_mask: Tensor,
        effective_acceleration: Metadata,
        acs_fraction: Metadata,
    ) -> Tensor:
        """Return the selected initializer output for the observed operator metadata."""

        return self.initializer(  # type: ignore[operator]
            full_mask,
            effective_acceleration,
            acs_fraction,
        )

    def forward(
        self,
        input_kspace: Tensor,
        sensitivity_maps: Tensor,
        input_mask: Tensor,
        full_mask: Tensor,
        effective_acceleration: Metadata,
        acs_fraction: Metadata,
    ) -> Tensor:
        latent = self.operator_latent(
            full_mask,
            effective_acceleration,
            acs_fraction,
        )
        if latent.ndim == 1:
            latent = latent.unsqueeze(0)
        if latent.shape[0] == 1 and input_kspace.shape[0] != 1:
            latent = latent.expand(input_kspace.shape[0], -1)
        return self.backbone(input_kspace, sensitivity_maps, input_mask, latent)


class LatentReconstructionAdapter(nn.Module):
    """Expose a strict adaptation protocol around a frozen compact backbone.

    The full mask is checked only as measurement-free acquisition metadata. The supplied
    latent has already been initialized by the appropriate factorial initializer, and one
    volume-level vector is expanded across the slice batch.
    """

    def __init__(self, backbone: CompactConditionedVarNet) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(
        self,
        *,
        y_theta: Tensor,
        theta_mask: Tensor,
        full_mask: Tensor,
        sensitivity: Tensor,
        latent: Tensor,
    ) -> Tensor:
        if y_theta.ndim != 4:
            raise ValueError("y_theta must have shape [slices, coils, height, width]")
        if not isinstance(theta_mask, Tensor) or not isinstance(full_mask, Tensor):
            raise TypeError("theta_mask and full_mask must be tensors")
        if theta_mask.shape != full_mask.shape:
            raise ValueError("theta_mask and full_mask must have identical metadata shapes")
        if theta_mask.device != y_theta.device or full_mask.device != y_theta.device:
            raise ValueError("masks and measurements must share a device")
        theta_binary = theta_mask.to(torch.bool)
        full_binary = full_mask.to(torch.bool)
        if not torch.equal(theta_mask, theta_binary.to(theta_mask.dtype)) or not torch.equal(
            full_mask, full_binary.to(full_mask.dtype)
        ):
            raise ValueError("theta_mask and full_mask must be binary")
        if bool((theta_binary & ~full_binary).any().item()):
            raise ValueError("theta_mask must be a subset of full_mask")
        if latent.ndim != 1 or latent.shape[0] != self.backbone.latent_dim:
            raise ValueError(
                f"latent must be one volume vector of length {self.backbone.latent_dim}"
            )
        batched_latent = latent.unsqueeze(0).expand(y_theta.shape[0], -1)
        return self.backbone(y_theta, sensitivity, theta_mask, batched_latent)
