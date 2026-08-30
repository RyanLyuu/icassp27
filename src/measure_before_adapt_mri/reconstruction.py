"""Model-neutral reconstruction contracts used by the benefit study."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from torch import Tensor, nn

__all__ = ["ReconstructionModel", "ReconstructionOutput"]


@dataclass(frozen=True, slots=True)
class ReconstructionOutput:
    """One differentiable multi-coil reconstruction output."""

    complex_image: Tensor
    magnitude_image: Tensor
    sensitivity_maps: Tensor

    def __post_init__(self) -> None:
        if not self.complex_image.is_complex() or self.complex_image.ndim != 3:
            raise ValueError("complex_image must have shape [slices, height, width]")
        if self.magnitude_image.shape != self.complex_image.shape:
            raise ValueError("magnitude_image must match complex_image shape")
        if self.magnitude_image.is_complex():
            raise TypeError("magnitude_image must be real")
        expected_sensitivity_shape = (
            self.complex_image.shape[0],
            self.sensitivity_maps.shape[-3],
            self.complex_image.shape[-2],
            self.complex_image.shape[-1],
        )
        if self.sensitivity_maps.shape != expected_sensitivity_shape:
            raise ValueError("sensitivity_maps must have shape [slices, coils, height, width]")
        if not self.sensitivity_maps.is_complex():
            raise TypeError("sensitivity_maps must be complex")


class ReconstructionModel(Protocol):
    """Protocol implemented by a standard reconstruction-backbone adapter."""

    def __call__(self, acquired_kspace: Tensor, mask: Tensor) -> ReconstructionOutput: ...


def require_module(model: ReconstructionModel) -> nn.Module:
    if not isinstance(model, nn.Module):
        raise TypeError("reconstruction model must also be torch.nn.Module")
    return model
