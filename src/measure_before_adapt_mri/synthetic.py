"""Non-clinical synthetic data for engineering smoke tests.

The analytic phantom and coil maps here validate tensor shapes, Fourier
operators, masking, and data-flow invariants only.  They are not patient data,
do not model scanner physics adequately, and must not be reported as paper
results or evidence of reconstruction performance.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from measure_before_adapt_mri.operators import multi_coil_forward

__all__ = [
    "SyntheticAcquisition",
    "generate_complex_phantom",
    "generate_sensitivity_maps",
    "make_synthetic_acquisition",
    "simulate_multicoil_acquisition",
]

_COMPLEX_DTYPES = (torch.complex64, torch.complex128)


@dataclass(frozen=True, slots=True)
class SyntheticAcquisition:
    """Container for one engineering-only synthetic acquisition."""

    image: Tensor
    sensitivity_maps: Tensor
    full_kspace: Tensor
    masked_kspace: Tensor
    mask: Tensor
    engineering_smoke_only: bool = True


def _coordinate_grid(
    height: int,
    width: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str | None,
) -> tuple[Tensor, Tensor]:
    y = torch.linspace(-1.0, 1.0, height, dtype=dtype, device=device)
    x = torch.linspace(-1.0, 1.0, width, dtype=dtype, device=device)
    return torch.meshgrid(y, x, indexing="ij")


def _validate_geometry(height: int, width: int) -> None:
    for value, name in ((height, "height"), (width, "width")):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value < 8:
            raise ValueError(f"{name} must be at least 8")


def _validate_complex_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype not in _COMPLEX_DTYPES:
        raise TypeError("dtype must be torch.complex64 or torch.complex128")
    return torch.float32 if dtype == torch.complex64 else torch.float64


def generate_complex_phantom(
    height: int,
    width: int,
    *,
    dtype: torch.dtype = torch.complex64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Create a normalized Shepp--Logan-style analytic complex phantom.

    A compact set of rotated ellipses defines a non-negative magnitude image;
    a smooth low-amplitude phase field makes the image genuinely complex.
    """
    _validate_geometry(height, width)
    real_dtype = _validate_complex_dtype(dtype)
    yy, xx = _coordinate_grid(height, width, dtype=real_dtype, device=device)

    # (amplitude, semi-axis-x, semi-axis-y, centre-x, centre-y, degrees)
    ellipses = (
        (1.00, 0.69, 0.92, 0.00, 0.00, 0.0),
        (-0.75, 0.64, 0.87, 0.00, -0.02, 0.0),
        (0.32, 0.11, 0.31, 0.22, 0.00, -18.0),
        (0.28, 0.16, 0.41, -0.22, 0.00, 18.0),
        (0.22, 0.21, 0.25, 0.00, 0.35, 0.0),
        (0.20, 0.046, 0.046, 0.00, 0.10, 0.0),
        (0.18, 0.046, 0.023, -0.08, -0.61, 0.0),
        (0.18, 0.023, 0.023, 0.06, -0.61, 0.0),
        (0.16, 0.023, 0.046, 0.00, -0.48, 0.0),
    )
    magnitude = torch.zeros((height, width), dtype=real_dtype, device=device)
    for amplitude, axis_x, axis_y, centre_x, centre_y, angle_degrees in ellipses:
        angle = torch.deg2rad(torch.tensor(angle_degrees, dtype=real_dtype, device=device))
        cos_angle = torch.cos(angle)
        sin_angle = torch.sin(angle)
        shifted_x = xx - centre_x
        shifted_y = yy - centre_y
        rotated_x = shifted_x * cos_angle + shifted_y * sin_angle
        rotated_y = -shifted_x * sin_angle + shifted_y * cos_angle
        inside = (rotated_x / axis_x).square() + (rotated_y / axis_y).square() <= 1.0
        magnitude = magnitude + inside.to(real_dtype) * amplitude

    magnitude = torch.clamp(magnitude, min=0.0)
    magnitude = magnitude / torch.clamp(magnitude.amax(), min=torch.finfo(real_dtype).eps)
    smooth_phase = 0.18 * xx + 0.11 * yy + 0.06 * xx * yy
    image = torch.polar(magnitude, smooth_phase)
    return image.to(dtype=dtype)


def generate_sensitivity_maps(
    num_coils: int,
    height: int,
    width: int,
    *,
    dtype: torch.dtype = torch.complex64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Create smooth analytic coil maps normalized pointwise in root-sum-square."""
    _validate_geometry(height, width)
    if isinstance(num_coils, bool) or not isinstance(num_coils, int):
        raise TypeError("num_coils must be an integer")
    if num_coils < 1:
        raise ValueError("num_coils must be at least 1")
    real_dtype = _validate_complex_dtype(dtype)
    yy, xx = _coordinate_grid(height, width, dtype=real_dtype, device=device)

    coil_indices = torch.arange(num_coils, dtype=real_dtype, device=device)
    angles = 2.0 * torch.pi * coil_indices / num_coils
    maps: list[Tensor] = []
    for angle in angles:
        centre_x = 1.25 * torch.cos(angle)
        centre_y = 1.25 * torch.sin(angle)
        squared_distance = (xx - centre_x).square() + (yy - centre_y).square()
        amplitude = torch.exp(-squared_distance / (2.0 * 0.95**2)) + 0.08
        phase = 0.35 * (xx * torch.cos(angle) + yy * torch.sin(angle)) + angle
        maps.append(torch.polar(amplitude, phase))

    sensitivity_maps = torch.stack(maps).to(dtype=dtype)
    power = sensitivity_maps.abs().square().sum(dim=0, keepdim=True)
    epsilon = torch.finfo(real_dtype).eps
    return sensitivity_maps / torch.sqrt(torch.clamp(power, min=epsilon))


def simulate_multicoil_acquisition(
    image: Tensor,
    sensitivity_maps: Tensor,
    mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return full and masked k-space using the project's forward operator."""
    if not isinstance(mask, Tensor) or mask.ndim < 1:
        raise TypeError("mask must be a torch.Tensor with at least one dimension")
    full_mask = torch.ones_like(mask, dtype=torch.bool)
    full_kspace = multi_coil_forward(image, sensitivity_maps, full_mask)
    masked_kspace = multi_coil_forward(image, sensitivity_maps, mask)
    return full_kspace, masked_kspace


def make_synthetic_acquisition(
    height: int,
    width: int,
    num_coils: int,
    mask: Tensor,
    *,
    dtype: torch.dtype = torch.complex64,
    device: torch.device | str | None = None,
) -> SyntheticAcquisition:
    """Build a complete, deterministic engineering-only synthetic case."""
    image = generate_complex_phantom(height, width, dtype=dtype, device=device)
    sensitivity_maps = generate_sensitivity_maps(
        num_coils, height, width, dtype=dtype, device=device
    )
    if mask.device != image.device:
        raise ValueError(
            f"mask device ({mask.device}) must match requested data device ({image.device})"
        )
    full_kspace, masked_kspace = simulate_multicoil_acquisition(image, sensitivity_maps, mask)
    return SyntheticAcquisition(
        image=image,
        sensitivity_maps=sensitivity_maps,
        full_kspace=full_kspace,
        masked_kspace=masked_kspace,
        mask=mask.clone(),
    )
