r"""Leakage-safe engineering preprocessing for multi-coil Cartesian MRI.

Only measurements selected by ``input_mask`` (the protocol's :math:`\Theta`
set) may determine the reconstruction scale.  Coil sensitivities are estimated
from a centered, contiguous ACS block that is explicitly verified to be a
subset of that input mask.  No function in this module accepts full-k-space or
held-out :math:`\Lambda`/:math:`\Gamma` measurements.

The zero-filled ACS inverse FFT followed by pointwise RSS normalization is an
*engineering default*, not a validated sensitivity-estimation method.  A
formal experiment must lock the estimator identifier and validate it on the
sealed development protocol before producing manuscript results.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import torch
from torch import Tensor

from safetta_mri.operators import ifft2c

__all__ = [
    "ACS_SENSITIVITY_ESTIMATOR_ID",
    "ThetaPreprocessing",
    "estimate_acs_sensitivity_maps",
    "estimate_theta_scale",
    "normalize_theta_kspace",
    "preprocess_theta_kspace",
    "preprocess_theta_kspace_per_slice",
    "unscale_complex_image",
]

ACS_SENSITIVITY_ESTIMATOR_ID = "engineering-acs-zero-fill-rss-v1"
"""Versioned identifier that formal experiments must record and lock."""

_COMPLEX_DTYPES = (torch.complex64, torch.complex128)


@dataclass(frozen=True, slots=True)
class ThetaPreprocessing:
    """Outputs derived exclusively from reconstruction-input measurements.

    ``scale`` is either a positive scalar real tensor for one slice or a
    positive vector with one entry per slice for a volume processed by
    :func:`preprocess_theta_kspace_per_slice`. ``normalized_input_kspace`` and
    ``sensitivity_maps`` preserve the shape, complex dtype, and device of the
    supplied multi-coil k-space. The estimator flag is deliberately explicit
    so an engineering smoke test cannot silently become a formal result.
    """

    normalized_input_kspace: Tensor
    scale: Tensor
    sensitivity_maps: Tensor
    sensitivity_estimator_id: str = ACS_SENSITIVITY_ESTIMATOR_ID
    engineering_default_only: bool = True


def _validate_kspace(kspace: Tensor, name: str) -> None:
    if not isinstance(kspace, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(kspace).__name__}")
    if kspace.ndim < 3:
        raise ValueError(
            f"{name} must have shape (..., coils, height, width); got {tuple(kspace.shape)}"
        )
    if kspace.dtype not in _COMPLEX_DTYPES:
        raise TypeError(f"{name} must have dtype torch.complex64 or torch.complex128")
    if any(dimension <= 0 for dimension in kspace.shape[-3:]):
        raise ValueError(f"{name} coil and spatial dimensions must be non-empty")


def _validate_line_mask(mask: Tensor, *, width: int, device: torch.device, name: str) -> Tensor:
    if not isinstance(mask, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(mask).__name__}")
    if mask.ndim != 1 or mask.shape[0] != width:
        raise ValueError(f"{name} must have shape ({width},); got {tuple(mask.shape)}")
    if mask.device != device:
        raise ValueError(f"{name} device ({mask.device}) must match k-space device ({device})")
    if mask.is_complex():
        raise TypeError(f"{name} must be Boolean or real binary")
    if mask.dtype.is_floating_point and not bool(torch.isfinite(mask).all().item()):
        raise ValueError(f"{name} must contain only finite binary values")
    try:
        is_binary = bool(torch.all((mask == 0) | (mask == 1)).item())
    except RuntimeError as exc:
        raise TypeError(f"{name} must be Boolean or real binary") from exc
    if not is_binary:
        raise ValueError(f"{name} must contain only binary values 0 or 1")
    return mask.to(dtype=torch.bool)


def _validate_input_mask(y_theta: Tensor, input_mask: Tensor) -> Tensor:
    mask = _validate_line_mask(
        input_mask,
        width=y_theta.shape[-1],
        device=y_theta.device,
        name="input_mask",
    )
    if not bool(mask.any().item()):
        raise ValueError("input_mask must select at least one phase-encode line")
    return mask


def _stable_complex_rms(values: Tensor) -> Tensor:
    """Return a stable magnitude RMS, with unit fallback for an all-zero input."""

    if values.numel() == 0:
        raise ValueError("cannot estimate a scale from an empty measurement set")
    if not bool(torch.isfinite(values).all().item()):
        raise ValueError("selected input measurements must contain only finite values")

    # Scaling both real and imaginary components before squaring avoids the
    # usual overflow/underflow failure of mean(abs(values) ** 2).
    component_peak = torch.maximum(values.real.abs().amax(), values.imag.abs().amax())
    safe_peak = torch.where(component_peak > 0, component_peak, torch.ones_like(component_peak))
    scaled_power = (values.real / safe_peak).square() + (values.imag / safe_peak).square()
    rms = component_peak * torch.sqrt(scaled_power.mean())
    rms = torch.where(rms > 0, rms, torch.ones_like(rms))
    if not bool(torch.isfinite(rms).item()):
        raise ValueError("selected input measurements have a non-representable RMS scale")
    return rms.detach()


def _line_mask_view(mask: Tensor, ndim: int) -> Tensor:
    return mask.reshape((1,) * (ndim - 1) + (mask.numel(),))


def _masked_input(y_theta: Tensor, input_mask: Tensor) -> Tensor:
    expanded = _line_mask_view(input_mask, y_theta.ndim)
    return torch.where(
        expanded, y_theta, torch.zeros((), dtype=y_theta.dtype, device=y_theta.device)
    )


def estimate_theta_scale(y_theta: Tensor, input_mask: Tensor) -> Tensor:
    r"""Estimate one positive RMS scale from :math:`\Theta` measurements only.

    The returned scalar has the corresponding real dtype and device.  Every
    supplied leading dimension is treated as part of one preprocessing unit;
    callers should invoke this function separately for each volume when using
    the protocol's volume-level normalization.  An all-zero input receives the
    deterministic unit scale rather than a zero or NaN scale.
    """

    _validate_kspace(y_theta, "y_theta")
    theta = _validate_input_mask(y_theta, input_mask)
    selected = y_theta[..., theta]
    return _stable_complex_rms(selected)


def normalize_theta_kspace(y_theta: Tensor, input_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Mask and normalize reconstruction input without consulting held-out data.

    Values outside ``input_mask`` are set to zero even if the caller supplies a
    tensor containing other measurements.  This defensive masking makes the
    leakage boundary a property of this API, rather than a caller convention.

    Returns:
        ``(normalized_input_kspace, scale)`` where the active measurements have
        unit magnitude RMS (unless they are all zero) and ``scale`` can later
        be passed to :func:`unscale_complex_image`.
    """

    _validate_kspace(y_theta, "y_theta")
    theta = _validate_input_mask(y_theta, input_mask)
    scale = _stable_complex_rms(y_theta[..., theta])
    return _masked_input(y_theta, theta) / scale, scale


def unscale_complex_image(image: Tensor, scale: Tensor | Real) -> Tensor:
    """Restore a complex reconstruction to the pre-normalization signal scale."""

    if not isinstance(image, Tensor):
        raise TypeError(f"image must be a torch.Tensor, got {type(image).__name__}")
    if image.ndim < 2:
        raise ValueError(f"image must have at least two spatial dimensions; got {image.shape}")
    if image.dtype not in _COMPLEX_DTYPES:
        raise TypeError("image must have dtype torch.complex64 or torch.complex128")

    if isinstance(scale, Tensor):
        if scale.device != image.device:
            raise ValueError("scale and image must share a device")
        if scale.is_complex():
            raise TypeError("scale must be real")
        if scale.ndim == 0:
            real_scale = scale.to(dtype=image.real.dtype)
        elif scale.ndim == 1:
            if image.ndim < 3 or scale.shape[0] != image.shape[0]:
                raise ValueError("vector scale must contain one value per leading image slice")
            real_scale = scale.to(dtype=image.real.dtype).reshape(
                scale.shape[0], *((1,) * (image.ndim - 1))
            )
        else:
            raise ValueError(f"scale must be scalar or one-dimensional; got {scale.shape}")
    elif isinstance(scale, Real) and not isinstance(scale, bool):
        real_scale = torch.tensor(scale, dtype=image.real.dtype, device=image.device)
    else:
        raise TypeError("scale must be a real scalar tensor or real number")
    if not bool(torch.isfinite(real_scale).all().item()) or not bool((real_scale > 0).all().item()):
        raise ValueError("scale must be finite and strictly positive")
    return image * real_scale


def _validate_centered_contiguous_acs(acs_mask: Tensor) -> None:
    indices = torch.nonzero(acs_mask, as_tuple=False).flatten()
    if indices.numel() == 0:
        raise ValueError("acs_mask must select at least one phase-encode line")
    if indices.numel() > 1 and not bool(torch.all(indices[1:] - indices[:-1] == 1).item()):
        raise ValueError("acs_mask must be contiguous")

    acs_width = int(indices.numel())
    expected_start = (acs_mask.numel() - acs_width) // 2
    if int(indices[0].item()) != expected_start:
        raise ValueError("acs_mask must be a centered contiguous block")


def estimate_acs_sensitivity_maps(
    y_theta: Tensor,
    input_mask: Tensor,
    acs_mask: Tensor,
) -> Tensor:
    r"""Estimate low-resolution coil maps from centered ACS in :math:`\Theta`.

    The engineering estimator zero-fills all non-ACS lines, applies the
    project's centered orthonormal inverse FFT, and normalizes the coil images
    pointwise by root-sum-square.  Pixels with exactly zero ACS energy receive
    deterministic uniform real coil weights, preserving
    ``sum_c |S_c|^2 == 1`` without NaNs.

    This estimator is suitable for implementation and leakage smoke tests.  It
    must be locked by :data:`ACS_SENSITIVITY_ESTIMATOR_ID` and independently
    validated before formal experiments.
    """

    _validate_kspace(y_theta, "y_theta")
    theta = _validate_input_mask(y_theta, input_mask)
    acs = _validate_line_mask(
        acs_mask,
        width=y_theta.shape[-1],
        device=y_theta.device,
        name="acs_mask",
    )
    _validate_centered_contiguous_acs(acs)
    if bool(torch.any(acs & ~theta).item()):
        raise ValueError("acs_mask must be a subset of input_mask (theta)")

    acs_values = y_theta[..., acs]
    acs_scale = _stable_complex_rms(acs_values)
    acs_view = _line_mask_view(acs, y_theta.ndim)
    zero = torch.zeros((), dtype=y_theta.dtype, device=y_theta.device)
    zero_filled_acs = torch.where(acs_view, y_theta / acs_scale, zero)
    coil_images = ifft2c(zero_filled_acs)
    if not bool(torch.isfinite(coil_images).all().item()):
        raise RuntimeError("ACS inverse FFT produced non-finite coil images")

    # Pointwise component scaling makes RSS normalization robust even when ACS
    # coil images are close to floating-point underflow or overflow.
    component_peak = torch.maximum(coil_images.real.abs(), coil_images.imag.abs()).amax(
        dim=-3,
        keepdim=True,
    )
    nonzero = component_peak > 0
    safe_peak = torch.where(nonzero, component_peak, torch.ones_like(component_peak))
    scaled_coils = coil_images / safe_peak
    scaled_rss = torch.sqrt(scaled_coils.abs().square().sum(dim=-3, keepdim=True))
    valid = nonzero & (scaled_rss > 0)
    safe_rss = torch.where(valid, scaled_rss, torch.ones_like(scaled_rss))
    sensitivity_maps = scaled_coils / safe_rss

    uniform_value = 1.0 / (y_theta.shape[-3] ** 0.5)
    uniform_maps = torch.full_like(sensitivity_maps, uniform_value)
    sensitivity_maps = torch.where(
        valid.expand_as(sensitivity_maps), sensitivity_maps, uniform_maps
    )

    power = sensitivity_maps.abs().square().sum(dim=-3)
    real_dtype = y_theta.real.dtype
    tolerance = 128 * torch.finfo(real_dtype).eps
    if not bool(
        torch.allclose(
            power,
            torch.ones_like(power),
            rtol=tolerance,
            atol=tolerance,
        )
    ):
        maximum_error = float((power - 1).abs().amax().item())
        raise RuntimeError(
            f"ACS sensitivity normalization failed: max abs(sum_c |S_c|^2 - 1)={maximum_error:.3g}"
        )
    return sensitivity_maps.detach()


def preprocess_theta_kspace(
    y_theta: Tensor,
    input_mask: Tensor,
    acs_mask: Tensor,
) -> ThetaPreprocessing:
    """Run the complete leakage-safe engineering preprocessing path."""

    normalized, scale = normalize_theta_kspace(y_theta, input_mask)
    sensitivity_maps = estimate_acs_sensitivity_maps(y_theta, input_mask, acs_mask)
    return ThetaPreprocessing(
        normalized_input_kspace=normalized,
        scale=scale,
        sensitivity_maps=sensitivity_maps,
    )


def preprocess_theta_kspace_per_slice(
    y_theta: Tensor,
    input_mask: Tensor,
    acs_mask: Tensor,
) -> ThetaPreprocessing:
    """Apply the exact single-slice preprocessing contract to a volume.

    ``y_theta`` must have shape ``[slices, coils, height, width]``. Each slice
    receives its own leakage-safe RMS scale and ACS sensitivity estimate. This
    matches source training, which processes one nested slice item at a time,
    while preserving a volume-shared test-time latent.
    """

    _validate_kspace(y_theta, "y_theta")
    if y_theta.ndim != 4:
        raise ValueError("per-slice volume preprocessing requires [slices, coils, height, width]")
    if y_theta.shape[0] <= 0:
        raise ValueError("per-slice volume preprocessing requires at least one slice")
    items = [
        preprocess_theta_kspace(y_theta[index], input_mask, acs_mask)
        for index in range(y_theta.shape[0])
    ]
    return ThetaPreprocessing(
        normalized_input_kspace=torch.stack(
            [item.normalized_input_kspace for item in items], dim=0
        ),
        scale=torch.stack([item.scale for item in items], dim=0),
        sensitivity_maps=torch.stack([item.sensitivity_maps for item in items], dim=0),
    )
