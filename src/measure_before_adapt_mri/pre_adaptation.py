"""Measurement-grounded features available before fixed TTA is executed."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from measure_before_adapt_mri.operators import multi_coil_forward

__all__ = [
    "FEATURE_PROTOCOL_ID",
    "extract_pre_adaptation_features",
    "extract_repairability_features",
]

FEATURE_PROTOCOL_ID = "measurement_probe_v1"


def _line_mask(mask: Tensor, *, width: int, device: torch.device, name: str) -> Tensor:
    if not isinstance(mask, Tensor) or mask.ndim != 1 or mask.shape[0] != width:
        raise ValueError(f"{name} must be a one-dimensional tensor of width {width}")
    if mask.device != device or mask.is_complex():
        raise ValueError(f"{name} must be real and on the k-space device")
    if not bool(torch.all((mask == 0) | (mask == 1)).item()):
        raise ValueError(f"{name} must be binary")
    result = mask.to(dtype=torch.bool)
    if not bool(result.any().item()):
        raise ValueError(f"{name} must select at least one line")
    return result


def _finite_scalar(value: float, name: str, *, minimum: float | None = None) -> float:
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise ValueError(f"{name} must be finite and at least {minimum}")
    return result


def _summary(prefix: str, values: Tensor) -> dict[str, float]:
    flat = values.detach().to(dtype=torch.float64).reshape(-1)
    return {
        f"{prefix}_mean": float(flat.mean().item()),
        f"{prefix}_std": float(flat.std(unbiased=False).item()),
        f"{prefix}_max": float(flat.max().item()),
    }


def _ratio_by_axis(error_power: Tensor, target_power: Tensor, axis: tuple[int, ...]) -> Tensor:
    epsilon = torch.finfo(error_power.dtype).eps
    return error_power.sum(dim=axis) / target_power.sum(dim=axis).clamp_min(epsilon)


@torch.no_grad()
def extract_repairability_features(initial_reconstruction: Tensor) -> dict[str, float]:
    """Return preregistered interpretability features kept outside predictor groups.

    The locked predictor retains its original seven ``image_*`` features. This
    side channel is analysis-only so adding high-frequency energy cannot alter
    the formal prediction input schema.
    """

    if (
        not isinstance(initial_reconstruction, Tensor)
        or initial_reconstruction.ndim != 3
        or not initial_reconstruction.is_complex()
        or not bool(torch.isfinite(initial_reconstruction).all().item())
    ):
        raise ValueError("initial_reconstruction must be finite complex [slices, height, width]")
    magnitude = initial_reconstruction.abs().to(torch.float64)
    spectrum = torch.fft.fftshift(torch.fft.fft2(magnitude, norm="ortho"), dim=(-2, -1))
    height, width = magnitude.shape[-2:]
    y = torch.linspace(-1.0, 1.0, height, dtype=torch.float64, device=magnitude.device)
    x = torch.linspace(-1.0, 1.0, width, dtype=torch.float64, device=magnitude.device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    high_frequency = torch.sqrt(xx.square() + yy.square()) >= 0.5
    power = spectrum.abs().square()
    epsilon = torch.finfo(power.dtype).eps
    ratio = power[..., high_frequency].sum() / power.sum().clamp_min(epsilon)
    return {"repair_high_frequency_energy": float(ratio.item())}


@torch.no_grad()
def extract_pre_adaptation_features(
    *,
    acquired_kspace: Tensor,
    initial_reconstruction: Tensor,
    probe_reconstruction: Tensor,
    sensitivity_maps: Tensor,
    acquired_mask: Tensor,
    reconstruction_input_mask: Tensor,
    probe_mask: Tensor,
    effective_acceleration: float,
    acs_fraction: float,
) -> dict[str, float]:
    """Extract a fixed feature vector without targets or adapted reconstructions.

    ``initial_reconstruction`` is the normal No-TTA result from all acquired
    measurements and supplies image statistics. ``probe_reconstruction`` is a
    second pre-adaptation forward pass whose input excludes ``probe_mask``; it
    supplies genuine measurement evidence rather than a data-consistency
    identity. Neither input may be produced by an adapted model.
    """

    if not isinstance(acquired_kspace, Tensor) or acquired_kspace.ndim != 4:
        raise ValueError("acquired_kspace must have shape [slices, coils, height, width]")
    if not acquired_kspace.is_complex() or not bool(torch.isfinite(acquired_kspace).all().item()):
        raise ValueError("acquired_kspace must contain finite complex values")
    if (
        not isinstance(initial_reconstruction, Tensor)
        or initial_reconstruction.ndim != 3
        or not initial_reconstruction.is_complex()
    ):
        raise ValueError("initial_reconstruction must be complex [slices, height, width]")
    if not bool(torch.isfinite(initial_reconstruction).all().item()):
        raise ValueError("initial_reconstruction must contain only finite values")
    if (
        not isinstance(probe_reconstruction, Tensor)
        or probe_reconstruction.shape != initial_reconstruction.shape
        or not probe_reconstruction.is_complex()
        or not bool(torch.isfinite(probe_reconstruction).all().item())
    ):
        raise ValueError(
            "probe_reconstruction must be finite complex data matching initial_reconstruction"
        )
    slices, coils, height, width = acquired_kspace.shape
    if initial_reconstruction.shape != (slices, height, width):
        raise ValueError("initial reconstruction geometry does not match acquired k-space")
    if sensitivity_maps.shape != acquired_kspace.shape:
        raise ValueError("sensitivity_maps must match acquired_kspace shape")
    if (
        sensitivity_maps.dtype != acquired_kspace.dtype
        or sensitivity_maps.device != acquired_kspace.device
    ):
        raise ValueError("sensitivity_maps must share k-space dtype and device")

    acquired = _line_mask(
        acquired_mask, width=width, device=acquired_kspace.device, name="acquired_mask"
    )
    input_lines = _line_mask(
        reconstruction_input_mask,
        width=width,
        device=acquired_kspace.device,
        name="reconstruction_input_mask",
    )
    probe = _line_mask(probe_mask, width=width, device=acquired_kspace.device, name="probe_mask")
    if bool((input_lines & probe).any().item()):
        raise ValueError("probe_mask must be disjoint from reconstruction_input_mask")
    if bool((input_lines & ~acquired).any().item()) or bool((probe & ~acquired).any().item()):
        raise ValueError("input and probe masks must be subsets of acquired_mask")

    acceleration = _finite_scalar(effective_acceleration, "effective_acceleration", minimum=1.0)
    acs = _finite_scalar(acs_fraction, "acs_fraction", minimum=0.0)
    if acs > 1.0:
        raise ValueError("acs_fraction must not exceed one")

    magnitude = initial_reconstruction.abs().to(dtype=torch.float64)
    epsilon = torch.finfo(magnitude.dtype).eps
    magnitude_scale = magnitude.square().mean().sqrt().clamp_min(epsilon)
    vertical_gradient = magnitude[:, 1:, :] - magnitude[:, :-1, :]
    horizontal_gradient = magnitude[:, :, 1:] - magnitude[:, :, :-1]
    gradient_energy = (
        vertical_gradient.square().mean() + horizontal_gradient.square().mean()
    ) / magnitude_scale.square()
    slice_means = magnitude.mean(dim=(-2, -1))
    slice_variation = slice_means.std(unbiased=False) / slice_means.mean().clamp_min(epsilon)

    transition_rate = (acquired[1:] != acquired[:-1]).to(torch.float64).mean()
    features: dict[str, float] = {
        "acq_effective_acceleration": acceleration,
        "acq_log_acceleration": math.log(acceleration),
        "acq_sampling_density": float(acquired.to(torch.float64).mean().item()),
        "acq_acs_fraction": acs,
        "acq_probe_fraction": float(probe.sum().item() / acquired.sum().item()),
        "acq_mask_transition_rate": float(transition_rate.item()),
        "acq_num_slices": float(slices),
        "acq_num_coils": float(coils),
        "image_magnitude_mean": float(magnitude.mean().item()),
        "image_magnitude_std": float(magnitude.std(unbiased=False).item()),
        "image_magnitude_q10": float(torch.quantile(magnitude, 0.10).item()),
        "image_magnitude_q50": float(torch.quantile(magnitude, 0.50).item()),
        "image_magnitude_q90": float(torch.quantile(magnitude, 0.90).item()),
        "image_normalized_gradient_energy": float(gradient_energy.item()),
        "image_slice_mean_variation": float(slice_variation.item()),
    }

    predicted_probe = multi_coil_forward(probe_reconstruction, sensitivity_maps, probe)
    line_view = probe.reshape(1, 1, 1, width)
    target_probe = torch.where(
        line_view,
        acquired_kspace,
        torch.zeros((), dtype=acquired_kspace.dtype, device=acquired_kspace.device),
    )
    error_power = (predicted_probe - target_probe).abs().square().to(torch.float64)
    target_power = target_probe.abs().square().to(torch.float64)
    selected_error = error_power[..., probe]
    selected_target = target_power[..., probe]
    total_target = selected_target.sum().clamp_min(torch.finfo(torch.float64).eps)
    features["probe_relative_l2"] = float((selected_error.sum() / total_target).item())

    slice_ratios = _ratio_by_axis(selected_error, selected_target, axis=(-3, -2, -1))
    coil_ratios = _ratio_by_axis(selected_error, selected_target, axis=(0, -2, -1))
    features.update(_summary("probe_slice_error", slice_ratios))
    features.update(_summary("probe_coil_error", coil_ratios))

    coordinates = torch.linspace(-1.0, 1.0, width, dtype=torch.float64, device=probe.device).abs()
    band_index = torch.clamp((coordinates * 4.0).to(torch.int64), max=3)
    for band in range(4):
        band_mask = probe & (band_index == band)
        if bool(band_mask.any().item()):
            numerator = error_power[..., band_mask].sum()
            denominator = (
                target_power[..., band_mask].sum().clamp_min(torch.finfo(torch.float64).eps)
            )
            value = float((numerator / denominator).item())
            count = float(band_mask.sum().item())
        else:
            value = 0.0
            count = 0.0
        features[f"probe_band_{band}_relative_l2"] = value
        features[f"probe_band_{band}_line_count"] = count

    if not all(math.isfinite(value) for value in features.values()):
        raise RuntimeError("pre-adaptation feature extraction produced non-finite values")
    return dict(sorted(features.items()))
