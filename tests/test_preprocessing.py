"""Leakage-boundary tests for MRI input preprocessing."""

from __future__ import annotations

import inspect

import pytest
import torch

from safetta_mri.operators import fft2c
from safetta_mri.preprocessing import (
    ACS_SENSITIVITY_ESTIMATOR_ID,
    estimate_acs_sensitivity_maps,
    estimate_theta_scale,
    normalize_theta_kspace,
    preprocess_theta_kspace,
    preprocess_theta_kspace_per_slice,
    unscale_complex_image,
)


def _complex_randn(*shape: int, dtype: torch.dtype = torch.complex64) -> torch.Tensor:
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    return torch.complex(
        torch.randn(shape, dtype=real_dtype),
        torch.randn(shape, dtype=real_dtype),
    )


def _masks(width: int = 16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    input_mask = torch.zeros(width, dtype=torch.bool)
    input_mask[[0, 3, 5, 6, 7, 8, 9, 10, 13]] = True
    acs_mask = torch.zeros(width, dtype=torch.bool)
    acs_mask[5:11] = True
    lambda_mask = torch.zeros(width, dtype=torch.bool)
    lambda_mask[[1, 12]] = True
    gamma_mask = torch.zeros(width, dtype=torch.bool)
    gamma_mask[[2, 14]] = True
    return input_mask, acs_mask, lambda_mask, gamma_mask


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_normalization_is_unit_rms_and_unscales_complex_image(dtype: torch.dtype) -> None:
    torch.manual_seed(10)
    y_theta = 7.5 * _complex_randn(2, 4, 8, 16, dtype=dtype)
    input_mask, _, _, _ = _masks()

    normalized, scale = normalize_theta_kspace(y_theta, input_mask)
    selected = normalized[..., input_mask]
    normalized_rms = selected.abs().square().mean().sqrt()

    tolerance = 3e-6 if dtype == torch.complex64 else 1e-12
    torch.testing.assert_close(
        normalized_rms, torch.ones_like(normalized_rms), rtol=tolerance, atol=tolerance
    )
    assert torch.count_nonzero(normalized[..., ~input_mask]).item() == 0
    assert normalized.shape == y_theta.shape
    assert normalized.dtype == dtype
    assert scale.shape == torch.Size([])
    assert scale.dtype == y_theta.real.dtype

    normalized_image = _complex_randn(2, 8, 16, dtype=dtype)
    restored = unscale_complex_image(normalized_image, scale)
    torch.testing.assert_close(restored / scale, normalized_image, rtol=tolerance, atol=tolerance)
    assert restored.shape == normalized_image.shape
    assert restored.dtype == dtype


def test_heldout_measurement_changes_cannot_affect_scale_or_sensitivity() -> None:
    torch.manual_seed(11)
    full_a = _complex_randn(3, 5, 12, 16)
    full_b = full_a.clone()
    input_mask, acs_mask, lambda_mask, gamma_mask = _masks()
    full_b[..., lambda_mask] = 1_000 * _complex_randn(3, 5, 12, int(lambda_mask.sum()))
    full_b[..., gamma_mask] = 1_000 * _complex_randn(3, 5, 12, int(gamma_mask.sum()))

    scale_a = estimate_theta_scale(full_a, input_mask)
    scale_b = estimate_theta_scale(full_b, input_mask)
    maps_a = estimate_acs_sensitivity_maps(full_a, input_mask, acs_mask)
    maps_b = estimate_acs_sensitivity_maps(full_b, input_mask, acs_mask)

    torch.testing.assert_close(scale_a, scale_b, rtol=0, atol=0)
    torch.testing.assert_close(maps_a, maps_b, rtol=0, atol=0)

    # The public estimator APIs provide no route for full/held-out masks or values.
    for function in (estimate_theta_scale, estimate_acs_sensitivity_maps, preprocess_theta_kspace):
        parameter_names = set(inspect.signature(function).parameters)
        assert not parameter_names & {
            "full_kspace",
            "full_measurements",
            "y_lambda",
            "y_gamma",
            "lambda_mask",
            "gamma_mask",
        }


def test_volume_preprocessing_exactly_matches_independent_slice_units() -> None:
    torch.manual_seed(111)
    first = _complex_randn(3, 8, 16)
    volume = torch.stack((first, 7.0 * first, 0.25 * first), dim=0)
    input_mask, acs_mask, _, _ = _masks()

    result = preprocess_theta_kspace_per_slice(volume, input_mask, acs_mask)
    assert result.scale.shape == (3,)
    for index in range(volume.shape[0]):
        expected = preprocess_theta_kspace(volume[index], input_mask, acs_mask)
        torch.testing.assert_close(
            result.normalized_input_kspace[index], expected.normalized_input_kspace
        )
        torch.testing.assert_close(result.sensitivity_maps[index], expected.sensitivity_maps)
        torch.testing.assert_close(result.scale[index], expected.scale)

    normalized_image = _complex_randn(3, 8, 16)
    restored = unscale_complex_image(normalized_image, result.scale)
    for index in range(volume.shape[0]):
        torch.testing.assert_close(restored[index], normalized_image[index] * result.scale[index])
    with pytest.raises(ValueError, match="one value per leading image slice"):
        unscale_complex_image(normalized_image, result.scale[:2])


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_acs_zero_fill_ifft_rss_estimator_shape_dtype_and_normalization(
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(12)
    coil_images = _complex_randn(2, 6, 10, 16, dtype=dtype)
    full_kspace = fft2c(coil_images)
    input_mask, acs_mask, _, _ = _masks()

    maps = estimate_acs_sensitivity_maps(full_kspace, input_mask, acs_mask)
    power = maps.abs().square().sum(dim=-3)

    tolerance = 3e-6 if dtype == torch.complex64 else 1e-12
    assert maps.shape == full_kspace.shape
    assert maps.dtype == dtype
    torch.testing.assert_close(power, torch.ones_like(power), rtol=tolerance, atol=tolerance)
    assert torch.isfinite(maps).all()


def test_zero_input_has_unit_scale_finite_uniform_maps_and_zero_normalized_input() -> None:
    y_theta = torch.zeros(2, 4, 8, 16, dtype=torch.complex64)
    input_mask, acs_mask, _, _ = _masks()

    result = preprocess_theta_kspace(y_theta, input_mask, acs_mask)

    torch.testing.assert_close(result.scale, torch.tensor(1.0), rtol=0, atol=0)
    assert torch.count_nonzero(result.normalized_input_kspace).item() == 0
    assert torch.isfinite(result.sensitivity_maps).all()
    torch.testing.assert_close(
        result.sensitivity_maps.abs().square().sum(dim=-3),
        torch.ones(2, 8, 16),
        rtol=2e-6,
        atol=2e-6,
    )
    assert result.sensitivity_estimator_id == ACS_SENSITIVITY_ESTIMATOR_ID
    assert result.engineering_default_only is True


def test_acs_must_be_a_subset_of_theta() -> None:
    y_theta = _complex_randn(3, 8, 16)
    input_mask, acs_mask, _, _ = _masks()
    input_mask[5] = False

    with pytest.raises(ValueError, match="subset of input_mask"):
        estimate_acs_sensitivity_maps(y_theta, input_mask, acs_mask)


@pytest.mark.parametrize("mutation", ["gap", "off_center", "empty"])
def test_acs_must_be_nonempty_centered_and_contiguous(mutation: str) -> None:
    y_theta = _complex_randn(3, 8, 16)
    input_mask = torch.ones(16, dtype=torch.bool)
    acs_mask = torch.zeros(16, dtype=torch.bool)
    acs_mask[5:11] = True
    if mutation == "gap":
        acs_mask[8] = False
    elif mutation == "off_center":
        acs_mask = torch.roll(acs_mask, 1)
    else:
        acs_mask.zero_()

    with pytest.raises(ValueError, match=r"contiguous|centered|at least one"):
        estimate_acs_sensitivity_maps(y_theta, input_mask, acs_mask)


@pytest.mark.parametrize(
    ("mutation", "exception", "match"),
    [
        ("real_kspace", TypeError, "complex64"),
        ("short_mask", ValueError, "shape"),
        ("nonbinary_mask", ValueError, "binary"),
        ("empty_input", ValueError, "at least one"),
    ],
)
def test_invalid_kspace_and_input_masks_raise(
    mutation: str,
    exception: type[Exception],
    match: str,
) -> None:
    y_theta: torch.Tensor = _complex_randn(3, 8, 16)
    input_mask, _, _, _ = _masks()
    if mutation == "real_kspace":
        y_theta = y_theta.real
    elif mutation == "short_mask":
        input_mask = input_mask[:-1]
    elif mutation == "nonbinary_mask":
        input_mask = input_mask.float()
        input_mask[0] = 0.5
    else:
        input_mask.zero_()

    with pytest.raises(exception, match=match):
        estimate_theta_scale(y_theta, input_mask)
