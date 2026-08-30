"""Engineering-only tests for the analytic synthetic MRI smoke fixture."""

from __future__ import annotations

import torch

from measure_before_adapt_mri.masks import generate_cartesian_mask
from measure_before_adapt_mri.operators import fft2c
from measure_before_adapt_mri.synthetic import (
    generate_complex_phantom,
    generate_sensitivity_maps,
    make_synthetic_acquisition,
)


def test_complex_phantom_is_deterministic_normalized_and_nontrivial() -> None:
    phantom_a = generate_complex_phantom(72, 80)
    phantom_b = generate_complex_phantom(72, 80)

    assert phantom_a.shape == (72, 80)
    assert phantom_a.dtype == torch.complex64
    assert torch.equal(phantom_a, phantom_b)
    assert phantom_a.abs().amax().item() <= 1.0 + 1e-6
    assert phantom_a.abs().amax().item() >= 0.99
    assert torch.count_nonzero(phantom_a).item() > 0
    assert torch.count_nonzero(phantom_a.imag).item() > 0


def test_sensitivity_maps_are_smooth_and_pointwise_normalized() -> None:
    sensitivities = generate_sensitivity_maps(8, 64, 72, dtype=torch.complex128)
    power = sensitivities.abs().square().sum(dim=0)

    assert sensitivities.shape == (8, 64, 72)
    assert sensitivities.dtype == torch.complex128
    torch.testing.assert_close(power, torch.ones_like(power), rtol=1e-12, atol=1e-12)
    horizontal_variation = torch.mean(torch.abs(torch.diff(sensitivities, dim=-1)))
    vertical_variation = torch.mean(torch.abs(torch.diff(sensitivities, dim=-2)))
    assert horizontal_variation.item() < 0.05
    assert vertical_variation.item() < 0.05


def test_synthetic_acquisition_shapes_and_forward_consistency() -> None:
    mask, _ = generate_cartesian_mask(80, 4, 0.10, 42, family="variable_density_random")
    case = make_synthetic_acquisition(64, 80, 6, mask)
    direct_full = fft2c(case.image.unsqueeze(0) * case.sensitivity_maps)

    assert case.engineering_smoke_only is True
    assert case.image.shape == (64, 80)
    assert case.sensitivity_maps.shape == (6, 64, 80)
    assert case.full_kspace.shape == (6, 64, 80)
    assert case.masked_kspace.shape == (6, 64, 80)
    torch.testing.assert_close(case.full_kspace, direct_full)
    torch.testing.assert_close(
        case.masked_kspace,
        case.full_kspace * mask.view(1, 1, -1),
    )
    assert torch.count_nonzero(case.masked_kspace[..., ~mask]).item() == 0
    assert torch.equal(case.mask, mask)
