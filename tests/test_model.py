"""Tests for the compact sampling-conditioned reconstruction backbone."""

from __future__ import annotations

import inspect

import pytest
import torch

from safetta_mri.model import (
    CompactConditionedVarNet,
    ComplexResidualRegularizer,
    LatentDataConsistencyStep,
)
from safetta_mri.operators import fft2c, multi_coil_adjoint, multi_coil_forward


def _complex_randn(*shape: int) -> torch.Tensor:
    return torch.complex(torch.randn(shape), torch.randn(shape))


def _problem(
    *,
    batch: int = 2,
    coils: int = 3,
    height: int = 10,
    width: int = 12,
    latent_dim: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(101)
    image = _complex_randn(batch, height, width)
    sensitivity_maps = _complex_randn(batch, coils, height, width)
    rss = sensitivity_maps.abs().square().sum(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
    sensitivity_maps = sensitivity_maps / rss
    input_mask = torch.zeros(batch, height, width, dtype=torch.bool)
    input_mask[..., ::3] = True
    input_mask[..., width // 2 - 1 : width // 2 + 1] = True
    input_kspace = multi_coil_forward(image, sensitivity_maps, input_mask)
    operator_latent = torch.randn(batch, latent_dim)
    return image, sensitivity_maps, input_mask, input_kspace, operator_latent


def _tiny_model(*, latent_dim: int = 8, num_cascades: int = 2) -> CompactConditionedVarNet:
    return CompactConditionedVarNet(
        latent_dim=latent_dim,
        num_cascades=num_cascades,
        hidden_channels=6,
        bottleneck_channels=8,
    )


def test_default_is_six_cascades_with_gpu_practical_parameter_count() -> None:
    model = CompactConditionedVarNet()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    assert model.num_cascades == 6
    assert len(model.cascades) == 6
    assert 50_000 < parameter_count < 2_000_000


def test_adjoint_initialization_and_forward_preserve_complex64_shapes() -> None:
    _, sensitivities, input_mask, input_kspace, latent = _problem()
    model = _tiny_model()

    initial = model.initial_reconstruction(input_kspace, sensitivities, input_mask)
    expected_initial = multi_coil_adjoint(input_kspace, sensitivities, input_mask)
    reconstructed = model(input_kspace, sensitivities, input_mask, latent)

    torch.testing.assert_close(initial, expected_initial)
    assert reconstructed.shape == (2, 10, 12)
    assert reconstructed.dtype == torch.complex64
    assert torch.isfinite(reconstructed).all()


def test_gradients_reach_measurements_latent_and_model_parameters() -> None:
    _, sensitivities, input_mask, input_kspace, latent = _problem(
        batch=1,
        coils=2,
        height=8,
        width=9,
    )
    model = _tiny_model()
    input_kspace = input_kspace.detach().requires_grad_(True)
    latent = latent.detach().requires_grad_(True)

    loss = model(input_kspace, sensitivities, input_mask, latent).abs().square().mean()
    loss.backward()

    assert input_kspace.grad is not None
    assert torch.isfinite(input_kspace.grad).all()
    assert torch.count_nonzero(input_kspace.grad) > 0
    assert latent.grad is not None
    assert torch.isfinite(latent.grad).all()
    assert torch.count_nonzero(latent.grad) > 0
    gradients = [parameter.grad for parameter in model.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients if gradient is not None)
    assert all(torch.count_nonzero(gradient) > 0 for gradient in gradients if gradient is not None)


def test_different_operator_latents_change_reconstruction() -> None:
    _, sensitivities, input_mask, input_kspace, _ = _problem(batch=1)
    model = _tiny_model(num_cascades=1).eval()
    # Make the expected conditional route deterministic rather than relying on
    # a random nonzero projection being large enough for an allclose threshold.
    with torch.no_grad():
        model.cascades[0].dc_step.latent_projection.weight.fill_(0.15)

    negative_latent = torch.full((1, 8), -1.0)
    positive_latent = torch.full((1, 8), 1.0)
    negative_output = model(input_kspace, sensitivities, input_mask, negative_latent)
    positive_output = model(input_kspace, sensitivities, input_mask, positive_latent)

    assert not torch.allclose(negative_output, positive_output)


def test_measurement_and_mask_changes_affect_reconstruction() -> None:
    image, sensitivities, first_mask, first_kspace, latent = _problem(batch=1)
    model = _tiny_model(num_cascades=1).eval()
    second_mask = torch.zeros_like(first_mask)
    second_mask[..., 1::4] = True
    second_mask[..., first_mask.shape[-1] // 2 - 1 : first_mask.shape[-1] // 2 + 1] = True
    second_kspace = multi_coil_forward(image, sensitivities, second_mask)
    zero_kspace = torch.zeros_like(first_kspace)

    first_output = model(first_kspace, sensitivities, first_mask, latent)
    second_output = model(second_kspace, sensitivities, second_mask, latent)
    zero_output = model(zero_kspace, sensitivities, first_mask, latent)

    assert not torch.allclose(first_output, second_output)
    assert not torch.allclose(first_output, zero_output)


def test_dc_step_is_positive_bounded_and_identity_friendly_at_zero_latent() -> None:
    dc_step = LatentDataConsistencyStep(
        latent_dim=5,
        base_step=0.2,
        minimum_step=0.01,
        maximum_step=0.8,
    )
    zero_latent = torch.zeros(3, 5)
    extreme_latent = torch.full((3, 5), 1e6)

    zero_step = dc_step(zero_latent)
    extreme_step = dc_step(extreme_latent)

    torch.testing.assert_close(zero_step, torch.full((3, 1, 1), 0.2), atol=1e-7, rtol=1e-6)
    assert torch.all(extreme_step > dc_step.minimum_step)
    assert torch.all(extreme_step < dc_step.maximum_step)


def test_regularizer_film_is_explicit_and_identity_initialized() -> None:
    regularizer = ComplexResidualRegularizer(
        latent_dim=7,
        hidden_channels=5,
        bottleneck_channels=9,
    )

    assert regularizer.bottleneck_film.num_features == 9
    assert torch.count_nonzero(regularizer.bottleneck_film.to_gamma_beta.weight) == 0
    assert torch.count_nonzero(regularizer.bottleneck_film.to_gamma_beta.bias) == 0


def test_forward_api_has_no_held_out_measurement_argument_and_rejects_leakage() -> None:
    parameters = tuple(inspect.signature(CompactConditionedVarNet.forward).parameters)
    assert parameters == (
        "self",
        "input_kspace",
        "sensitivity_maps",
        "input_mask",
        "operator_latent",
    )

    image, sensitivities, input_mask, _, latent = _problem(batch=1)
    full_kspace = fft2c(image.unsqueeze(1) * sensitivities)
    model = _tiny_model(num_cascades=1)

    with pytest.raises(ValueError, match="outside input_mask"):
        model(full_kspace, sensitivities, input_mask, latent)


@pytest.mark.parametrize(
    ("mutation", "error", "message"),
    [
        ("kspace_rank", ValueError, r"\[B,C,H,W\]"),
        ("kspace_dtype", TypeError, "dtype"),
        ("sensitivity_shape", ValueError, "same.*shape"),
        ("latent_shape", ValueError, "operator_latent must have shape"),
        ("latent_dtype", TypeError, "operator_latent dtype"),
        ("mask_nonbinary", ValueError, "binary"),
    ],
)
def test_strict_shape_and_dtype_validation(
    mutation: str,
    error: type[Exception],
    message: str,
) -> None:
    _, sensitivities, input_mask, input_kspace, latent = _problem(batch=1)
    model = _tiny_model(num_cascades=1)

    if mutation == "kspace_rank":
        input_kspace = input_kspace[0]
    elif mutation == "kspace_dtype":
        input_kspace = input_kspace.to(torch.complex128)
        sensitivities = sensitivities.to(torch.complex128)
    elif mutation == "sensitivity_shape":
        sensitivities = sensitivities[:, :-1]
    elif mutation == "latent_shape":
        latent = latent[:, :-1]
    elif mutation == "latent_dtype":
        latent = latent.to(torch.float64)
    elif mutation == "mask_nonbinary":
        input_mask = input_mask.to(torch.float32)
        input_mask[0, 0, 0] = 0.5

    with pytest.raises(error, match=message):
        model(input_kspace, sensitivities, input_mask, latent)
