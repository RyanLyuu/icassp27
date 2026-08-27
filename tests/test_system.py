"""Tests for factorial initializer matching and the adaptation bridge."""

from __future__ import annotations

import pytest
import torch

from safetta_mri.conditioning import SamplingOperatorEncoder
from safetta_mri.model import CompactConditionedVarNet
from safetta_mri.operators import multi_coil_forward
from safetta_mri.system import (
    CapacityMatchedGlobalInitializer,
    ConditionedReconstructionSystem,
    FixedDescriptorOperatorInitializer,
    LatentReconstructionAdapter,
    RACSOnlyOperatorInitializer,
    SpatialOperatorInitializer,
)


def _mask(width: int, offset: int = 0) -> torch.Tensor:
    mask = torch.zeros(width)
    mask[offset::4] = 1
    mask[width // 2 - 2 : width // 2 + 2] = 1
    return mask


def _tiny_backbone() -> CompactConditionedVarNet:
    return CompactConditionedVarNet(
        latent_dim=32,
        num_cascades=1,
        hidden_channels=4,
        bottleneck_channels=6,
    )


def test_fixed_descriptor_control_matches_spatial_architecture_and_parameter_count() -> None:
    spatial = SpatialOperatorInitializer(SamplingOperatorEncoder())
    fixed = FixedDescriptorOperatorInitializer(SamplingOperatorEncoder())

    spatial_count = sum(parameter.numel() for parameter in spatial.parameters())
    fixed_count = sum(parameter.numel() for parameter in fixed.parameters())
    spatial_shapes = {
        name: parameter.shape for name, parameter in spatial.encoder.named_parameters()
    }
    fixed_shapes = {name: parameter.shape for name, parameter in fixed.encoder.named_parameters()}
    spatial_modules = [type(module) for module in spatial.encoder.modules()]
    fixed_modules = [type(module) for module in fixed.encoder.modules()]

    assert spatial_count == 5_088
    assert fixed_count == spatial_count
    assert fixed_shapes == spatial_shapes
    assert fixed_modules == spatial_modules
    assert CapacityMatchedGlobalInitializer is FixedDescriptorOperatorInitializer


def test_r_acs_control_matches_spatial_encoder_topology_and_parameter_shapes() -> None:
    spatial = SpatialOperatorInitializer(SamplingOperatorEncoder())
    r_acs = RACSOnlyOperatorInitializer(SamplingOperatorEncoder())

    spatial_shapes = {
        name: tuple(parameter.shape) for name, parameter in spatial.encoder.named_parameters()
    }
    r_acs_shapes = {
        name: tuple(parameter.shape) for name, parameter in r_acs.encoder.named_parameters()
    }

    assert sum(parameter.numel() for parameter in r_acs.parameters()) == sum(
        parameter.numel() for parameter in spatial.parameters()
    )
    assert r_acs_shapes == spatial_shapes
    assert [type(module) for module in r_acs.encoder.modules()] == [
        type(module) for module in spatial.encoder.modules()
    ]


def test_r_acs_control_hides_spatial_support_but_responds_to_real_metadata() -> None:
    torch.manual_seed(29)
    initializer = RACSOnlyOperatorInitializer().eval()
    first_mask = _mask(64, 0)
    second_mask = _mask(64, 1)

    first = initializer(first_mask, 4.0, 0.08)
    changed_pattern = initializer(second_mask, 4.0, 0.08)
    changed_acceleration = initializer(first_mask, 8.0, 0.08)
    changed_acs = initializer(first_mask, 4.0, 0.04)

    torch.testing.assert_close(first, changed_pattern, rtol=0.0, atol=0.0)
    assert not torch.allclose(first, changed_acceleration)
    assert not torch.allclose(first, changed_acs)


def test_r_acs_control_metadata_and_encoder_parameters_receive_gradients() -> None:
    torch.manual_seed(31)
    initializer = RACSOnlyOperatorInitializer()
    actual_mask = _mask(64).requires_grad_()
    acceleration = torch.tensor(4.0, requires_grad=True)
    acs = torch.tensor(0.08, requires_grad=True)

    initializer(actual_mask, acceleration, acs).square().sum().backward()

    gradients = [parameter.grad for parameter in initializer.encoder.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert all(
        bool(torch.isfinite(gradient).all()) for gradient in gradients if gradient is not None
    )
    assert any(torch.count_nonzero(gradient) > 0 for gradient in gradients if gradient is not None)
    assert acceleration.grad is not None and torch.count_nonzero(acceleration.grad) > 0
    assert acs.grad is not None and torch.count_nonzero(acs.grad) > 0
    assert actual_mask.grad is None


def test_r_acs_descriptor_is_versioned_width_aware_and_persistent() -> None:
    initializer = RACSOnlyOperatorInitializer()
    state = initializer.state_dict()

    assert state["r_acs_descriptor_version"].item() == initializer.DESCRIPTOR_VERSION
    assert initializer.DESCRIPTOR_NAME == "fully_sampled_cartesian_observed_width"
    assert initializer(torch.zeros(48), 4.0, 0.08).shape == (32,)
    assert initializer(torch.zeros(2, 3, 80), [4.0, 8.0], [0.08, 0.04]).shape == (2, 3, 32)


def test_fixed_descriptor_is_operator_invariant_but_spatial_initializer_is_not() -> None:
    torch.manual_seed(4)
    first_mask = _mask(64, 0)
    second_mask = _mask(64, 1)
    fixed = FixedDescriptorOperatorInitializer()
    spatial = SpatialOperatorInitializer(SamplingOperatorEncoder()).eval()

    fixed_first = fixed(first_mask, 4.0, 0.08)
    fixed_second = fixed(second_mask, 8.0, 0.04)
    spatial_first = spatial(first_mask, 4.0, 0.08)
    spatial_second = spatial(second_mask, 8.0, 0.04)

    torch.testing.assert_close(fixed_first, fixed_second)
    assert not torch.allclose(spatial_first, spatial_second)


def test_fixed_descriptor_encoder_parameters_receive_gradient() -> None:
    initializer = FixedDescriptorOperatorInitializer()
    initializer(_mask(64), 4.0, 0.08).sum().backward()

    gradients = [parameter.grad for parameter in initializer.encoder.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert all(
        bool(torch.isfinite(gradient).all()) for gradient in gradients if gradient is not None
    )
    assert sum(torch.count_nonzero(gradient) for gradient in gradients if gradient is not None) > 0


def test_fixed_descriptor_supports_arbitrary_batched_leading_shapes() -> None:
    initializer = FixedDescriptorOperatorInitializer()

    unbatched = initializer(torch.zeros(80), 123.0, 0.99)
    batched = initializer(torch.zeros(2, 3, 80), [4.0, 8.0], [0.04, 0.08])

    assert unbatched.shape == (32,)
    assert batched.shape == (2, 3, 32)
    torch.testing.assert_close(batched, unbatched.expand(2, 3, -1))


def test_fixed_descriptor_buffers_are_versioned_and_persistent() -> None:
    initializer = FixedDescriptorOperatorInitializer()
    state = initializer.state_dict()

    assert {
        "fixed_descriptor_mask",
        "fixed_descriptor_effective_acceleration",
        "fixed_descriptor_acs_fraction",
        "fixed_descriptor_version",
    } <= state.keys()
    assert state["fixed_descriptor_mask"].ndim == 1
    assert state["fixed_descriptor_mask"].dtype == torch.bool
    assert bool(state["fixed_descriptor_mask"].any())
    assert bool((~state["fixed_descriptor_mask"]).any())
    assert state["fixed_descriptor_version"].item() == initializer.FIXED_DESCRIPTOR_VERSION
    expected_acceleration = state["fixed_descriptor_mask"].numel() / int(
        state["fixed_descriptor_mask"].sum().item()
    )
    assert state["fixed_descriptor_effective_acceleration"].item() == pytest.approx(
        expected_acceleration
    )
    assert 0.0 <= state["fixed_descriptor_acs_fraction"].item() <= 1.0


def test_fixed_descriptor_validates_actual_mask_device_without_reading_values() -> None:
    initializer = FixedDescriptorOperatorInitializer()

    with pytest.raises(ValueError, match="device"):
        initializer(torch.empty(64, device="meta"), -1.0, 2.0)


def test_system_runs_shared_backbone_for_batched_operator_masks() -> None:
    torch.manual_seed(6)
    image = torch.complex(torch.randn(2, 8, 10), torch.randn(2, 8, 10))
    sensitivities = torch.ones(2, 1, 8, 10, dtype=torch.complex64)
    full_mask = torch.stack((_mask(10, 0), _mask(10, 1)))
    kspace = multi_coil_forward(image, sensitivities, full_mask)
    system = ConditionedReconstructionSystem(
        SpatialOperatorInitializer(),
        _tiny_backbone(),
    )

    output = system(kspace, sensitivities, full_mask, full_mask, [4.0, 5.0], [0.1, 0.1])

    assert output.shape == image.shape
    assert output.is_complex()


def test_adaptation_bridge_expands_one_latent_and_rejects_bad_metadata() -> None:
    torch.manual_seed(8)
    image = torch.complex(torch.randn(3, 8, 10), torch.randn(3, 8, 10))
    sensitivities = torch.ones(3, 1, 8, 10, dtype=torch.complex64)
    theta = _mask(10)
    full = theta.clone()
    full[1] = 1
    y_theta = multi_coil_forward(image, sensitivities, theta)
    adapter = LatentReconstructionAdapter(_tiny_backbone())

    output = adapter(
        y_theta=y_theta,
        theta_mask=theta,
        full_mask=full,
        sensitivity=sensitivities,
        latent=torch.zeros(32),
    )
    assert output.shape == image.shape

    bad_theta = theta.clone()
    bad_theta[2] = 0.5
    with pytest.raises(ValueError, match="binary"):
        adapter(
            y_theta=y_theta,
            theta_mask=bad_theta,
            full_mask=full,
            sensitivity=sensitivities,
            latent=torch.zeros(32),
        )


def test_initializer_and_backbone_latent_dimensions_must_match() -> None:
    with pytest.raises(ValueError, match="dimensions"):
        ConditionedReconstructionSystem(
            FixedDescriptorOperatorInitializer(SamplingOperatorEncoder(latent_dim=16)),
            _tiny_backbone(),
        )
