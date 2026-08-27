"""Tests for leakage-controlled residual-latent test-time adaptation."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import Tensor, nn

import safetta_mri.adaptation as adaptation_module
from safetta_mri.adaptation import (
    GuardedAdaptationConfig,
    ReconstructionPhase,
    assert_frozen_reconstructor,
    evaluate_guard_loss,
    freeze_reconstructor,
    guarded_latent_adaptation,
    latent_adaptation_objective,
    normalized_complex_heldout_loss,
    reconstruct_final_full_measurements,
    validate_measurement_partition,
)


def _toy_measurement_operator(
    image: Tensor,
    sensitivity: Tensor,
    mask: Tensor,
) -> Tensor:
    """Pointwise stand-in with the same image/sensitivity/mask contract."""

    return image.unsqueeze(-3) * sensitivity * mask.to(image.real.dtype)


class RecordingReconstructor:
    """Small callable that records the exact adaptation forward boundary."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Tensor) -> Tensor:
        self.calls.append(
            {
                "keys": frozenset(kwargs),
                "y_theta": kwargs["y_theta"].detach().clone(),
                "theta_mask": kwargs["theta_mask"].detach().clone(),
                "full_mask": kwargs["full_mask"].detach().clone(),
                "sensitivity": kwargs["sensitivity"].detach().clone(),
                "latent": kwargs["latent"].detach().clone(),
                "grad_enabled": torch.is_grad_enabled(),
                "latent_requires_grad": kwargs["latent"].requires_grad,
            }
        )
        sensitivity = kwargs["sensitivity"]
        real_value = kwargs["latent"][0].to(dtype=sensitivity.real.dtype)
        real_image = real_value.expand(sensitivity.shape[-2:])
        return torch.complex(real_image, torch.zeros_like(real_image))


class TinyModuleReconstructor(nn.Module):
    """Module variant used to verify the frozen-backbone invariant."""

    def __init__(self) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        *,
        y_theta: Tensor,
        theta_mask: Tensor,
        full_mask: Tensor,
        sensitivity: Tensor,
        latent: Tensor,
    ) -> Tensor:
        del y_theta, theta_mask, full_mask
        value = (self.gain * latent[0]).to(dtype=sensitivity.real.dtype)
        real_image = value.expand(sensitivity.shape[-2:])
        return torch.complex(real_image, torch.zeros_like(real_image))


def _toy_inputs() -> dict[str, Tensor]:
    full_mask = torch.ones(4)
    theta_mask = torch.tensor([1.0, 1.0, 0.0, 0.0])
    lambda_mask = torch.tensor([0.0, 0.0, 1.0, 0.0])
    gamma_mask = torch.tensor([0.0, 0.0, 0.0, 1.0])
    sensitivity = torch.ones(1, 1, 4, dtype=torch.complex64)
    y_theta = torch.zeros_like(sensitivity)
    y_theta[..., 0] = 3.0 + 1.0j
    y_theta[..., 1] = -2.0 + 0.5j
    y_lambda = torch.zeros_like(sensitivity)
    y_lambda[..., 2] = 2.0
    y_gamma = torch.zeros_like(sensitivity)
    y_gamma[..., 3] = 0.5
    return {
        "full_mask": full_mask,
        "theta_mask": theta_mask,
        "lambda_mask": lambda_mask,
        "gamma_mask": gamma_mask,
        "sensitivity": sensitivity,
        "y_theta": y_theta,
        "y_lambda": y_lambda,
        "y_gamma": y_gamma,
        "base_latent": torch.tensor([0.5]),
    }


def test_normalized_complex_loss_is_per_image_and_masks_both_arguments() -> None:
    target = torch.tensor(
        [
            [[[1.0 + 0.0j, 1.0 + 0.0j]]],
            [[[2.0 + 0.0j, 99.0 + 0.0j]]],
        ],
        dtype=torch.complex64,
    )
    prediction = torch.tensor(
        [
            [[[2.0 + 0.0j, 1.0 + 0.0j]]],
            [[[0.0 + 0.0j, -999.0 + 0.0j]]],
        ],
        dtype=torch.complex64,
    )
    mask = torch.tensor([1.0, 0.0])

    loss = normalized_complex_heldout_loss(prediction, target, mask)

    # Per-image ratios are 1 / 1 and 4 / 4.  Values at the second position
    # cannot affect the answer because both prediction and target are masked.
    torch.testing.assert_close(loss, torch.tensor(1.0), rtol=1e-6, atol=1e-6)


def test_lambda_changes_objective_but_never_reconstructor_inputs() -> None:
    inputs = _toy_inputs()
    recorder = RecordingReconstructor()
    base_latent = inputs["base_latent"].clone().requires_grad_()
    y_theta = inputs["y_theta"].clone().requires_grad_()
    residual = nn.Parameter(torch.zeros_like(base_latent))
    y_lambda_first = inputs["y_lambda"].clone().requires_grad_()
    y_lambda_second = inputs["y_lambda"].clone()
    y_lambda_second[..., 2] = 1.0 + 1.0j

    first = latent_adaptation_objective(
        reconstructor=recorder,
        y_theta=y_theta,
        theta_mask=inputs["theta_mask"],
        full_mask=inputs["full_mask"],
        sensitivity=inputs["sensitivity"],
        base_latent=base_latent,
        residual=residual,
        y_lambda=y_lambda_first,
        lambda_mask=inputs["lambda_mask"],
        latent_l2_weight=0.0,
        measurement_operator=_toy_measurement_operator,
    )
    second = latent_adaptation_objective(
        reconstructor=recorder,
        y_theta=y_theta,
        theta_mask=inputs["theta_mask"],
        full_mask=inputs["full_mask"],
        sensitivity=inputs["sensitivity"],
        base_latent=base_latent,
        residual=residual,
        y_lambda=y_lambda_second,
        lambda_mask=inputs["lambda_mask"],
        latent_l2_weight=0.0,
        measurement_operator=_toy_measurement_operator,
    )

    assert first.heldout.item() != pytest.approx(second.heldout.item())
    expected_keys = {
        "y_theta",
        "theta_mask",
        "full_mask",
        "sensitivity",
        "latent",
    }
    assert len(recorder.calls) == 2
    assert all(call["keys"] == expected_keys for call in recorder.calls)
    for name in ("y_theta", "theta_mask", "full_mask", "sensitivity", "latent"):
        torch.testing.assert_close(recorder.calls[0][name], recorder.calls[1][name])

    first.total.backward()
    assert residual.grad is not None
    assert torch.count_nonzero(residual.grad) > 0
    assert base_latent.grad is None
    assert y_theta.grad is None
    assert y_lambda_first.grad is None


def test_guard_is_detached_and_never_backpropagates_gamma() -> None:
    inputs = _toy_inputs()
    recorder = RecordingReconstructor()
    residual = nn.Parameter(torch.tensor([0.2]))
    y_gamma = inputs["y_gamma"].clone().requires_grad_()

    guard = evaluate_guard_loss(
        reconstructor=recorder,
        y_theta=inputs["y_theta"],
        theta_mask=inputs["theta_mask"],
        full_mask=inputs["full_mask"],
        sensitivity=inputs["sensitivity"],
        base_latent=inputs["base_latent"],
        residual=residual,
        y_gamma=y_gamma,
        gamma_mask=inputs["gamma_mask"],
        measurement_operator=_toy_measurement_operator,
    )

    assert not guard.requires_grad
    assert residual.grad is None
    assert y_gamma.grad is None
    assert recorder.calls[-1]["grad_enabled"] is False
    assert recorder.calls[-1]["latent_requires_grad"] is False


def _run_with_guard_sequence(
    monkeypatch: pytest.MonkeyPatch,
    values: list[float],
    *,
    margin: float,
    patience: int,
) -> Any:
    """Run one optimizer step per mocked, detached guard checkpoint."""

    if len(values) < 2:
        raise ValueError("values must contain a baseline and at least one checkpoint")
    remaining = iter(values)
    calls: list[float] = []

    def sequenced_guard(**kwargs: Tensor) -> Tensor:
        value = next(remaining)
        calls.append(value)
        return torch.tensor(
            value,
            dtype=kwargs["base_latent"].dtype,
            device=kwargs["base_latent"].device,
        )

    monkeypatch.setattr(adaptation_module, "evaluate_guard_loss", sequenced_guard)
    inputs = _toy_inputs()
    config = GuardedAdaptationConfig(
        max_steps=len(values) - 1,
        learning_rate=0.1,
        latent_l2=0.0,
        gradient_clip_norm=None,
        guard_check_every=1,
        guard_patience_checks=patience,
        minimum_relative_guard_improvement=margin,
    )

    def sgd_factory(parameters: Any) -> torch.optim.Optimizer:
        return torch.optim.SGD(parameters, lr=config.learning_rate)

    result = guarded_latent_adaptation(
        reconstructor=RecordingReconstructor(),
        y_theta=inputs["y_theta"],
        theta_mask=inputs["theta_mask"],
        full_mask=inputs["full_mask"],
        sensitivity=inputs["sensitivity"],
        base_latent=inputs["base_latent"],
        y_lambda=inputs["y_lambda"],
        lambda_mask=inputs["lambda_mask"],
        y_gamma=inputs["y_gamma"],
        gamma_mask=inputs["gamma_mask"],
        config=config,
        measurement_operator=_toy_measurement_operator,
        optimizer_factory=sgd_factory,
    )
    assert calls == values[: len(calls)]
    return result


def test_small_guard_decreases_reach_and_cross_final_baseline_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No individual decrement meets the 0.2% margin.  Each is nevertheless a
    # new global minimum, so patience resets and the eventual cumulative
    # improvement is allowed to cross the one-time baseline gate.
    result = _run_with_guard_sequence(
        monkeypatch,
        [1.0, 0.9995, 0.9990, 0.9975],
        margin=0.002,
        patience=2,
    )

    assert result.steps_completed == 3
    assert not result.stopped_early
    assert result.best_step == 3
    assert result.selected_step == 3
    assert result.best_guard_loss == pytest.approx(0.9975)
    assert result.acceptance_gate_passed
    assert [record.accepted_checkpoint for record in result.history] == [True] * 4


def test_global_lowest_guard_checkpoint_is_selected_over_later_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _run_with_guard_sequence(
        monkeypatch,
        [1.0, 0.8, 0.7, 0.75],
        margin=0.1,
        patience=5,
    )

    assert result.best_step == 2
    assert result.selected_step == 2
    assert result.best_guard_loss == pytest.approx(0.7)
    assert result.selected_guard_loss == pytest.approx(0.7)
    assert result.acceptance_gate_passed
    assert result.rolled_back
    assert [record.accepted_checkpoint for record in result.history] == [
        True,
        True,
        True,
        False,
    ]


def test_guard_checkpoints_retain_detached_isolated_residual_snapshots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _run_with_guard_sequence(
        monkeypatch,
        [1.0, 0.8, 0.7, 0.75],
        margin=0.1,
        patience=5,
    )

    assert [checkpoint.step for checkpoint in result.checkpoints] == [0, 1, 2, 3]
    assert [checkpoint.guard_loss for checkpoint in result.checkpoints] == pytest.approx(
        [record.guard_loss for record in result.history if record.guard_loss is not None]
    )
    assert [checkpoint.accepted_checkpoint for checkpoint in result.checkpoints] == [
        True,
        True,
        True,
        False,
    ]
    assert all(not checkpoint.residual.requires_grad for checkpoint in result.checkpoints)
    assert all(checkpoint.residual.grad_fn is None for checkpoint in result.checkpoints)
    torch.testing.assert_close(
        result.checkpoints[0].residual,
        torch.zeros_like(result.last_residual),
    )

    snapshots = [checkpoint.residual.clone() for checkpoint in result.checkpoints]
    result.checkpoints[-1].residual.add_(10.0)
    for checkpoint, expected in zip(result.checkpoints[:-1], snapshots[:-1], strict=True):
        torch.testing.assert_close(checkpoint.residual, expected)
    torch.testing.assert_close(result.last_residual, snapshots[-1])


def test_subthreshold_global_minimum_rolls_back_to_unadapted_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _run_with_guard_sequence(
        monkeypatch,
        [1.0, 0.9998, 0.9995],
        margin=0.001,
        patience=5,
    )

    # The global minimum is retained in the audit provenance, while deployment
    # falls back to u=0 because 0.9995 is not below 1*(1-0.001).
    assert result.best_step == 2
    assert result.best_guard_loss == pytest.approx(0.9995)
    assert result.selected_step == 0
    assert result.selected_guard_loss == pytest.approx(1.0)
    assert not result.acceptance_gate_passed
    torch.testing.assert_close(result.residual, torch.zeros_like(result.residual))
    assert result.rolled_back


def test_guard_patience_counts_checks_without_a_new_global_minimum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _run_with_guard_sequence(
        monkeypatch,
        [1.0, 0.9, 0.91, 0.92, 0.93],
        margin=0.01,
        patience=2,
    )

    assert result.steps_completed == 3
    assert result.stopped_early
    assert result.stop_reason == "guard_patience"
    assert result.best_step == 1
    assert result.selected_step == 1


def test_gamma_changes_selection_not_gradient_trajectory_and_can_rollback() -> None:
    inputs = _toy_inputs()
    config = GuardedAdaptationConfig(
        max_steps=4,
        learning_rate=0.2,
        latent_l2=0.0,
        gradient_clip_norm=None,
        guard_check_every=4,
        guard_patience_checks=5,
        minimum_relative_guard_improvement=0.0,
    )

    def sgd_factory(parameters: Any) -> torch.optim.Optimizer:
        return torch.optim.SGD(parameters, lr=config.learning_rate)

    baseline_favoring_gamma = inputs["y_gamma"].clone()
    adapted_favoring_gamma = inputs["y_gamma"].clone()
    adapted_favoring_gamma[..., 3] = 2.0

    first = guarded_latent_adaptation(
        reconstructor=RecordingReconstructor(),
        y_theta=inputs["y_theta"],
        theta_mask=inputs["theta_mask"],
        full_mask=inputs["full_mask"],
        sensitivity=inputs["sensitivity"],
        base_latent=inputs["base_latent"],
        y_lambda=inputs["y_lambda"],
        lambda_mask=inputs["lambda_mask"],
        y_gamma=baseline_favoring_gamma,
        gamma_mask=inputs["gamma_mask"],
        config=config,
        measurement_operator=_toy_measurement_operator,
        optimizer_factory=sgd_factory,
    )
    second = guarded_latent_adaptation(
        reconstructor=RecordingReconstructor(),
        y_theta=inputs["y_theta"],
        theta_mask=inputs["theta_mask"],
        full_mask=inputs["full_mask"],
        sensitivity=inputs["sensitivity"],
        base_latent=inputs["base_latent"],
        y_lambda=inputs["y_lambda"],
        lambda_mask=inputs["lambda_mask"],
        y_gamma=adapted_favoring_gamma,
        gamma_mask=inputs["gamma_mask"],
        config=config,
        measurement_operator=_toy_measurement_operator,
        optimizer_factory=sgd_factory,
    )

    # Gamma participates only after optimizer steps.  Identical lambda inputs
    # therefore yield identical gradients and last (pre-selection) residuals.
    first_gradients = [record.gradient_norm for record in first.history[1:]]
    second_gradients = [record.gradient_norm for record in second.history[1:]]
    assert first_gradients == pytest.approx(second_gradients)
    torch.testing.assert_close(first.last_residual, second.last_residual)

    # The u=0 checkpoint wins when gamma is already perfect, while a different
    # gamma target can select the adapted checkpoint without changing training.
    torch.testing.assert_close(first.residual, torch.zeros_like(first.residual))
    assert first.best_step == 0
    assert first.rolled_back
    assert second.best_step == 4
    assert torch.count_nonzero(second.residual) > 0
    assert second.selected_guard_loss < second.baseline_guard_loss


def test_only_residual_updates_when_module_backbone_is_frozen() -> None:
    inputs = _toy_inputs()
    reconstructor = TinyModuleReconstructor()
    with pytest.raises(ValueError, match="must be frozen"):
        assert_frozen_reconstructor(reconstructor)

    freeze_reconstructor(reconstructor)
    gain_before = reconstructor.gain.detach().clone()
    residual = nn.Parameter(torch.zeros_like(inputs["base_latent"]))
    losses = latent_adaptation_objective(
        reconstructor=reconstructor,
        y_theta=inputs["y_theta"],
        theta_mask=inputs["theta_mask"],
        full_mask=inputs["full_mask"],
        sensitivity=inputs["sensitivity"],
        base_latent=inputs["base_latent"],
        residual=residual,
        y_lambda=inputs["y_lambda"],
        lambda_mask=inputs["lambda_mask"],
        latent_l2_weight=1e-3,
        measurement_operator=_toy_measurement_operator,
    )
    losses.total.backward()

    assert residual.grad is not None
    assert torch.count_nonzero(residual.grad) > 0
    assert reconstructor.gain.grad is None
    torch.testing.assert_close(reconstructor.gain, gain_before)


def test_optimizer_factory_cannot_expand_trainable_scope() -> None:
    inputs = _toy_inputs()
    extra = nn.Parameter(torch.tensor(0.0))

    def unsafe_factory(parameters: Any) -> torch.optim.Optimizer:
        return torch.optim.SGD([*parameters, extra], lr=0.1)

    with pytest.raises(ValueError, match="exactly the volume residual"):
        guarded_latent_adaptation(
            reconstructor=RecordingReconstructor(),
            y_theta=inputs["y_theta"],
            theta_mask=inputs["theta_mask"],
            full_mask=inputs["full_mask"],
            sensitivity=inputs["sensitivity"],
            base_latent=inputs["base_latent"],
            y_lambda=inputs["y_lambda"],
            lambda_mask=inputs["lambda_mask"],
            y_gamma=inputs["y_gamma"],
            gamma_mask=inputs["gamma_mask"],
            config=GuardedAdaptationConfig(max_steps=1),
            measurement_operator=_toy_measurement_operator,
            optimizer_factory=unsafe_factory,
        )


def test_partition_and_theta_support_are_fail_closed() -> None:
    inputs = _toy_inputs()
    overlapping_lambda = inputs["lambda_mask"].clone()
    overlapping_lambda[0] = 1.0
    with pytest.raises(ValueError, match="disjoint"):
        validate_measurement_partition(
            theta_mask=inputs["theta_mask"],
            lambda_mask=overlapping_lambda,
            gamma_mask=inputs["gamma_mask"],
            full_mask=inputs["full_mask"],
        )

    leaking_y_theta = inputs["y_theta"].clone()
    leaking_y_theta[..., 2] = 99.0
    with pytest.raises(ValueError, match="zero outside theta_mask"):
        latent_adaptation_objective(
            reconstructor=RecordingReconstructor(),
            y_theta=leaking_y_theta,
            theta_mask=inputs["theta_mask"],
            full_mask=inputs["full_mask"],
            sensitivity=inputs["sensitivity"],
            base_latent=inputs["base_latent"],
            residual=nn.Parameter(torch.zeros_like(inputs["base_latent"])),
            y_lambda=inputs["y_lambda"],
            lambda_mask=inputs["lambda_mask"],
            latent_l2_weight=0.0,
            measurement_operator=_toy_measurement_operator,
        )


def test_full_measurements_require_explicit_final_phase_gate() -> None:
    inputs = _toy_inputs()
    recorder = RecordingReconstructor()
    y_full = inputs["y_theta"] + inputs["y_lambda"] + inputs["y_gamma"]

    with pytest.raises(PermissionError, match="FINAL_FULL_MEASUREMENTS"):
        reconstruct_final_full_measurements(
            phase=ReconstructionPhase.ADAPTATION,
            reconstructor=recorder,
            y_full=y_full,
            full_mask=inputs["full_mask"],
            sensitivity=inputs["sensitivity"],
            latent=inputs["base_latent"],
        )
    assert recorder.calls == []

    output = reconstruct_final_full_measurements(
        phase=ReconstructionPhase.FINAL_FULL_MEASUREMENTS,
        reconstructor=recorder,
        y_full=y_full,
        full_mask=inputs["full_mask"],
        sensitivity=inputs["sensitivity"],
        latent=inputs["base_latent"],
    )

    assert output.is_complex()
    assert not output.requires_grad
    assert recorder.calls[-1]["keys"] == {
        "y_theta",
        "theta_mask",
        "full_mask",
        "sensitivity",
        "latent",
    }
    torch.testing.assert_close(recorder.calls[-1]["y_theta"], y_full)
    torch.testing.assert_close(recorder.calls[-1]["theta_mask"], inputs["full_mask"])
    assert recorder.calls[-1]["grad_enabled"] is False
