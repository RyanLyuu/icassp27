"""Tests for development-only classical MRI engineering candidates."""

from __future__ import annotations

import inspect
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import safetta_mri.baselines as baselines
from safetta_mri.baselines import (
    BaselineExecutionError,
    ClassicalBaselinesConfig,
    classical_baseline_config_sha256,
    load_classical_baselines_config,
    parse_classical_baselines_config,
    run_complex_tv_sense,
    run_zero_filled_sense,
)
from safetta_mri.operators import multi_coil_forward
from safetta_mri.preprocessing import preprocess_theta_kspace_per_slice
from safetta_mri.synthetic import generate_complex_phantom, generate_sensitivity_maps

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def baseline_config() -> ClassicalBaselinesConfig:
    loaded = load_classical_baselines_config(ROOT / "configs" / "classical_baselines.yaml")
    return replace(loaded, tv_sense=replace(loaded.tv_sense, maximum_iterations=5))


@pytest.fixture()
def volume_case() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    height, width, coils, slices = 16, 24, 4, 2
    base = generate_complex_phantom(height, width)
    image = torch.stack((base, torch.roll(base, shifts=1, dims=-2)))
    sensitivity = generate_sensitivity_maps(coils, height, width)
    sensitivity = sensitivity.unsqueeze(0).expand(slices, -1, -1, -1).contiguous()
    full_kspace = multi_coil_forward(image, sensitivity, torch.ones(width, dtype=torch.bool))

    full_mask = torch.zeros(width, dtype=torch.bool)
    full_mask[[0, 3, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 23]] = True
    theta_mask = full_mask.clone()
    acs_mask = torch.zeros(width, dtype=torch.bool)
    acs_mask[9:15] = True
    return full_kspace, full_mask, theta_mask, acs_mask


def _config_mapping() -> dict[str, object]:
    return {
        "schema_version": 1,
        "engineering_candidate_only": True,
        "tuning_scope": "development_only",
        "shared_preprocessing": {
            "sensitivity_estimator_id": "engineering-acs-zero-fill-rss-v1",
            "normalization_unit": "theta_per_slice_rms_then_full_acquired",
            "measurement_mask_role": "full_acquired_mask",
        },
        "zero_filled_sense": {
            "enabled": True,
            "method_id": "zero-filled-normalized-sense-adjoint-engineering-v1",
        },
        "tv_sense": {
            "enabled": True,
            "method_id": "complex-tv-sense-engineering-v1",
            "objective_id": "complex-smoothed-tv-sense-penalized-least-squares-v1",
            "maximum_iterations": 5,
            "regularization_lambda": 0.002,
            "initial_step_size": 1.0,
            "minimum_step_size": 1e-6,
            "backtracking_factor": 0.5,
            "maximum_backtracking_steps": 20,
            "armijo_coefficient": 1e-4,
            "data_fidelity_nonincrease_tolerance": 0.0,
            "gradient_tolerance": 1e-7,
            "relative_objective_tolerance": 1e-8,
            "smoothing_epsilon": 1e-3,
        },
    }


def _normalized_inputs(
    kspace: torch.Tensor,
    full_mask: torch.Tensor,
    theta_mask: torch.Tensor,
    acs_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    view = full_mask.reshape(1, 1, 1, -1)
    y_theta = torch.where(view, kspace, torch.zeros((), dtype=kspace.dtype))
    preprocessing = preprocess_theta_kspace_per_slice(y_theta, theta_mask, acs_mask)
    normalized_y = y_theta / preprocessing.scale.reshape(-1, 1, 1, 1)
    return normalized_y, preprocessing.sensitivity_maps, preprocessing.scale


def test_config_is_strict_development_only_and_loads_repository_candidate(
    baseline_config: ClassicalBaselinesConfig,
) -> None:
    assert baseline_config.engineering_candidate_only is True
    assert baseline_config.tuning_scope == "development_only"
    assert baseline_config.tv_sense.maximum_iterations == 5
    assert len(classical_baseline_config_sha256(baseline_config)) == 64

    unknown = _config_mapping()
    unknown["extra"] = 1
    with pytest.raises(ValueError, match="unknown=extra"):
        parse_classical_baselines_config(unknown)

    wrong_scope = _config_mapping()
    wrong_scope["tuning_scope"] = "evaluation"
    with pytest.raises(ValueError, match="development only"):
        parse_classical_baselines_config(wrong_scope)


@pytest.mark.parametrize("forbidden", ["test_operator", "seal_path", "sealed_manifest"])
def test_config_rejects_evaluation_and_sealing_fields_anywhere(forbidden: str) -> None:
    raw = _config_mapping()
    tv = raw["tv_sense"]
    assert isinstance(tv, dict)
    tv[forbidden] = "not-allowed"
    with pytest.raises(ValueError, match="forbidden evaluation/sealing field"):
        parse_classical_baselines_config(raw)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("maximum_iterations", 0),
        ("regularization_lambda", -1.0),
        ("initial_step_size", float("nan")),
        ("minimum_step_size", 2.0),
        ("backtracking_factor", 1.0),
        ("maximum_backtracking_steps", -1),
        ("armijo_coefficient", 0.0),
        ("data_fidelity_nonincrease_tolerance", -1.0),
        ("gradient_tolerance", -1.0),
        ("relative_objective_tolerance", float("inf")),
        ("smoothing_epsilon", 0.0),
    ],
)
def test_config_rejects_invalid_explicit_tv_controls(field: str, value: object) -> None:
    raw = _config_mapping()
    tv = raw["tv_sense"]
    assert isinstance(tv, dict)
    tv[field] = value
    with pytest.raises((TypeError, ValueError)):
        parse_classical_baselines_config(raw)


def test_public_reconstructors_have_no_target_or_reference_input() -> None:
    forbidden = {"target", "reference", "target_magnitude", "full_reference_kspace"}
    for function in (run_zero_filled_sense, run_complex_tv_sense):
        assert not (set(inspect.signature(function).parameters) & forbidden)


def test_zero_filled_is_exact_normalized_adjoint_and_uses_full_acquired_mask(
    baseline_config: ClassicalBaselinesConfig,
    volume_case: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    kspace, full_mask, theta_mask, acs_mask = volume_case
    result = run_zero_filled_sense(
        y_acquired=kspace,
        full_mask=full_mask,
        theta_mask=theta_mask,
        acs_mask=acs_mask,
        config=baseline_config,
    )
    normalized_y, sensitivity, scale = _normalized_inputs(kspace, full_mask, theta_mask, acs_mask)
    numerator = baselines.multi_coil_adjoint(normalized_y, sensitivity, full_mask)
    expected_normalized = numerator / sensitivity.abs().square().sum(dim=-3)
    expected = expected_normalized * scale.reshape(-1, 1, 1)

    torch.testing.assert_close(result.reconstruction, expected, rtol=0, atol=0)
    assert result.diagnostics.acquired_line_count == int(full_mask.sum())
    assert result.diagnostics.normalization_unit == "theta_per_slice_rms_then_full_acquired"
    assert result.diagnostics.measurement_mask_role == "full_acquired_mask"
    assert result.diagnostics.manuscript_evidence_allowed is False
    assert result.diagnostics.sealed_analysis_compatible is False
    assert result.diagnostics.peak_gpu_memory_bytes is None
    assert result.diagnostics.elapsed_seconds >= 0.0
    assert result.diagnostics.config_semantic_sha256 == classical_baseline_config_sha256(
        baseline_config
    )


def test_unacquired_values_and_nonfinite_fake_target_cannot_change_reconstruction(
    baseline_config: ClassicalBaselinesConfig,
    volume_case: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    kspace, full_mask, theta_mask, acs_mask = volume_case
    changed = kspace.clone()
    torch.manual_seed(991)
    perturbation = torch.complex(
        torch.randn_like(changed.real[..., ~full_mask]),
        torch.randn_like(changed.real[..., ~full_mask]),
    )
    changed[..., ~full_mask] = 1e5 * perturbation
    changed[0, 0, 0, ~full_mask] = torch.complex(
        torch.full_like(changed[0, 0, 0, ~full_mask].real, float("nan")),
        torch.zeros_like(changed[0, 0, 0, ~full_mask].real),
    )

    original = run_zero_filled_sense(
        y_acquired=kspace,
        full_mask=full_mask,
        theta_mask=theta_mask,
        acs_mask=acs_mask,
        config=baseline_config,
    )
    perturbed = run_zero_filled_sense(
        y_acquired=changed,
        full_mask=full_mask,
        theta_mask=theta_mask,
        acs_mask=acs_mask,
        config=baseline_config,
    )
    torch.testing.assert_close(original.reconstruction, perturbed.reconstruction, rtol=0, atol=0)
    assert original.diagnostics.data_fidelity_final == perturbed.diagnostics.data_fidelity_final


def test_tv_sense_is_deterministic_finite_and_monotone(
    baseline_config: ClassicalBaselinesConfig,
    volume_case: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    kspace, full_mask, theta_mask, acs_mask = volume_case
    first = run_complex_tv_sense(
        y_acquired=kspace,
        full_mask=full_mask,
        theta_mask=theta_mask,
        acs_mask=acs_mask,
        config=baseline_config,
    )
    second = run_complex_tv_sense(
        y_acquired=kspace,
        full_mask=full_mask,
        theta_mask=theta_mask,
        acs_mask=acs_mask,
        config=baseline_config,
    )

    torch.testing.assert_close(first.reconstruction, second.reconstruction, rtol=0, atol=0)
    assert first.diagnostics.objective_initial == second.diagnostics.objective_initial
    assert first.diagnostics.objective_final == second.diagnostics.objective_final
    assert torch.isfinite(first.reconstruction).all()
    assert first.diagnostics.iterations_completed <= baseline_config.tv_sense.maximum_iterations
    assert first.diagnostics.objective_final is not None
    assert first.diagnostics.objective_initial is not None
    assert first.diagnostics.objective_final <= first.diagnostics.objective_initial
    assert first.diagnostics.data_fidelity_final <= first.diagnostics.data_fidelity_initial
    assert first.diagnostics.relative_acquired_residual_final >= 0.0
    assert first.diagnostics.tv_penalty_final is not None
    assert first.diagnostics.tv_penalty_final > 0.0


def test_reported_tv_data_fidelity_matches_explicit_forward_operator(
    baseline_config: ClassicalBaselinesConfig,
    volume_case: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    kspace, full_mask, theta_mask, acs_mask = volume_case
    result = run_complex_tv_sense(
        y_acquired=kspace,
        full_mask=full_mask,
        theta_mask=theta_mask,
        acs_mask=acs_mask,
        config=baseline_config,
    )
    normalized_y, sensitivity, scale = _normalized_inputs(kspace, full_mask, theta_mask, acs_mask)
    normalized_reconstruction = result.reconstruction / scale.reshape(-1, 1, 1)
    predicted = multi_coil_forward(normalized_reconstruction, sensitivity, full_mask)
    residual = predicted[..., full_mask] - normalized_y[..., full_mask]
    explicit_data_fidelity = 0.5 * residual.abs().square().mean()
    explicit_relative = torch.sqrt(
        residual.abs().square().sum()
        / torch.clamp(
            normalized_y[..., full_mask].abs().square().sum(),
            min=torch.finfo(normalized_y.real.dtype).tiny,
        )
    )

    assert result.diagnostics.data_fidelity_final == pytest.approx(
        float(explicit_data_fidelity), rel=2e-6, abs=1e-9
    )
    assert result.diagnostics.relative_acquired_residual_final == pytest.approx(
        float(explicit_relative), rel=2e-6, abs=1e-9
    )


def test_changing_an_acquired_non_acs_measurement_changes_full_mask_reconstruction(
    baseline_config: ClassicalBaselinesConfig,
    volume_case: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    kspace, full_mask, theta_mask, acs_mask = volume_case
    selected = int(torch.nonzero(full_mask & ~acs_mask, as_tuple=False)[0].item())
    changed = kspace.clone()
    changed[..., selected] += 0.25 + 0.5j
    original = run_zero_filled_sense(
        y_acquired=kspace,
        full_mask=full_mask,
        theta_mask=theta_mask,
        acs_mask=acs_mask,
        config=baseline_config,
    )
    altered = run_zero_filled_sense(
        y_acquired=changed,
        full_mask=full_mask,
        theta_mask=theta_mask,
        acs_mask=acs_mask,
        config=baseline_config,
    )
    assert not torch.equal(original.reconstruction, altered.reconstruction)


@pytest.mark.parametrize(
    "mutation",
    [
        "nonbinary",
        "theta_outside_full",
        "acs_outside_theta",
        "empty_full",
        "off_center_acs",
        "wrong_length",
    ],
)
def test_invalid_masks_fail_closed(
    mutation: str,
    baseline_config: ClassicalBaselinesConfig,
    volume_case: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    kspace, full_mask, theta_mask, acs_mask = volume_case
    if mutation == "nonbinary":
        full_mask = full_mask.float()
        full_mask[1] = 0.5
    elif mutation == "theta_outside_full":
        theta_mask = theta_mask.clone()
        theta_mask[1] = True
    elif mutation == "acs_outside_theta":
        theta_mask = theta_mask.clone()
        theta_mask[9] = False
    elif mutation == "empty_full":
        full_mask = torch.zeros_like(full_mask)
    elif mutation == "off_center_acs":
        acs_mask = torch.roll(acs_mask, shifts=1)
    else:
        full_mask = full_mask[:-1]
    with pytest.raises((TypeError, ValueError), match=r"binary|subset|at least one|centered|shape"):
        run_zero_filled_sense(
            y_acquired=kspace,
            full_mask=full_mask,
            theta_mask=theta_mask,
            acs_mask=acs_mask,
            config=baseline_config,
        )


def test_nonfinite_acquired_measurement_fails_closed(
    baseline_config: ClassicalBaselinesConfig,
    volume_case: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    kspace, full_mask, theta_mask, acs_mask = volume_case
    invalid = kspace.clone()
    selected = int(torch.nonzero(full_mask, as_tuple=False)[0].item())
    invalid[0, 0, 0, selected] = complex(float("nan"), 0.0)
    with pytest.raises(ValueError, match="finite"):
        run_zero_filled_sense(
            y_acquired=invalid,
            full_mask=full_mask,
            theta_mask=theta_mask,
            acs_mask=acs_mask,
            config=baseline_config,
        )


def test_oom_is_classified_without_emitting_input_details(
    monkeypatch: pytest.MonkeyPatch,
    baseline_config: ClassicalBaselinesConfig,
    volume_case: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    kspace, full_mask, theta_mask, acs_mask = volume_case

    def raise_oom(*_args: object, **_kwargs: object) -> None:
        raise torch.cuda.OutOfMemoryError("sensitive backend detail")

    monkeypatch.setattr(baselines, "_prepare_baseline_inputs", raise_oom)
    with pytest.raises(BaselineExecutionError, match=r"^out_of_memory$") as caught:
        run_zero_filled_sense(
            y_acquired=kspace,
            full_mask=full_mask,
            theta_mask=theta_mask,
            acs_mask=acs_mask,
            config=baseline_config,
        )
    assert caught.value.failure_code == "out_of_memory"
    assert "sensitive" not in str(caught.value)


def test_diagnostics_are_finite_json_primitives(
    baseline_config: ClassicalBaselinesConfig,
    volume_case: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    kspace, full_mask, theta_mask, acs_mask = volume_case
    result = run_complex_tv_sense(
        y_acquired=kspace,
        full_mask=full_mask,
        theta_mask=theta_mask,
        acs_mask=acs_mask,
        config=baseline_config,
    )
    payload = result.diagnostics.to_dict()
    assert payload["engineering_candidate_only"] is True
    assert payload["manuscript_evidence_allowed"] is False
    assert all(
        not isinstance(value, float) or torch.isfinite(torch.tensor(value))
        for value in payload.values()
    )


def test_nested_config_copy_does_not_hide_forbidden_field() -> None:
    raw = deepcopy(_config_mapping())
    shared = raw["shared_preprocessing"]
    assert isinstance(shared, dict)
    shared["test"] = {"seal": "bad"}
    with pytest.raises(ValueError, match="forbidden"):
        parse_classical_baselines_config(raw)
