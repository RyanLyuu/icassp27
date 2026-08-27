from __future__ import annotations

import inspect
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor

from safetta_mri.adaptation import (
    AdaptationCheckpoint,
    AdaptationRecord,
    GuardedAdaptationResult,
    guarded_latent_adaptation,
)
from safetta_mri.safety_diagnostic_runner import (
    DiagnosticPhase,
    diagnostic_rows_from_observations,
    evaluate_completed_adaptation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA = PROJECT_ROOT / "schemas" / "safety_diagnostic_summary.schema.json"


def _result() -> GuardedAdaptationResult:
    base = torch.tensor([0.5])
    checkpoints = (
        AdaptationCheckpoint(0, torch.tensor([0.0]), 1.0, True),
        AdaptationCheckpoint(1, torch.tensor([0.4]), 0.2, True),
        AdaptationCheckpoint(2, torch.tensor([-0.2]), 0.8, False),
    )
    history = (
        AdaptationRecord(0, None, None, None, None, 1.0, True),
        AdaptationRecord(1, 0.8, 0.8, 0.0, 0.1, 0.2, True),
        AdaptationRecord(2, 0.7, 0.7, 0.0, 0.1, 0.8, False),
    )
    return GuardedAdaptationResult(
        selected_residual=checkpoints[1].residual.clone(),
        selected_latent=base + checkpoints[1].residual,
        last_residual=checkpoints[2].residual.clone(),
        best_step=1,
        best_guard_loss=0.2,
        selected_step=1,
        steps_completed=2,
        baseline_guard_loss=1.0,
        selected_guard_loss=0.2,
        acceptance_gate_passed=True,
        stopped_early=False,
        rolled_back=True,
        stop_reason="max_steps",
        history=history,
        checkpoints=checkpoints,
    )


def test_evaluator_uses_target_only_after_adaptation_and_preserves_selection() -> None:
    result = _result()
    base_latent = torch.tensor([0.5])
    target = torch.ones(1, 8, 8)
    calls: list[float] = []
    selected_before = result.selected_latent.clone()

    def reconstruct(latent: Tensor) -> Tensor:
        calls.append(float(latent.item()))
        return latent[0].expand_as(target).clone()

    rows = evaluate_completed_adaptation(
        phase=DiagnosticPhase.DEVELOPMENT_TARGET_EVALUATION,
        result=result,
        base_latent=base_latent,
        target=target,
        reconstruct=reconstruct,
        volume_id="vol-001",
        condition_id="poisson-6x",
        data_range=1.0,
        acceptance_margin=0.1,
        material_harm_margin=0.1,
    )

    assert calls == pytest.approx([0.5, 0.9, 0.3])
    assert [row.step for row in rows] == [0, 1, 2]
    assert [row.guard_score for row in rows] == pytest.approx([0.0, 0.8, 0.2])
    assert [row.nmse for row in rows] == pytest.approx([0.25, 0.01, 0.49])
    assert [row.nmse_harm_delta for row in rows] == pytest.approx([0.0, -0.96, 0.96])
    assert [row.accepted for row in rows] == [False, True, True]
    assert [row.material_harm for row in rows] == [False, False, True]
    torch.testing.assert_close(result.selected_latent, selected_before)


def test_formal_adaptation_api_has_no_target_or_metric_callback() -> None:
    parameters = inspect.signature(guarded_latent_adaptation).parameters

    assert "target" not in parameters
    assert "reference" not in parameters
    assert "target_metric" not in parameters


def test_wrong_phase_is_rejected_before_reconstruction() -> None:
    calls: list[Tensor] = []

    with pytest.raises(ValueError, match="explicit development phase"):
        evaluate_completed_adaptation(
            phase="development_target_evaluation",  # type: ignore[arg-type]
            result=_result(),
            base_latent=torch.tensor([0.5]),
            target=torch.ones(1, 8, 8),
            reconstruct=lambda latent: calls.append(latent) or torch.ones(1, 8, 8),
            volume_id="vol-001",
            condition_id="poisson-6x",
            data_range=1.0,
            acceptance_margin=0.1,
        )

    assert calls == []


def test_mismatched_trace_is_rejected_before_reconstruction() -> None:
    result = _result()
    broken = replace(
        result,
        checkpoints=(
            result.checkpoints[0],
            replace(result.checkpoints[1], guard_loss=0.3),
            result.checkpoints[2],
        ),
    )
    calls: list[Tensor] = []

    with pytest.raises(ValueError, match="scalar history"):
        evaluate_completed_adaptation(
            phase=DiagnosticPhase.DEVELOPMENT_TARGET_EVALUATION,
            result=broken,
            base_latent=torch.tensor([0.5]),
            target=torch.ones(1, 8, 8),
            reconstruct=lambda latent: calls.append(latent) or torch.ones(1, 8, 8),
            volume_id="vol-001",
            condition_id="poisson-6x",
            data_range=1.0,
            acceptance_margin=0.1,
        )

    assert calls == []


@pytest.mark.parametrize("failure", ["shape", "nonfinite"])
def test_invalid_reconstruction_fails_closed(failure: str) -> None:
    target = torch.ones(1, 8, 8)

    def reconstruct(latent: Tensor) -> Tensor:
        if failure == "shape":
            return torch.ones(8, 8)
        output = latent[0].expand_as(target).clone()
        output[0, 0, 0] = float("nan")
        return output

    with pytest.raises(ValueError, match="reconstruction"):
        evaluate_completed_adaptation(
            phase=DiagnosticPhase.DEVELOPMENT_TARGET_EVALUATION,
            result=_result(),
            base_latent=torch.tensor([0.5]),
            target=target,
            reconstruct=reconstruct,
            volume_id="vol-001",
            condition_id="poisson-6x",
            data_range=1.0,
            acceptance_margin=0.1,
        )


def _observations() -> list[dict[str, object]]:
    phase = "development_target_evaluation"
    return [
        {
            "phase": phase,
            "volume_id": "vol-001",
            "condition_id": "poisson-6x",
            "step": 0,
            "guard_loss": 1.0,
            "nmse": 1.0,
            "psnr": 20.0,
        },
        {
            "phase": phase,
            "volume_id": "vol-001",
            "condition_id": "poisson-6x",
            "step": 1,
            "guard_loss": 0.1,
            "nmse": 0.5,
            "psnr": 23.0,
        },
        {
            "phase": phase,
            "volume_id": "vol-001",
            "condition_id": "poisson-6x",
            "step": 2,
            "guard_loss": 0.4,
            "nmse": 1.2,
            "psnr": 19.0,
        },
        {
            "phase": phase,
            "volume_id": "vol-002",
            "condition_id": "poisson-6x",
            "step": 0,
            "guard_loss": 1.0,
            "nmse": 1.0,
            "psnr": 20.0,
        },
        {
            "phase": phase,
            "volume_id": "vol-002",
            "condition_id": "poisson-6x",
            "step": 1,
            "guard_loss": 0.3,
            "nmse": 0.5,
            "psnr": 23.0,
        },
        {
            "phase": phase,
            "volume_id": "vol-002",
            "condition_id": "poisson-6x",
            "step": 2,
            "guard_loss": 0.9,
            "nmse": 1.2,
            "psnr": 19.0,
        },
    ]


def test_observation_rows_are_derived_not_trusted() -> None:
    rows = diagnostic_rows_from_observations(
        _observations(),
        acceptance_margin=0.65,
        material_harm_margin=0.10,
    )

    assert [row.guard_score for row in rows if row.step != 0] == pytest.approx(
        [0.9, 0.6, 0.7, 0.1]
    )
    assert [row.accepted for row in rows if row.step != 0] == [True, False, True, False]
    assert [row.material_harm for row in rows if row.step != 0] == [
        False,
        True,
        False,
        True,
    ]

    invalid = _observations()
    invalid[1]["accepted"] = True
    with pytest.raises(ValueError, match="exact fields"):
        diagnostic_rows_from_observations(
            invalid,
            acceptance_margin=0.65,
            material_harm_margin=0.10,
        )


def test_safety_diagnostic_cli_publishes_schema_valid_artifacts(tmp_path: Path) -> None:
    input_path = tmp_path / "observations.json"
    summary_path = tmp_path / "summary.json"
    rows_path = tmp_path / "rows.csv"
    input_path.write_text(json.dumps(_observations()) + "\n", encoding="utf-8")
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "run_safety_diagnostics.py"),
        "--input",
        str(input_path),
        "--summary-output",
        str(summary_path),
        "--rows-output",
        str(rows_path),
        "--analysis-id",
        "safetta_cli_fixture_v1",
        "--created-at-utc",
        "2026-08-24T00:00:00+00:00",
        "--acceptance-margin",
        "0.65",
        "--material-harm-margin",
        "0.10",
        "--schema",
        str(SCHEMA),
    ]

    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    artifact = json.loads(summary_path.read_text(encoding="utf-8"))
    assert artifact["analysis_id"] == "safetta_cli_fixture_v1"
    assert artifact["summary"]["harm_detection"]["auroc"] == pytest.approx(1.0)
    assert rows_path.read_text(encoding="utf-8").splitlines()[1].startswith(
        "vol-001,poisson-6x,0,"
    )

    repeated = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert repeated.returncode != 0
    assert "already exists" in repeated.stderr
