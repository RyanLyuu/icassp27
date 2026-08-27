from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import jsonschema
import pytest

import safetta_mri.safety_diagnostics as diagnostics_module
from safetta_mri.provenance import load_config_file
from safetta_mri.safety_diagnostics import (
    SafetyDiagnosticRow,
    build_safety_diagnostic_artifact,
    publish_safety_diagnostics,
    render_diagnostic_csv,
    render_diagnostic_json,
    summarize_safety_diagnostics,
    validate_diagnostic_rows,
    validate_safety_diagnostic_artifact,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA = PROJECT_ROOT / "schemas" / "safety_diagnostic_summary.schema.json"


def _row(
    *,
    volume_id: str,
    step: int,
    guard_score: float,
    nmse_harm_delta: float,
    acceptance_margin: float = 0.65,
    material_harm_margin: float = 0.10,
) -> SafetyDiagnosticRow:
    baseline_guard = 1.0
    baseline_nmse = 1.0
    nmse = baseline_nmse * (1.0 + nmse_harm_delta)
    return SafetyDiagnosticRow(
        volume_id=volume_id,
        condition_id="poisson-6x",
        step=step,
        guard_loss=baseline_guard * (1.0 - guard_score),
        guard_score=guard_score,
        nmse=nmse,
        psnr=30.0 - 10.0 * nmse_harm_delta,
        nmse_harm_delta=nmse_harm_delta,
        raw_harm=step != 0 and nmse_harm_delta > 0.0,
        material_harm=step != 0 and nmse_harm_delta > material_harm_margin,
        accepted=step != 0 and guard_score > acceptance_margin,
    )


def _baseline(volume_id: str) -> SafetyDiagnosticRow:
    return _row(volume_id=volume_id, step=0, guard_score=0.0, nmse_harm_delta=0.0)


def _main_rows() -> tuple[SafetyDiagnosticRow, ...]:
    return (
        _baseline("vol-001"),
        _row(volume_id="vol-001", step=1, guard_score=0.9, nmse_harm_delta=-0.5),
        _row(volume_id="vol-001", step=2, guard_score=0.6, nmse_harm_delta=0.2),
        _baseline("vol-002"),
        _row(volume_id="vol-002", step=1, guard_score=0.7, nmse_harm_delta=-0.5),
        _row(volume_id="vol-002", step=2, guard_score=0.1, nmse_harm_delta=0.2),
    )


def test_summary_computes_guard_discrimination_confusion_and_utility() -> None:
    summary = summarize_safety_diagnostics(
        _main_rows(),
        acceptance_margin=0.65,
        material_harm_margin=0.10,
    )

    assert summary["counts"] == {
        "volumes": 2,
        "cases": 2,
        "candidates": 4,
        "accepted": 2,
        "rejected": 2,
        "material_harm": 2,
    }
    assert summary["harm_detection"]["auroc"] == pytest.approx(1.0)
    assert summary["harm_detection"]["reason"] is None
    assert summary["acceptance"]["accepted_fraction"] == pytest.approx(0.5)
    assert summary["acceptance"]["false_acceptance_numerator"] == 0
    assert summary["acceptance"]["false_acceptance_denominator"] == 2
    assert summary["acceptance"]["false_acceptance_rate"] == pytest.approx(0.0)
    assert summary["acceptance"]["false_rejection_numerator"] == 0
    assert summary["acceptance"]["false_rejection_denominator"] == 2
    assert summary["acceptance"]["false_rejection_rate"] == pytest.approx(0.0)
    assert summary["utility"]["mean_accepted_nmse_gain"] == pytest.approx(0.5)
    assert summary["utility"]["retained_positive_gain"] == pytest.approx(1.0)
    assert summary["risk_coverage"][0] == {
        "threshold": pytest.approx(0.9),
        "accepted": 1,
        "coverage": pytest.approx(0.25),
        "material_harm_risk": pytest.approx(0.0),
        "mean_nmse_gain": pytest.approx(0.5),
    }
    assert set(summary["by_condition"]) == {"poisson-6x"}


def test_tied_guard_scores_contribute_half_to_auroc() -> None:
    rows = (
        _baseline("vol-001"),
        _row(volume_id="vol-001", step=1, guard_score=0.9, nmse_harm_delta=-0.2),
        _row(volume_id="vol-001", step=2, guard_score=0.6, nmse_harm_delta=-0.1),
        _baseline("vol-002"),
        _row(volume_id="vol-002", step=1, guard_score=0.6, nmse_harm_delta=0.2),
        _row(volume_id="vol-002", step=2, guard_score=0.1, nmse_harm_delta=0.3),
    )

    summary = summarize_safety_diagnostics(
        rows,
        acceptance_margin=0.65,
        material_harm_margin=0.10,
    )

    assert summary["harm_detection"]["auroc"] == pytest.approx(0.875)


def test_unavailable_statistics_are_null_with_reasons() -> None:
    rows = (
        _baseline("vol-001"),
        _row(volume_id="vol-001", step=1, guard_score=0.5, nmse_harm_delta=-0.2),
        _baseline("vol-002"),
        _row(volume_id="vol-002", step=1, guard_score=0.5, nmse_harm_delta=-0.1),
    )

    summary = summarize_safety_diagnostics(
        rows,
        acceptance_margin=0.65,
        material_harm_margin=0.10,
    )

    assert summary["association"]["spearman"] == {
        "value": None,
        "reason": "constant_guard_score",
        "n": 2,
    }
    assert summary["harm_detection"]["auroc"] is None
    assert summary["harm_detection"]["reason"] == "requires_safe_and_material_harm_classes"
    assert summary["acceptance"]["false_acceptance_rate"] is None
    assert summary["acceptance"]["false_acceptance_reason"] == "no_accepted_candidates"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda rows: (*rows, rows[1]), "duplicate diagnostic row"),
        (lambda rows: rows[1:], "exactly one step-zero baseline"),
        (lambda rows: (replace(rows[0], guard_loss=float("nan")), *rows[1:]), "finite"),
        (
            lambda rows: (rows[0], replace(rows[1], guard_score=0.1), *rows[2:]),
            "guard_score",
        ),
        (
            lambda rows: (rows[0], replace(rows[1], raw_harm=True), *rows[2:]),
            "raw_harm",
        ),
    ],
)
def test_row_validation_fails_closed(
    mutation: Callable[
        [tuple[SafetyDiagnosticRow, ...]],
        tuple[SafetyDiagnosticRow, ...],
    ],
    message: str,
) -> None:
    rows = _main_rows()
    changed = mutation(rows)

    with pytest.raises(ValueError, match=message):
        validate_diagnostic_rows(
            changed,
            acceptance_margin=0.65,
            material_harm_margin=0.10,
        )


@pytest.mark.parametrize(
    ("acceptance_margin", "material_harm_margin", "epsilon"),
    [(-0.1, 0.1, 1e-12), (1.0, 0.1, 1e-12), (0.1, -0.1, 1e-12), (0.1, 0.1, 0.0)],
)
def test_invalid_diagnostic_margins_fail(
    acceptance_margin: float,
    material_harm_margin: float,
    epsilon: float,
) -> None:
    with pytest.raises(ValueError):
        summarize_safety_diagnostics(
            _main_rows(),
            acceptance_margin=acceptance_margin,
            material_harm_margin=material_harm_margin,
            epsilon=epsilon,
        )


def _artifact() -> dict[str, object]:
    return build_safety_diagnostic_artifact(
        _main_rows(),
        analysis_id="safetta_guard_proxy_dev_v1",
        created_at_utc=datetime(2026, 8, 24, tzinfo=UTC),
        acceptance_margin=0.65,
        material_harm_margin=0.10,
    )


def test_diagnostic_artifact_and_schema_are_strict_and_self_consistent() -> None:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    artifact = _artifact()

    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(artifact, schema)
    validate_safety_diagnostic_artifact(artifact, rows=_main_rows(), schema_path=SCHEMA)
    assert artifact["artifact_type"] == "safetta_mri_safety_diagnostic_summary_v1"
    assert artifact["phase"] == "development_target_evaluation"
    assert artifact["input"]["row_count"] == 6  # type: ignore[index]

    tampered = copy.deepcopy(artifact)
    del tampered["summary"]["counts"]  # type: ignore[index]
    with pytest.raises(jsonschema.ValidationError):
        validate_safety_diagnostic_artifact(tampered, schema_path=SCHEMA)


def test_diagnostic_rendering_is_deterministic_and_rejects_nan() -> None:
    rows = _main_rows()
    artifact = _artifact()

    assert render_diagnostic_json(artifact) == render_diagnostic_json(copy.deepcopy(artifact))
    csv_bytes = render_diagnostic_csv(tuple(reversed(rows)))
    assert csv_bytes == render_diagnostic_csv(rows)
    assert csv_bytes.splitlines()[0].decode() == (
        "volume_id,condition_id,step,guard_loss,guard_score,nmse,psnr,"
        "nmse_harm_delta,raw_harm,material_harm,accepted"
    )

    invalid = copy.deepcopy(artifact)
    invalid["summary"]["association"]["spearman"]["value"] = float("nan")  # type: ignore[index]
    with pytest.raises(ValueError, match="JSON"):
        render_diagnostic_json(invalid)


def test_publication_is_exclusive_and_roundtrips(tmp_path: Path) -> None:
    rows = _main_rows()
    artifact = _artifact()
    summary_path = tmp_path / "summary.json"
    rows_path = tmp_path / "rows.csv"

    publish_safety_diagnostics(
        artifact,
        rows=rows,
        summary_path=summary_path,
        rows_path=rows_path,
        schema_path=SCHEMA,
    )

    assert json.loads(summary_path.read_text(encoding="utf-8")) == artifact
    assert rows_path.read_bytes() == render_diagnostic_csv(rows)
    with pytest.raises(FileExistsError):
        publish_safety_diagnostics(
            artifact,
            rows=rows,
            summary_path=summary_path,
            rows_path=rows_path,
            schema_path=SCHEMA,
        )


def test_second_publish_failure_rolls_back_first(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    real_link = diagnostics_module.os.link
    calls = 0

    def fail_second(source: Path, destination: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected second-link failure")
        real_link(source, destination)

    monkeypatch.setattr(diagnostics_module.os, "link", fail_second)
    summary_path = tmp_path / "summary.json"
    rows_path = tmp_path / "rows.csv"

    with pytest.raises(OSError, match="second-link"):
        publish_safety_diagnostics(
            _artifact(),
            rows=_main_rows(),
            summary_path=summary_path,
            rows_path=rows_path,
            schema_path=SCHEMA,
        )

    assert not summary_path.exists()
    assert not rows_path.exists()
    assert list(tmp_path.glob(".*.tmp")) == []


def test_repository_protocol_prespecifies_development_guard_diagnostics() -> None:
    protocol = load_config_file(PROJECT_ROOT / "configs" / "protocol.yaml")
    assert isinstance(protocol, dict)
    diagnostics = protocol["development_safety_diagnostics"]

    assert diagnostics == {
        "phase": "development_target_evaluation",
        "development_only_target_evaluation": True,
        "target_use": "offline_after_adaptation_return_only",
        "deployment_influence": "forbidden",
        "checkpoint_scope": "step_zero_and_every_reached_guard_checkpoint",
        "step_zero_role": "baseline_only_excluded_from_candidate_statistics",
        "acceptance_margin": protocol["adaptation"][
            "minimum_relative_guard_improvement"
        ],
        "acceptance_margin_source": (
            "adaptation.minimum_relative_guard_improvement"
        ),
        "material_harm_margin": protocol["failure_gates"][
            "material_harm_relative_nmse_threshold"
        ],
        "material_harm_margin_source": (
            "failure_gates.material_harm_relative_nmse_threshold"
        ),
        "metrics": [
            "spearman_guard_score_vs_negative_nmse_harm_delta",
            "harmful_update_detection_auroc",
            "false_acceptance_rate",
            "false_rejection_rate",
            "accepted_fraction",
            "mean_accepted_nmse_gain",
            "retained_positive_gain",
            "risk_coverage_curve",
        ],
        "artifact_schema": "schemas/safety_diagnostic_summary.schema.json",
    }
