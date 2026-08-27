from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from safetta_mri.precision_planning import (
    build_precision_plan,
    paired_t_power,
    standardized_paired_mde,
    unique_volume_count_from_expected_design,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_standardized_mde_hits_target_and_decreases_with_volume_count() -> None:
    alpha = 0.05 / 3.0
    first = standardized_paired_mde(volume_count=50, alpha=alpha, target_power=0.90)
    second = standardized_paired_mde(volume_count=100, alpha=alpha, target_power=0.90)
    assert first > second > 0.0
    assert paired_t_power(standardized_effect=first, volume_count=50, alpha=alpha) == pytest.approx(
        0.90, abs=1.0e-9
    )


def test_plan_reports_only_prospective_sensitivity_and_optional_sd_scenarios() -> None:
    plan = build_precision_plan(volume_count=80, assumed_log_nmse_sds=[0.1, 0.2]).as_dict()
    assert plan["planning_alpha"] == pytest.approx(0.05 / 3.0)
    assert plan["observed_power_reported"] is False
    assert plan["assumed_log_nmse_sd_scenarios"] == [0.1, 0.2]
    improvements = plan["relative_nmse_improvement_mde_scenarios"]
    assert 0.0 < improvements[0] < improvements[1] < 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"volume_count": 1, "alpha": 0.05, "target_power": 0.9},
        {"volume_count": 10, "alpha": 0.05, "target_power": 0.01},
        {"volume_count": 10, "alpha": 0.0, "target_power": 0.9},
    ],
)
def test_invalid_mde_inputs_fail(kwargs: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        standardized_paired_mde(**kwargs)  # type: ignore[arg-type]


def test_expected_design_count_requires_exact_declared_coverage() -> None:
    design = {
        "volume_ids": ["v1", "v2"],
        "cells": [{"volume_id": "v1"}, {"volume_id": "v2"}],
    }
    assert unique_volume_count_from_expected_design(design) == 2
    design["cells"] = [{"volume_id": "v1"}]
    with pytest.raises(ValueError, match="cover every"):
        unique_volume_count_from_expected_design(design)


def test_cli_explicit_count_is_not_design_bound_or_formal_and_refuses_overwrite(
    tmp_path: Path,
) -> None:
    output = tmp_path / "precision.json"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "plan_precision.py"),
        "--volume-count",
        "80",
        "--output",
        str(output),
    ]
    first = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    assert first.returncode == 0, first.stderr
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert artifact["expected_design_bound"] is False
    assert artifact["formal_inference_evidence_allowed"] is False
    assert artifact["expected_design_artifact_sha256"] is None
    second = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    assert second.returncode != 0


def test_schema_is_strict_json_with_expected_identity() -> None:
    schema = json.loads(
        (PROJECT_ROOT / "schemas" / "precision_plan.schema.json").read_text(encoding="utf-8")
    )
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["additionalProperties"] is False
    assert schema["properties"]["artifact_type"]["const"] == (
        "safetta_mri_prospective_precision_plan_v1"
    )
