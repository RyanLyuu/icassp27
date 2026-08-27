"""Tests for the diagnostic synthetic inference-calibration command."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "simulate_inference_calibration.py"
SPEC = importlib.util.spec_from_file_location("simulate_inference_calibration", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

CalibrationConfig = MODULE.CalibrationConfig
run_calibration = MODULE.run_calibration
wilson_interval = MODULE.wilson_interval


def _small_config(**overrides: object) -> object:
    values = {
        "simulations": 20,
        "volumes": 8,
        "training_seeds": 3,
        "bootstrap_replicates": 100,
        "permutations": 100,
        "volume_effect_sd": 0.03,
        "seed_effect_sd": 0.04,
        "volume_seed_effect_sd": 0.02,
        "rng_seed": 71,
    }
    values.update(overrides)
    return CalibrationConfig(**values)


def test_wilson_interval_is_bounded_and_contains_observed_rate() -> None:
    for events in (0, 25, 50):
        low, high = wilson_interval(events, 50)
        estimate = events / 50
        assert 0.0 <= low <= estimate <= high <= 1.0
    with pytest.raises(ValueError, match="positive"):
        wilson_interval(0, 0)


def test_calibration_reports_all_rates_without_declaring_a_pass() -> None:
    first = run_calibration(_small_config())
    second = run_calibration(_small_config())

    assert first == second
    assert first["analysis_version"] == "3.0.0"
    assert first["calibration_status"] == "diagnostic_only_no_acceptance_decision"
    assert first["formal_validation_permitted"] is False
    assert "conditional" in first["inferential_target"]
    rates = first["rates"]
    assert set(rates["raw_type_i"]) == {"P_vs_B5", "P_vs_B4", "factorial_interaction"}
    for group in ("raw_type_i", "holm_type_i", "marginal_ci_coverage"):
        for record in rates[group].values():
            assert record["trials"] == 20
            assert record["monte_carlo_ci_low"] <= record["estimate"]
            assert record["estimate"] <= record["monte_carlo_ci_high"]
    assert rates["holm_fwer"]["trials"] == 20
    assert rates["c0_boundary_false_no_harm"]["trials"] == 20


def test_cli_emits_parseable_diagnostic_json() -> None:
    environment = os.environ.copy()
    prior_pythonpath = environment.get("PYTHONPATH")
    source_path = str(PROJECT_ROOT / "src")
    environment["PYTHONPATH"] = (
        source_path if not prior_pythonpath else source_path + os.pathsep + prior_pythonpath
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--simulations",
            "20",
            "--volumes",
            "8",
            "--training-seeds",
            "3",
            "--bootstrap-replicates",
            "100",
            "--permutations",
            "100",
            "--rng-seed",
            "19",
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)

    assert payload["schema_version"] == "safetta-inference-calibration-v1"
    assert payload["calibration_status"] == "diagnostic_only_no_acceptance_decision"
    assert payload["config"]["seed_target"] == "fixed_conditional"
    assert payload["config"]["pvalue_method"] == "studentized_wild_bootstrap"


def test_calibration_rejects_too_few_outer_simulations() -> None:
    with pytest.raises(ValueError, match="simulations"):
        run_calibration(_small_config(simulations=19))
