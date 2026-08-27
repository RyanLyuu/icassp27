"""Strict evidence-chain tests for six-scenario inference calibration."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from safetta_mri.inference_calibration import (
    FAMILY,
    SCENARIO_KEYS,
    build_inference_calibration_manifest,
    validate_inference_calibration_manifest,
    wilson_interval,
)
from safetta_mri.provenance import canonical_config_hash, hash_artifact, load_config_file
from safetta_mri.statistics import (
    ANALYSIS_VERSION,
    FIXED_SEED_BOOTSTRAP_SCHEME,
    FIXED_SEED_INFERENTIAL_POPULATION,
)

PROJECT_ROOT = Path(__file__).parents[1]


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _rate(events: int, trials: int = 2000) -> dict[str, object]:
    low, high = wilson_interval(events, trials)
    return {
        "events": events,
        "trials": trials,
        "estimate": events / trials,
        "monte_carlo_confidence_level": 0.95,
        "monte_carlo_ci_low": low,
        "monte_carlo_ci_high": high,
    }


def _scenario(
    generator: str,
    target: str,
    *,
    volumes: int = 4,
    simulations: int = 2000,
    bootstrap_replicates: int = 2000,
    permutations: int = 5000,
    raw_events: int = 80,
) -> dict[str, object]:
    def rate(events: int) -> dict[str, object]:
        return _rate(events, simulations)

    return {
        "schema_version": "safetta-inference-calibration-v1",
        "analysis_version": ANALYSIS_VERSION,
        "calibration_status": "diagnostic_only_no_acceptance_decision",
        "formal_validation_permitted": False,
        "config": {
            "simulations": simulations,
            "volumes": volumes,
            "training_seeds": 3,
            "bootstrap_replicates": bootstrap_replicates,
            "permutations": permutations,
            "confidence_level": 0.95,
            "family_wise_alpha": 0.05,
            "volume_effect_sd": 0.03,
            "seed_effect_sd": 0.03,
            "volume_seed_effect_sd": 0.02,
            "distribution": generator,
            "seed_target": target,
            "pvalue_method": "studentized_wild_bootstrap",
            "rng_seed": {
                "gaussian": {
                    "fixed_conditional": 420101,
                    "random_superpopulation_stress": 420102,
                },
                "student_t3": {
                    "fixed_conditional": 420201,
                    "random_superpopulation_stress": 420202,
                },
                "centered_lognormal": {
                    "fixed_conditional": 420301,
                    "random_superpopulation_stress": 420302,
                },
            }[generator][target],
        },
        "inferential_target": FIXED_SEED_INFERENTIAL_POPULATION,
        "bootstrap_scheme": FIXED_SEED_BOOTSTRAP_SCHEME,
        "factorial_data_generating_model": {
            "B3": "base",
            "B4": "base + adaptation",
            "B5": "base + conditioning",
            "P": "base + adaptation + conditioning + interaction",
            "global_null": "all component means equal zero",
        },
        "rates": {
            "raw_type_i": {name: rate(raw_events) for name in FAMILY},
            "holm_type_i": {name: rate(60) for name in FAMILY},
            "holm_fwer": rate(90),
            "marginal_ci_coverage": {name: rate(1930) for name in FAMILY},
            "compound_gate_false_pass": {name: rate(10) for name in FAMILY},
            "all_factorial_gates_false_pass": rate(5),
            "c0_boundary_ci_coverage": rate(1930),
            "c0_boundary_false_no_harm": rate(60),
        },
        "limitations": [
            "No rate in this diagnostic output constitutes a formal calibration pass.",
            "The fixed_conditional target centers seed offsets and does not support inference to a training-seed population.",
        ],
    }


def _expected_design() -> dict[str, object]:
    volumes = [f"volume-{index}" for index in range(4)]
    return {
        "schema_version": 3,
        "design_id": "calibration-fixture-design",
        "slice_role_manifest_sha256": "a" * 64,
        "volume_ids": volumes,
        "condition_ids": ["C0", "C1", "C2", "C3"],
        "mask_seeds": [0],
        "training_seeds": [11, 22, 33],
        "method_ids": ["B3", "B4", "B5", "P"],
        "cells": [
            {
                "volume_id": volume,
                "condition_id": "C0",
                "mask_seed": 0,
                "training_seed": 11,
                "method": "B3",
                "slice_role_sha256": "b" * 64,
            }
            for volume in volumes
        ],
    }


def _protocol() -> dict[str, object]:
    protocol = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "protocol.yaml").read_text(encoding="utf-8")
    )
    protocol["confirmatory_analysis"]["calibration"]["acceptance_artifact"] = (
        "evidence/inference-calibration.json"
    )
    protocol["seal_requirements"]["inference_calibration"] = "evidence/inference-calibration.json"
    protocol["randomness"]["training_seeds"] = [11, 22, 33]
    protocol["status"] = "sealed"
    protocol["sealed_test_locked"] = True
    return protocol


def _fixture_paths(
    tmp_path: Path,
    *,
    scenario_mutations: dict[tuple[str, str], dict[str, object]] | None = None,
) -> dict[str, object]:
    protocol_path = tmp_path / "configs" / "protocol.yaml"
    design_path = tmp_path / "evidence" / "expected-design.json"
    implementation_path = tmp_path / "evidence" / "implementation.json"
    _write_json(protocol_path, _protocol())
    _write_json(design_path, _expected_design())
    _write_json(implementation_path, {"implementation": "fixture"})
    scenarios: dict[tuple[str, str], Path] = {}
    for key in SCENARIO_KEYS:
        payload = _scenario(*key)
        if scenario_mutations and key in scenario_mutations:
            for path, replacement in scenario_mutations[key].items():
                current = payload
                parts = path.split(".")
                for part in parts[:-1]:
                    current = current[part]
                current[parts[-1]] = replacement
        path = tmp_path / "evidence" / f"scenario-{key[0]}-{key[1]}.json"
        _write_json(path, payload)
        scenarios[key] = path
    return {
        "protocol": protocol_path,
        "design": design_path,
        "implementation": implementation_path,
        "scenarios": scenarios,
        "output": tmp_path / "evidence" / "inference-calibration.json",
    }


def _reviewer(*, completed: bool = True) -> dict[str, object]:
    return {
        "reviewer_id": "fixture-statistician",
        "reviewer_role": "accountable_statistician",
        "reviewed_at_utc": "2026-08-18T03:00:00Z",
        "human_statistical_review_completed": completed,
    }


def _build(tmp_path: Path, **kwargs: object) -> tuple[dict[str, object], dict[str, object]]:
    paths = _fixture_paths(tmp_path, **kwargs)
    manifest = build_inference_calibration_manifest(
        protocol_config_path=paths["protocol"],
        expected_design_path=paths["design"],
        implementation_manifest_path=paths["implementation"],
        scenario_paths=paths["scenarios"],
        accountable_statistician=_reviewer(),
        output_path=paths["output"],
        project_root=tmp_path,
    )
    return manifest, paths


def _validation_kwargs(paths: dict[str, object]) -> dict[str, object]:
    protocol = load_config_file(paths["protocol"])
    design = load_config_file(paths["design"])
    assert isinstance(protocol, dict) and isinstance(design, dict)
    return {
        "protocol_config": protocol,
        "protocol_config_sha256": canonical_config_hash(protocol),
        "expected_design": design,
        "expected_design_sha256": hash_artifact(paths["design"]),
        "implementation_manifest_sha256": hash_artifact(paths["implementation"]),
    }


def _rehash(manifest: dict[str, object]) -> None:
    payload = dict(manifest)
    payload.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = canonical_config_hash(payload)


def test_builder_derives_accepted_decision_and_binds_six_exact_scenarios(tmp_path: Path) -> None:
    manifest, paths = _build(tmp_path)
    assert manifest["decision"] == "accepted"
    assert manifest["rejection_reasons"] == []
    assert manifest["all_fixed_generators_pass"] is True
    assert manifest["seed_superpopulation_claim"] == "forbidden"
    assert len(manifest["scenarios"]) == 6
    for entry in manifest["scenarios"]:
        key = (entry["generator"], entry["seed_target"])
        assert entry["artifact_sha256"] == hash_artifact(paths["scenarios"][key])
        if entry["seed_target"] == "random_superpopulation_stress":
            assert entry["fixed_conditional_pass"] is None
            assert "no_seed_population_claim" in entry["random_superpopulation_role"]
    assert (
        validate_inference_calibration_manifest(manifest, **_validation_kwargs(paths))["decision"]
        == "accepted"
    )


def test_tampered_wilson_record_and_posthoc_threshold_are_rejected(tmp_path: Path) -> None:
    manifest, paths = _build(tmp_path)
    tampered = deepcopy(manifest)
    tampered["scenarios"][0]["artifact_payload"]["rates"]["holm_fwer"]["events"] += 1
    _rehash(tampered)
    with pytest.raises(ValueError, match="Wilson recomputation"):
        validate_inference_calibration_manifest(tampered, **_validation_kwargs(paths))

    posthoc = deepcopy(manifest)
    posthoc["acceptance_thresholds"]["raw_type_i_wilson_upper_maximum"] = 0.5
    _rehash(posthoc)
    with pytest.raises(ValueError, match="thresholds drifted post hoc"):
        validate_inference_calibration_manifest(posthoc, **_validation_kwargs(paths))


def test_missing_scenario_and_scenario_identity_drift_fail_closed(tmp_path: Path) -> None:
    paths = _fixture_paths(tmp_path)
    scenario_paths = dict(paths["scenarios"])
    scenario_paths.pop(("student_t3", "fixed_conditional"))
    with pytest.raises(ValueError, match="exactly cover six"):
        build_inference_calibration_manifest(
            protocol_config_path=paths["protocol"],
            expected_design_path=paths["design"],
            implementation_manifest_path=paths["implementation"],
            scenario_paths=scenario_paths,
            accountable_statistician=_reviewer(),
        )

    drift_root = tmp_path / "drift"
    drift = _fixture_paths(
        drift_root,
        scenario_mutations={
            ("gaussian", "fixed_conditional"): {"config.distribution": "student_t3"}
        },
    )
    with pytest.raises(ValueError, match="identity drifted"):
        build_inference_calibration_manifest(
            protocol_config_path=drift["protocol"],
            expected_design_path=drift["design"],
            implementation_manifest_path=drift["implementation"],
            scenario_paths=drift["scenarios"],
            accountable_statistician=_reviewer(),
        )


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ({"config.simulations": 1999}, "simulations must equal the prespecified count"),
        ({"config.simulations": 2001}, "simulations must equal the prespecified count"),
        (
            {"config.bootstrap_replicates": 1999},
            "bootstrap_replicates must equal the prespecified count",
        ),
        (
            {"config.bootstrap_replicates": 2001},
            "bootstrap_replicates must equal the prespecified count",
        ),
        ({"config.permutations": 4999}, "permutations must equal the prespecified count"),
        ({"config.permutations": 5001}, "permutations must equal the prespecified count"),
        ({"config.volumes": 5}, "volume count differs"),
        ({"config.training_seeds": 2}, "training seed count must equal 3"),
        ({"config.pvalue_method": "raw_sign_flip_sensitivity"}, "pvalue_method drifted"),
        ({"config.rng_seed": 999999}, "rng_seed differs from the protocol"),
        ({"config.volume_effect_sd": 0.04}, "volume_effect_sd differs from the protocol"),
    ],
)
def test_low_replicates_wrong_volume_and_pvalue_drift_are_rejected(
    tmp_path: Path, mutation: dict[str, object], match: str
) -> None:
    paths = _fixture_paths(
        tmp_path,
        scenario_mutations={("gaussian", "fixed_conditional"): mutation},
    )
    with pytest.raises(ValueError, match=match):
        build_inference_calibration_manifest(
            protocol_config_path=paths["protocol"],
            expected_design_path=paths["design"],
            implementation_manifest_path=paths["implementation"],
            scenario_paths=paths["scenarios"],
            accountable_statistician=_reviewer(),
        )


def test_expected_design_must_use_the_three_protocol_locked_training_seeds(
    tmp_path: Path,
) -> None:
    paths = _fixture_paths(tmp_path)
    design = load_config_file(paths["design"])
    assert isinstance(design, dict)
    design["training_seeds"] = [11, 22, 44]
    _write_json(paths["design"], design)
    with pytest.raises(ValueError, match="training_seeds differ from the protocol"):
        build_inference_calibration_manifest(
            protocol_config_path=paths["protocol"],
            expected_design_path=paths["design"],
            implementation_manifest_path=paths["implementation"],
            scenario_paths=paths["scenarios"],
            accountable_statistician=_reviewer(),
        )


def test_random_superpopulation_stress_never_authorizes_seed_population_claim(
    tmp_path: Path,
) -> None:
    paths = _fixture_paths(tmp_path)
    random_path = paths["scenarios"][("gaussian", "random_superpopulation_stress")]
    random_payload = load_config_file(random_path)
    assert isinstance(random_payload, dict)
    random_payload["limitations"] = ["stress scenario"]
    _write_json(random_path, random_payload)
    with pytest.raises(ValueError, match="mandatory no-seed-population-claim limitation"):
        build_inference_calibration_manifest(
            protocol_config_path=paths["protocol"],
            expected_design_path=paths["design"],
            implementation_manifest_path=paths["implementation"],
            scenario_paths=paths["scenarios"],
            accountable_statistician=_reviewer(),
        )

    manifest, clean_paths = _build(tmp_path / "clean")
    misuse = deepcopy(manifest)
    misuse["seed_superpopulation_claim"] = "permitted"
    _rehash(misuse)
    with pytest.raises(ValueError, match="must remain forbidden"):
        validate_inference_calibration_manifest(misuse, **_validation_kwargs(clean_paths))


def test_decision_is_recomputed_and_cannot_be_handwritten_accepted(tmp_path: Path) -> None:
    paths = _fixture_paths(
        tmp_path,
        scenario_mutations={
            ("student_t3", "fixed_conditional"): {"rates.raw_type_i.P_vs_B5": _rate(150)}
        },
    )
    manifest = build_inference_calibration_manifest(
        protocol_config_path=paths["protocol"],
        expected_design_path=paths["design"],
        implementation_manifest_path=paths["implementation"],
        scenario_paths=paths["scenarios"],
        accountable_statistician=_reviewer(),
    )
    assert manifest["decision"] == "rejected"
    assert "fixed_conditional_threshold_failure:student_t3" in manifest["rejection_reasons"]
    forged = deepcopy(manifest)
    forged["decision"] = "accepted"
    forged["rejection_reasons"] = []
    _rehash(forged)
    with pytest.raises(ValueError, match=r"rejection_reasons|decision differs"):
        validate_inference_calibration_manifest(
            forged, require_accepted=False, **_validation_kwargs(paths)
        )


def test_builder_cli_exclusively_publishes_and_refuses_current_unresolved_config(
    tmp_path: Path,
) -> None:
    paths = _fixture_paths(tmp_path)
    reviewer_path = tmp_path / "evidence" / "reviewer.json"
    _write_json(reviewer_path, _reviewer())
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "build_inference_calibration_evidence.py"),
        "--project-root",
        str(tmp_path),
        "--protocol-config",
        str(paths["protocol"]),
        "--expected-design",
        str(paths["design"]),
        "--implementation-manifest",
        str(paths["implementation"]),
        "--reviewer-metadata",
        str(reviewer_path),
    ]
    for key in SCENARIO_KEYS:
        command.extend(["--scenario", key[0], key[1], str(paths["scenarios"][key])])
    command.extend(["--output", str(paths["output"])])
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(first.stdout)["decision_recomputed"] is True
    assert json.loads(Path(paths["output"]).read_text(encoding="utf-8"))["decision"] == ("accepted")
    second = subprocess.run(command, check=False, capture_output=True, text=True)
    assert second.returncode != 0
    assert "exists" in second.stderr

    unresolved = load_config_file(PROJECT_ROOT / "configs" / "protocol.yaml")
    assert isinstance(unresolved, dict)
    unresolved_path = tmp_path / "configs" / "unresolved.yaml"
    _write_json(unresolved_path, unresolved)
    unresolved_command = list(command)
    unresolved_command[unresolved_command.index(str(paths["protocol"]))] = str(unresolved_path)
    unresolved_command[-1] = str(tmp_path / "evidence" / "unresolved-output.json")
    rejected = subprocess.run(unresolved_command, check=False, capture_output=True, text=True)
    assert rejected.returncode != 0
    assert "unresolved" in rejected.stderr


def test_builder_rejects_draft_protocol_even_when_artifact_paths_are_resolved(
    tmp_path: Path,
) -> None:
    paths = _fixture_paths(tmp_path)
    protocol = load_config_file(paths["protocol"])
    assert isinstance(protocol, dict)
    protocol["status"] = "preregistration_draft"
    protocol["sealed_test_locked"] = False
    _write_json(paths["protocol"], protocol)
    with pytest.raises(ValueError, match=r"requires status='sealed'.*sealed_test_locked=true"):
        build_inference_calibration_manifest(
            protocol_config_path=paths["protocol"],
            expected_design_path=paths["design"],
            implementation_manifest_path=paths["implementation"],
            scenario_paths=paths["scenarios"],
            accountable_statistician=_reviewer(),
        )


def test_calibration_evidence_schemas_are_parseable() -> None:
    for name in (
        "inference_calibration.schema.json",
        "inference_calibration_scenario.schema.json",
    ):
        schema = json.loads((PROJECT_ROOT / "schemas" / name).read_text(encoding="utf-8"))
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
