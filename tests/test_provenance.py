"""Tests for protocol sealing and append-only experiment provenance."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import pytest
from calibration_fixture import (
    inference_calibration_policy,
    write_inference_calibration_fixture,
)

from safetta_mri.environment import capture_environment_snapshot
from safetta_mri.evidence import (
    build_sensitivity_development_ledger,
    build_sensitivity_validation_manifest,
    render_json_artifact,
)
from safetta_mri.implementation import create_implementation_manifest
from safetta_mri.provenance import (
    append_run_record,
    canonical_config_bytes,
    canonical_config_hash,
    hash_artifact,
    hash_config_file,
    load_config_file,
    seal_protocol,
    validate_data_governance_attestation,
    validate_data_split_manifest,
    validate_run_record,
    validate_sensitivity_validation_manifest,
    validate_source_checkpoint_manifest,
)

HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64


def _write_minimal_implementation_scope(project_root: Path) -> None:
    """Create one regular fixture file in every strict manifest scope."""

    scoped_files = {
        "src/safetta_mri/fixture.py": b'"""Formal implementation fixture."""\n',
        "scripts/fixture.py": b'"""Formal script fixture."""\n',
        "schemas/fixture.json": b'{"type":"object"}\n',
        "configs/fixture.yaml": b"fixture: true\n",
        "pyproject.toml": b'[project]\nname = "safetta-fixture"\nversion = "0.0.0"\n',
        "uv.lock": b"version = 1\nrevision = 1\n",
    }
    for relative_path, payload in scoped_files.items():
        path = project_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


def _capture_strict_formal_environment(*, config: Path, evidence: Path) -> None:
    capture_environment_snapshot(
        uv_lock_path=evidence.parent / "uv.lock",
        implementation_manifest_path=evidence / "implementation_manifest.json",
        protocol_config_path=config,
        output=evidence / "environment_snapshot.json",
        captured_at=datetime(2026, 8, 18, 2, 30, tzinfo=UTC),
    )


def _replace_strict_formal_environment(*, config: Path, evidence: Path) -> None:
    (evidence / "environment_snapshot.json").unlink()
    _capture_strict_formal_environment(config=config, evidence=evidence)


def _governance_v2(
    *, dataset_id: str = "fixture-dataset", grouping_key_verified: bool = False
) -> dict[str, object]:
    manifest: dict[str, object] = {
        "schema_version": 2,
        "purpose": "data_governance_integrity_attestation_v2",
        "attestation_id": "fixture-attestation-v2",
        "dataset_id": dataset_id,
        "decision": "authorized",
        "software_validation_scope": "integrity_and_schema_only_not_legal_or_ethics_sufficiency",
        "accountable_reviewer": {
            "reviewer_id": "fixture-reviewer",
            "reviewer_role": "institutional_data_steward",
            "reviewed_at_utc": "2026-08-18T03:00:00+00:00",
            "legal_and_ethics_sufficiency_determined_by_human": True,
        },
        "dataset_release": {
            "release_id": "fixture-release-v1",
            "release_date": "2026-01-01",
            "evidence_sha256": HASH_A,
        },
        "terms_or_dua": {
            "document_id": "fixture-dua-v1",
            "document_version": "v1",
            "effective_date": "2026-01-01",
            "accepted_at_utc": "2026-08-01T00:00:00+00:00",
            "evidence_sha256": HASH_B,
        },
        "institutional_determination": {
            "determination_id": "fixture-determination-v1",
            "document_version": "v1",
            "determination_type": "institutional_not_human_subjects_research",
            "decision_date": "2026-07-01",
            "expires_at_utc": None,
            "evidence_sha256": HASH_C,
        },
        "access_authorization": {
            "authorization_id": "fixture-access-v1",
            "document_version": "v1",
            "granted_at_utc": "2026-08-01T00:00:00+00:00",
            "expires_at_utc": "2027-08-01T00:00:00+00:00",
            "evidence_sha256": "d" * 64,
        },
        "retention_and_disclosure": {
            "policy_id": "fixture-retention-v1",
            "document_version": "v1",
            "effective_date": "2026-01-01",
            "retention_condition_code": "delete_after_access_termination",
            "redistribution_permitted": False,
            "aggregate_results_publication_permitted": True,
            "evidence_sha256": "e" * 64,
        },
        "access_authorized": True,
        "terms_accepted": True,
        "institutional_use_authorized": True,
        "sealed_test_use_authorized": True,
        "grouping_key_verified": grouping_key_verified,
    }
    manifest["manifest_sha256"] = canonical_config_hash(manifest)
    return manifest


def _write_sensitivity_v2(
    *,
    config: Path,
    evidence: Path,
    split_path: Path,
    implementation_path: Path,
    estimator_id: str,
) -> None:
    split = load_config_file(split_path)
    assert isinstance(split, dict)
    config_hash = canonical_config_hash(load_config_file(config))
    implementation_hash = hash_artifact(implementation_path)
    split_hash = hash_artifact(split_path)
    tta_ids = list(split["tta_development_volume_ids"])
    raw_ledger = {
        "schema_version": 1,
        "purpose": "sensitivity_development_observations_v1",
        "run_id": "fixture-sensitivity-dev-v1",
        "instrumentation_id": "fixture-complete-access-audit-v1",
        "evaluator_id": "fixture-evaluator",
        "recorded_at_utc": "2026-08-18T02:00:00+00:00",
        "estimator_id": estimator_id,
        "access_audit_scope": "complete_instrumented_sensitivity_validation_run_v1",
        "access_log_complete": True,
        "accessed_volume_ids": tta_ids,
        "observations": [
            {"volume_id": volume, "endpoint_id": "map_nmse", "observed_value": 0.01}
            for volume in tta_ids
        ],
    }
    ledger = build_sensitivity_development_ledger(
        raw_ledger,
        protocol_config_sha256=config_hash,
        implementation_manifest_sha256=implementation_hash,
        data_split_manifest_sha256=split_hash,
        data_split_manifest=split,
    )
    ledger_path = evidence / "sensitivity_development_ledger.json"
    ledger_path.write_bytes(render_json_artifact(ledger))
    manifest = build_sensitivity_validation_manifest(
        protocol_config_sha256=config_hash,
        implementation_manifest_sha256=implementation_hash,
        data_split_manifest_sha256=split_hash,
        data_split_manifest=split,
        development_ledger_sha256=hash_artifact(ledger_path),
        development_ledger=ledger,
        acceptance_plan={
            "plan_id": "fixture-sensitivity-plan-v1",
            "declared_at_utc": "2026-08-18T01:00:00+00:00",
            "criteria": [
                {
                    "endpoint_id": "map_nmse",
                    "aggregation": "mean_over_tta_development_volumes",
                    "direction": "at_most",
                    "threshold": 0.02,
                }
            ],
        },
        expected_estimator_id=estimator_id,
    )
    (evidence / "sensitivity_validation.json").write_bytes(render_json_artifact(manifest))


def _write_structured_formal_manifests(
    *,
    config: Path,
    evidence: Path,
    source_training_hash: str = HASH_A,
    training_seeds: tuple[int, ...] = (17, 18, 19),
) -> None:
    project_root = evidence.parent
    _write_minimal_implementation_scope(project_root)
    (evidence / "data_governance_attestation.json").write_text(
        json.dumps(_governance_v2()),
        encoding="utf-8",
    )
    split_payload = {
        "schema_version": 1,
        "purpose": "formal_volume_roles_v1",
        "dataset_id": "fixture-dataset",
        "grouping_unit": "acquisition_volume",
        "volume_id_derivation": "hmac_sha256_v1",
        "patient_disjoint_verified": False,
        "source_split": {
            "schema_version": 1,
            "purpose": "source_train_dev_only",
            "grouping_unit": "acquisition_volume",
            "seed": "fixture-source-split-v1",
            "assignments": [
                {"volume_id": "source-dev-1", "role": "dev"},
                {"volume_id": "source-train-1", "role": "train"},
            ],
        },
        "tta_development_volume_ids": ["tta-dev-1"],
        "sealed_test_volume_ids": ["sealed-test-1"],
    }
    split_path = evidence / "data_split_manifest.json"
    split_path.write_text(
        json.dumps(
            {
                **split_payload,
                "manifest_sha256": canonical_config_hash(split_payload),
            }
        ),
        encoding="utf-8",
    )
    expected_design_path = evidence / "expected_design_manifest.json"
    expected_design_path.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "design_id": "fixture-design-v3",
                "slice_role_manifest_sha256": HASH_A,
                "volume_ids": ["sealed-test-1"],
                "condition_ids": ["C0"],
                "mask_seeds": [29],
                "training_seeds": list(training_seeds),
                "method_ids": ["B3", "B4", "B5", "P"],
                "cells": [
                    {
                        "volume_id": "sealed-test-1",
                        "condition_id": "C0",
                        "mask_seed": 29,
                        "training_seed": training_seeds[0],
                        "method": "B3",
                        "slice_role_sha256": HASH_B,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    implementation = evidence / "implementation_manifest.json"
    create_implementation_manifest(
        project_root=project_root,
        output_path=implementation,
    )
    _capture_strict_formal_environment(config=config, evidence=evidence)
    _write_sensitivity_v2(
        config=config,
        evidence=evidence,
        split_path=split_path,
        implementation_path=implementation,
        estimator_id="validated-estimator-v1",
    )
    split_hash = canonical_config_hash(split_payload["source_split"])
    common = {
        "config_hash": source_training_hash,
        "split_manifest_hash": split_hash,
        "model_architecture_id": "compact_conditioned_unrolled_sense_v1",
        "backbone_architecture_signature": HASH_A,
        "training_objective_version": "reconstruction_rss_magnitude_l1_v1",
        "mask_generator_version": "retrospective-cartesian-v1",
        "sensitivity_estimator_id": "validated-estimator-v1",
        "epoch": 2,
        "step": 10,
        "selection_metric": "development_magnitude_l1",
        "selection_direction": "minimize",
        "selection_value": 0.1,
    }

    def checkpoint(
        seed: int,
        kind: str,
        methods: list[str],
        signature: str,
        artifact: str,
        state: str,
    ):
        identity = {
            "schema": "source-checkpoint-group-v1",
            "config_hash": source_training_hash,
            "split_manifest_hash": split_hash,
            "seed": seed,
            "initializer_kind": kind,
            "model_architecture_id": common["model_architecture_id"],
            "model_architecture_signature": signature,
            "training_objective_version": common["training_objective_version"],
            "mask_generator_version": common["mask_generator_version"],
            "sensitivity_estimator_id": common["sensitivity_estimator_id"],
        }
        return {
            **common,
            "seed": seed,
            "initializer_kind": kind,
            "methods": methods,
            "model_architecture_signature": signature,
            "checkpoint_group_id": f"srcgrp-{canonical_config_hash(identity)}",
            "checkpoint_artifact_sha256": artifact,
            "checkpoint_state_sha256": state,
        }

    (evidence / "source_checkpoint_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "source_training_config_semantic_sha256": source_training_hash,
                "checkpoints": [
                    checkpoint(
                        seed,
                        kind,
                        methods,
                        signature,
                        hashlib.sha256(f"artifact:{seed}:{kind}".encode()).hexdigest(),
                        hashlib.sha256(f"state:{seed}:{kind}".encode()).hexdigest(),
                    )
                    for seed in training_seeds
                    for kind, methods, signature in (
                        ("fixed_descriptor_encoder", ["B3", "B4"], HASH_B),
                        ("spatial_encoder", ["B5", "P"], HASH_C),
                    )
                ],
            }
        ),
        encoding="utf-8",
    )
    write_inference_calibration_fixture(
        project_root=project_root,
        protocol_config_path=config,
        expected_design_path=expected_design_path,
        implementation_manifest_path=implementation,
        relative_path="evidence/inference_calibration.json",
    )


def _completed_record(run_id: str = "run-001") -> dict[str, object]:
    return {
        "schema_version": 1,
        "run_id": run_id,
        "method": "P",
        "condition": "C2",
        "volume_pseudonym": "vol:76d5a9",
        "train_seed": 17,
        "mask_seed": 23,
        "split_seed": "protocol-v1",
        "status": "completed",
        "rollback": False,
        "fallback_used": False,
        "config_hash": HASH_A,
        "seal_hash": HASH_B,
        "started_at_utc": "2026-08-18T01:00:00+00:00",
        "ended_at_utc": "2026-08-18T01:01:00Z",
        "runtime_seconds": 4.2,
        "peak_memory_bytes": 123_456,
        "metrics": {"nmse": 0.021, "adaptation_seconds": 4.2},
        "artifact_hashes": {"checkpoint": HASH_C},
    }


def _failed_record(run_id: str = "run-failed") -> dict[str, object]:
    record = _completed_record(run_id)
    record["status"] = "failed"
    record["failure_reason"] = "CUDA allocation failed before evaluation"
    record.pop("metrics")
    return record


def _fallback_record(run_id: str = "run-fallback") -> dict[str, object]:
    record = _completed_record(run_id)
    record["status"] = "completed_with_fallback"
    record["fallback_used"] = True
    record["rollback"] = True
    record["failure_reason"] = "guard criterion selected the unadapted checkpoint"
    return record


def test_formal_sensitivity_and_checkpoint_manifests_fail_closed() -> None:
    split_payload = {
        "schema_version": 1,
        "purpose": "formal_volume_roles_v1",
        "dataset_id": "fixture-dataset",
        "grouping_unit": "acquisition_volume",
        "volume_id_derivation": "hmac_sha256_v1",
        "patient_disjoint_verified": False,
        "source_split": {
            "schema_version": 1,
            "purpose": "source_train_dev_only",
            "grouping_unit": "acquisition_volume",
            "seed": "source-split-v1",
            "assignments": [
                {"volume_id": "source-dev", "role": "dev"},
                {"volume_id": "source-train", "role": "train"},
            ],
        },
        "tta_development_volume_ids": ["tta-dev"],
        "sealed_test_volume_ids": ["sealed-test"],
    }
    split = {**split_payload, "manifest_sha256": canonical_config_hash(split_payload)}
    ledger = build_sensitivity_development_ledger(
        {
            "schema_version": 1,
            "purpose": "sensitivity_development_observations_v1",
            "run_id": "sensitivity-dev-v1",
            "instrumentation_id": "complete-audit-v1",
            "evaluator_id": "fixture-evaluator",
            "recorded_at_utc": "2026-08-18T02:00:00+00:00",
            "estimator_id": "validated-estimator-v1",
            "access_audit_scope": "complete_instrumented_sensitivity_validation_run_v1",
            "access_log_complete": True,
            "accessed_volume_ids": ["tta-dev"],
            "observations": [
                {
                    "volume_id": "tta-dev",
                    "endpoint_id": "map_nmse",
                    "observed_value": 0.01,
                }
            ],
        },
        protocol_config_sha256=HASH_A,
        implementation_manifest_sha256=HASH_B,
        data_split_manifest_sha256=HASH_C,
        data_split_manifest=split,
    )
    ledger_hash = hashlib.sha256(render_json_artifact(ledger)).hexdigest()
    sensitivity = build_sensitivity_validation_manifest(
        protocol_config_sha256=HASH_A,
        implementation_manifest_sha256=HASH_B,
        data_split_manifest_sha256=HASH_C,
        data_split_manifest=split,
        development_ledger_sha256=ledger_hash,
        development_ledger=ledger,
        acceptance_plan={
            "plan_id": "sensitivity-plan-v1",
            "declared_at_utc": "2026-08-18T01:00:00+00:00",
            "criteria": [
                {
                    "endpoint_id": "map_nmse",
                    "aggregation": "mean_over_tta_development_volumes",
                    "direction": "at_most",
                    "threshold": 0.02,
                }
            ],
        },
        expected_estimator_id="validated-estimator-v1",
    )
    assert (
        validate_sensitivity_validation_manifest(
            sensitivity,
            protocol_config_sha256=HASH_A,
            implementation_manifest_sha256=HASH_B,
            data_split_manifest_sha256=HASH_C,
            data_split_manifest=split,
            development_ledger_sha256=ledger_hash,
            development_ledger=ledger,
        )["decision"]
        == "accepted"
    )
    unsafe = deepcopy(sensitivity)
    unsafe["engineering_default_only"] = True
    payload = dict(unsafe)
    payload.pop("manifest_sha256")
    unsafe["manifest_sha256"] = canonical_config_hash(payload)
    with pytest.raises(ValueError, match="engineering_default_only"):
        validate_sensitivity_validation_manifest(
            unsafe,
            protocol_config_sha256=HASH_A,
            implementation_manifest_sha256=HASH_B,
            data_split_manifest_sha256=HASH_C,
            data_split_manifest=split,
            development_ledger_sha256=ledger_hash,
            development_ledger=ledger,
        )

    common = {
        "config_hash": HASH_A,
        "split_manifest_hash": HASH_B,
        "seed": 17,
        "model_architecture_id": "compact_conditioned_unrolled_sense_v1",
        "backbone_architecture_signature": HASH_C,
        "training_objective_version": "reconstruction_rss_magnitude_l1_v1",
        "mask_generator_version": "retrospective-cartesian-v1",
        "sensitivity_estimator_id": "validated-estimator-v1",
        "epoch": 1,
        "step": 10,
        "selection_metric": "development_magnitude_l1",
        "selection_direction": "minimize",
        "selection_value": 0.2,
    }

    def entry(kind: str, methods: list[str], signature: str, artifact: str, state: str):
        identity = {
            "schema": "source-checkpoint-group-v1",
            "config_hash": HASH_A,
            "split_manifest_hash": HASH_B,
            "seed": 17,
            "initializer_kind": kind,
            "model_architecture_id": common["model_architecture_id"],
            "model_architecture_signature": signature,
            "training_objective_version": common["training_objective_version"],
            "mask_generator_version": common["mask_generator_version"],
            "sensitivity_estimator_id": common["sensitivity_estimator_id"],
        }
        return {
            **common,
            "initializer_kind": kind,
            "methods": methods,
            "model_architecture_signature": signature,
            "checkpoint_group_id": f"srcgrp-{canonical_config_hash(identity)}",
            "checkpoint_artifact_sha256": artifact,
            "checkpoint_state_sha256": state,
        }

    checkpoints = {
        "schema_version": 2,
        "source_training_config_semantic_sha256": HASH_A,
        "checkpoints": [
            entry("fixed_descriptor_encoder", ["B3", "B4"], HASH_A, HASH_B, HASH_C),
            entry("spatial_encoder", ["B5", "P"], HASH_B, HASH_C, HASH_B),
        ],
    }
    normalized = validate_source_checkpoint_manifest(
        checkpoints,
        expected_training_seeds=[17],
        source_training_config_semantic_sha256=HASH_A,
    )
    assert len(normalized["checkpoints"]) == 2
    missing_pair = deepcopy(checkpoints)
    missing_pair["checkpoints"] = missing_pair["checkpoints"][:1]
    with pytest.raises(ValueError, match="exactly cover"):
        validate_source_checkpoint_manifest(
            missing_pair,
            expected_training_seeds=[17],
            source_training_config_semantic_sha256=HASH_A,
        )
    bad_backbone = deepcopy(checkpoints)
    bad_backbone["checkpoints"][1]["backbone_architecture_signature"] = "d" * 64
    with pytest.raises(ValueError, match="backbone-equivalent"):
        validate_source_checkpoint_manifest(bad_backbone, expected_training_seeds=[17])
    bad_group = deepcopy(checkpoints)
    bad_group["checkpoints"][0]["checkpoint_group_id"] = "srcgrp-" + "d" * 64
    with pytest.raises(ValueError, match="deterministic source identity"):
        validate_source_checkpoint_manifest(bad_group, expected_training_seeds=[17])
    bad_split = deepcopy(checkpoints)
    bad_split["checkpoints"][1]["split_manifest_hash"] = HASH_C
    identity = {
        "schema": "source-checkpoint-group-v1",
        **{
            field: bad_split["checkpoints"][1][field]
            for field in (
                "config_hash",
                "split_manifest_hash",
                "seed",
                "initializer_kind",
                "model_architecture_id",
                "model_architecture_signature",
                "training_objective_version",
                "mask_generator_version",
                "sensitivity_estimator_id",
            )
        },
    }
    bad_split["checkpoints"][1]["checkpoint_group_id"] = f"srcgrp-{canonical_config_hash(identity)}"
    with pytest.raises(ValueError, match="share one split_manifest_hash"):
        validate_source_checkpoint_manifest(bad_split, expected_training_seeds=[17])
    legacy = {
        "schema_version": 1,
        "source_training_config_semantic_sha256": HASH_A,
        "checkpoints": [],
    }
    with pytest.raises(ValueError, match="schema_version must equal 2"):
        validate_source_checkpoint_manifest(legacy)


def test_data_governance_and_split_preserve_volume_level_limitation() -> None:
    governance = validate_data_governance_attestation(
        _governance_v2(),
        expected_dataset_id="fixture-dataset",
    )
    assert governance["analysis_unit"] == "acquisition_volume"
    assert governance["patient_disjoint_limitation"] is True
    source_split = {
        "schema_version": 1,
        "purpose": "source_train_dev_only",
        "grouping_unit": "acquisition_volume",
        "seed": "source-split-v1",
        # Intentionally unsorted: the normalized hash must use SourceSplitManifest ordering.
        "assignments": [
            {"volume_id": "z-train", "role": "train"},
            {"volume_id": "a-dev", "role": "dev"},
        ],
    }
    payload = {
        "schema_version": 1,
        "purpose": "formal_volume_roles_v1",
        "dataset_id": "fixture-dataset",
        "grouping_unit": "acquisition_volume",
        "volume_id_derivation": "hmac-sha256-v1",
        "patient_disjoint_verified": False,
        "source_split": source_split,
        "tta_development_volume_ids": ["tta-dev"],
        "sealed_test_volume_ids": ["sealed-test"],
    }
    normalized = validate_data_split_manifest(
        {**payload, "manifest_sha256": canonical_config_hash(payload)},
        expected_dataset_id="fixture-dataset",
        expected_volume_id_derivation="hmac-sha256-v1",
    )
    canonical_source = {
        **source_split,
        "assignments": sorted(source_split["assignments"], key=lambda item: item["volume_id"]),
    }
    assert normalized["source_split_semantic_sha256"] == canonical_config_hash(canonical_source)
    assert normalized["patient_disjoint_limitation"] is True

    patient_claim = dict(payload, patient_disjoint_verified=True)
    patient_claim["manifest_sha256"] = canonical_config_hash(patient_claim)
    with pytest.raises(ValueError, match="volume-to-patient-cluster mapping"):
        validate_data_split_manifest(patient_claim)


def test_canonical_hash_is_order_independent_and_utf8_stable() -> None:
    first = {"z": [3, {"β": True}], "a": 1.25}
    second = {"a": 1.25, "z": [3, {"β": True}]}

    assert canonical_config_bytes(first) == canonical_config_bytes(second)
    assert canonical_config_hash(first) == canonical_config_hash(second)
    assert canonical_config_bytes(first).decode("utf-8") == '{"a":1.25,"z":[3,{"β":true}]}'


def test_equivalent_json_and_yaml_have_same_semantic_hash(tmp_path: Path) -> None:
    json_path = tmp_path / "config.json"
    yaml_path = tmp_path / "config.yaml"
    json_path.write_text('{"nested":{"b":2,"a":1},"enabled":true}\n', encoding="utf-8")
    yaml_path.write_text("enabled: true\nnested:\n  a: 1\n  b: 2\n", encoding="utf-8")

    assert hash_config_file(json_path) == hash_config_file(yaml_path)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_canonical_hash_rejects_nonfinite_numbers(bad_value: float) -> None:
    with pytest.raises(ValueError, match="NaN or Infinity"):
        canonical_config_hash({"bad": bad_value})


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("bad.json", '{"value": NaN}'),
        ("bad.yaml", "value: .inf\n"),
    ],
)
def test_config_loader_rejects_nonfinite_source(tmp_path: Path, name: str, source: str) -> None:
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match=r"non-finite|NaN or Infinity"):
        hash_config_file(path)


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("duplicate.json", '{"same": 1, "same": 2}'),
        ("duplicate.yaml", "same: 1\nsame: 2\n"),
    ],
)
def test_config_loader_rejects_duplicate_keys(tmp_path: Path, name: str, source: str) -> None:
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate configuration key"):
        load_config_file(path)


def test_config_loader_rejects_nonstring_keys_and_implicit_dates(tmp_path: Path) -> None:
    numeric_key = tmp_path / "numeric.yaml"
    numeric_key.write_text("1: value\n", encoding="utf-8")
    with pytest.raises(TypeError, match="mapping key"):
        hash_config_file(numeric_key)

    date_value = tmp_path / "date.yaml"
    date_value.write_text("date: 2026-08-18\n", encoding="utf-8")
    with pytest.raises(TypeError, match="quote YAML dates"):
        hash_config_file(date_value)


def test_artifact_hash_covers_exact_bytes_not_path(tmp_path: Path) -> None:
    first = tmp_path / "first.bin"
    second = tmp_path / "second.bin"
    first.write_bytes(b"artifact\x00bytes")
    second.write_bytes(b"artifact\x00bytes")
    expected = hashlib.sha256(b"artifact\x00bytes").hexdigest()

    assert hash_artifact(first, chunk_size=3) == expected
    assert hash_artifact(second) == expected
    with pytest.raises(ValueError, match="positive integer"):
        hash_artifact(first, chunk_size=0)
    with pytest.raises(FileNotFoundError):
        hash_artifact(tmp_path / "missing.bin")


def test_protocol_seal_records_hashes_paths_and_preserves_sources(tmp_path: Path) -> None:
    protocol = tmp_path / "protocol" / "experiment.md"
    config = tmp_path / "configs" / "protocol.yaml"
    output = tmp_path / "evidence" / "protocol-seal.json"
    protocol.parent.mkdir()
    config.parent.mkdir()
    protocol.write_bytes(b"# Frozen protocol\r\n")
    config.write_text("study: safetta\nstatus: sealed\nsealed_test_locked: true\n", encoding="utf-8")
    protocol_before = protocol.read_bytes()
    config_before = config.read_bytes()
    created_at = datetime(2026, 8, 18, 2, 3, 4, 5000, tzinfo=UTC)

    manifest = seal_protocol(
        protocol_path=protocol,
        config_path=config,
        output_path=output,
        project_root=tmp_path,
        created_at=created_at,
    )

    assert manifest == json.loads(output.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["created_at_utc"] == "2026-08-18T02:03:04.005000+00:00"
    assert manifest["sealed_test_locked"] is True
    assert manifest["protocol"] == {
        "relative_path": "protocol/experiment.md",
        "artifact_sha256": hashlib.sha256(protocol_before).hexdigest(),
    }
    assert manifest["config"]["relative_path"] == "configs/protocol.yaml"
    assert manifest["config"]["canonical_sha256"] == hash_config_file(config)
    assert manifest["config"]["artifact_sha256"] == hashlib.sha256(config_before).hexdigest()
    assert protocol.read_bytes() == protocol_before
    assert config.read_bytes() == config_before

    with pytest.raises(FileExistsError):
        seal_protocol(
            protocol_path=protocol,
            config_path=config,
            output_path=output,
            project_root=tmp_path,
            created_at=created_at,
        )
    assert json.loads(output.read_text(encoding="utf-8")) == manifest


def test_protocol_seal_rejects_sources_outside_root_and_naive_time(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    protocol = root / "protocol.md"
    protocol.write_text("protocol", encoding="utf-8")
    external_config = tmp_path / "config.yaml"
    external_config.write_text("x: 1\nstatus: sealed\nsealed_test_locked: true\n", encoding="utf-8")

    with pytest.raises(ValueError, match="under project_root"):
        seal_protocol(
            protocol_path=protocol,
            config_path=external_config,
            output_path=root / "seal.json",
            project_root=root,
        )

    internal_config = root / "config.yaml"
    internal_config.write_text("x: 1\nstatus: sealed\nsealed_test_locked: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="timezone-aware"):
        seal_protocol(
            protocol_path=protocol,
            config_path=internal_config,
            output_path=root / "seal.json",
            project_root=root,
            created_at=datetime(2026, 8, 18),
        )

    with pytest.raises(ValueError, match="output_path must be located under project_root"):
        seal_protocol(
            protocol_path=protocol,
            config_path=internal_config,
            output_path=tmp_path / "external-seal.json",
            project_root=root,
        )


@pytest.mark.parametrize(
    "config_source",
    [
        "status: preregistration_draft\nsealed_test_locked: false\n",
        "status: sealed\nsealed_test_locked: false\n",
        "status: preregistration_draft\nsealed_test_locked: true\n",
        "sealed_test_locked: true\n",
        "status: sealed\n",
    ],
)
def test_protocol_seal_rejects_unsealed_configuration(tmp_path: Path, config_source: str) -> None:
    protocol = tmp_path / "protocol.md"
    config = tmp_path / "config.yaml"
    output = tmp_path / "seal.json"
    protocol.write_text("protocol", encoding="utf-8")
    config.write_text(config_source, encoding="utf-8")

    with pytest.raises(ValueError, match=r"status must equal 'sealed'|sealed_test_locked"):
        seal_protocol(
            protocol_path=protocol,
            config_path=config,
            output_path=output,
            project_root=tmp_path,
        )
    assert not output.exists()


def test_protocol_seal_binds_required_readiness_artifacts_and_rejects_placeholders(
    tmp_path: Path,
) -> None:
    protocol = tmp_path / "protocol.md"
    config = tmp_path / "config.yaml"
    output = tmp_path / "seal.json"
    protocol.write_text("protocol", encoding="utf-8")
    roles = (
        "data_governance_attestation",
        "data_split_manifest",
        "environment_snapshot",
        "expected_design_manifest",
        "inference_calibration",
        "implementation_manifest",
        "sensitivity_validation",
        "sensitivity_development_ledger",
        "slice_role_manifest",
        "source_checkpoint_manifest",
    )
    artifact_dir = tmp_path / "evidence"
    artifact_dir.mkdir()
    for role in roles:
        if role in {"implementation_manifest", "environment_snapshot"}:
            continue
        (artifact_dir / f"{role}.json").write_text(
            json.dumps({"role": role}, sort_keys=True), encoding="utf-8"
        )
    requirements = "\n".join(f"  {role}: evidence/{role}.json" for role in roles)
    config.write_text(
        f"status: sealed\nsealed_test_locked: true\nseal_requirements:\n{requirements}\n"
        "data:\n"
        "  primary_candidate: fixture-dataset\n"
        "  minimum_disjoint_unit: acquisition_volume\n"
        "  patient_disjointness: unverified_without_authorized_grouping_key\n"
        "identifiers:\n"
        "  volume_id_derivation: hmac_sha256_v1\n"
        "confirmatory_analysis:\n"
        "  analysis_unit: acquisition_volume\n"
        "  patient_disjointness: unverified_without_authorized_grouping_key\n"
        "  pvalue_method: studentized_wild_bootstrap\n"
        "  confidence_level: 0.95\n"
        "  family_wise_alpha: 0.05\n"
        "  calibration: "
        + json.dumps(
            inference_calibration_policy(relative_path="evidence/inference_calibration.json")
        )
        + "\n"
        "randomness:\n"
        "  training_seeds: [17, 18, 19]\n",
        encoding="utf-8",
    )
    _write_structured_formal_manifests(config=config, evidence=artifact_dir)

    manifest = seal_protocol(
        protocol_path=protocol,
        config_path=config,
        output_path=output,
        project_root=tmp_path,
    )
    bound = manifest["bound_artifacts"]
    assert isinstance(bound, list)
    assert [record["role"] for record in bound] == sorted(roles)
    for record in bound:
        artifact = tmp_path / record["relative_path"]
        assert record["artifact_sha256"] == hash_artifact(artifact)

    calibration_path = artifact_dir / "inference_calibration.json"
    calibration = load_config_file(calibration_path)
    assert isinstance(calibration, dict)
    calibration["seed_superpopulation_claim"] = "permitted"
    calibration_payload = dict(calibration)
    calibration_payload.pop("manifest_sha256")
    calibration["manifest_sha256"] = canonical_config_hash(calibration_payload)
    calibration_path.write_text(json.dumps(calibration), encoding="utf-8")
    with pytest.raises(ValueError, match="superpopulation claim must remain forbidden"):
        seal_protocol(
            protocol_path=protocol,
            config_path=config,
            output_path=tmp_path / "tampered-calibration-seal.json",
            project_root=tmp_path,
        )

    unresolved = tmp_path / "unresolved.yaml"
    unresolved.write_text(
        "status: sealed\nsealed_test_locked: true\nseal_requirements:\n"
        + "\n".join(f"  {role}: unresolved_before_seal" for role in roles)
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="still unresolved"):
        seal_protocol(
            protocol_path=protocol,
            config_path=unresolved,
            output_path=tmp_path / "unresolved-seal.json",
            project_root=tmp_path,
        )


def test_protocol_seal_cross_checks_bound_source_training_configuration(
    tmp_path: Path,
) -> None:
    protocol = tmp_path / "protocol.md"
    config = tmp_path / "config.yaml"
    source_config = tmp_path / "source.yaml"
    output = tmp_path / "seal.json"
    protocol.write_text("protocol", encoding="utf-8")
    source_config.write_text(
        "schema_version: 1\n"
        "model:\n"
        "  architecture_id: compact_conditioned_unrolled_sense_v1\n"
        "  cascades: 6\n"
        "  latent_dim: 32\n"
        "  hidden_channels: 24\n"
        "  bottleneck_channels: 32\n"
        "  operator_encoder_hidden_channels: 24\n"
        "  operator_encoder_kernel_size: 5\n"
        "  film_strength: 0.1\n"
        "  base_dc_step: 0.1\n"
        "  minimum_dc_step: 0.0001\n"
        "  maximum_dc_step: 1.0\n"
        "  dc_modulation_bound: 0.5\n"
        "source_operators:\n"
        "  family: variable_density_random\n"
        "  conditions:\n"
        "    - {id: S0, effective_acceleration: 4, acs_fraction: 0.08}\n"
        "training:\n"
        "  augmentation_probability: 0.5\n"
        "  augmentation_removal_fraction: 0.2\n",
        encoding="utf-8",
    )
    source_hash = canonical_config_hash(load_config_file(source_config))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    roles = (
        "data_governance_attestation",
        "data_split_manifest",
        "environment_snapshot",
        "expected_design_manifest",
        "inference_calibration",
        "implementation_manifest",
        "sensitivity_validation",
        "sensitivity_development_ledger",
        "slice_role_manifest",
        "source_checkpoint_manifest",
    )
    for role in roles:
        if role in {"implementation_manifest", "environment_snapshot"}:
            continue
        (evidence / f"{role}.json").write_text("{}", encoding="utf-8")
    requirements = "\n".join(f"  {role}: evidence/{role}.json" for role in roles)
    config.write_text(
        "status: sealed\n"
        "sealed_test_locked: true\n"
        "seal_requirements:\n"
        f"{requirements}\n"
        "  source_training_config: source.yaml\n"
        "data:\n"
        "  primary_candidate: fixture-dataset\n"
        "  minimum_disjoint_unit: acquisition_volume\n"
        "  patient_disjointness: unverified_without_authorized_grouping_key\n"
        "identifiers:\n"
        "  volume_id_derivation: hmac_sha256_v1\n"
        "confirmatory_analysis:\n"
        "  analysis_unit: acquisition_volume\n"
        "  patient_disjointness: unverified_without_authorized_grouping_key\n"
        "  pvalue_method: studentized_wild_bootstrap\n"
        "  confidence_level: 0.95\n"
        "  family_wise_alpha: 0.05\n"
        "  calibration: "
        + json.dumps(
            inference_calibration_policy(relative_path="evidence/inference_calibration.json")
        )
        + "\n"
        "randomness:\n"
        "  training_seeds: [17, 18, 19]\n"
        "retrospective_sampling:\n"
        "  generator_version: retrospective-cartesian-v1\n"
        "model:\n"
        "  backbone: compact_conditioned_unrolled_sense_v1\n"
        "  cascades: 6\n"
        "  latent_dim: 32\n"
        "  hidden_channels: 24\n"
        "  bottleneck_channels: 32\n"
        "  operator_encoder_hidden_channels: 24\n"
        "  operator_encoder_kernel_size: 5\n"
        "  film_strength: 0.1\n"
        "  base_dc_step: 0.1\n"
        "  minimum_dc_step: 0.0001\n"
        "  maximum_dc_step: 1.0\n"
        "  dc_modulation_bound: 0.5\n"
        "source_operators:\n"
        "  family: variable_density_random\n"
        "  conditions:\n"
        "    - {effective_acceleration: 4, acs_fraction: 0.08}\n"
        "source_training:\n"
        "  isolated_config: source.yaml\n"
        f"  isolated_config_semantic_sha256: {source_hash}\n"
        "  objective: reconstruction_rss_magnitude_l1_v1\n"
        "  split_robust_augmentation:\n"
        "    probability: 0.5\n"
        "    non_acs_removal_fraction: 0.2\n",
        encoding="utf-8",
    )
    _write_structured_formal_manifests(
        config=config,
        evidence=evidence,
        source_training_hash=source_hash,
    )

    manifest = seal_protocol(
        protocol_path=protocol,
        config_path=config,
        output_path=output,
        project_root=tmp_path,
    )
    assert any(record["role"] == "source_training_config" for record in manifest["bound_artifacts"])

    architecture_drift = tmp_path / "architecture-drift.yaml"
    architecture_drift.write_text(
        config.read_text(encoding="utf-8").replace(
            "  film_strength: 0.1\n", "  film_strength: 0.2\n"
        ),
        encoding="utf-8",
    )
    _replace_strict_formal_environment(config=architecture_drift, evidence=evidence)
    with pytest.raises(ValueError, match="source model 'film_strength'"):
        seal_protocol(
            protocol_path=protocol,
            config_path=architecture_drift,
            output_path=tmp_path / "architecture-drift-seal.json",
            project_root=tmp_path,
        )

    bad_config = tmp_path / "bad-config.yaml"
    bad_config.write_text(
        config.read_text(encoding="utf-8").replace(source_hash, "f" * 64),
        encoding="utf-8",
    )
    _replace_strict_formal_environment(config=bad_config, evidence=evidence)
    with pytest.raises(ValueError, match="semantic hash does not match"):
        seal_protocol(
            protocol_path=protocol,
            config_path=bad_config,
            output_path=tmp_path / "bad-seal.json",
            project_root=tmp_path,
        )


def test_completed_and_failed_run_records_validate() -> None:
    validate_run_record(_completed_record())
    validate_run_record(_fallback_record())
    validate_run_record(_failed_record())


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ({"status": "running"}, "status"),
        ({"config_hash": "A" * 64}, "lowercase SHA-256"),
        ({"ended_at_utc": "2026-08-17T01:00:00Z"}, "must not precede"),
        ({"started_at_utc": "2026-08-18T01:00:00"}, "UTC offset"),
        ({"train_seed": True}, "nonnegative integer"),
        ({"metrics": {"nmse": float("nan")}}, "finite"),
        ({"artifact_hashes": {}}, "non-empty"),
        ({"rollback": 0}, "rollback must be a boolean"),
        ({"fallback_used": True}, "fallback_used=false"),
        ({"runtime_seconds": float("inf")}, "finite nonnegative"),
        ({"runtime_seconds": -0.1}, "finite nonnegative"),
        ({"peak_memory_bytes": -1}, "finite nonnegative"),
    ],
)
def test_run_record_rejects_invalid_required_values(
    mutation: dict[str, object], match: str
) -> None:
    record = _completed_record()
    record.update(mutation)
    with pytest.raises((TypeError, ValueError), match=match):
        validate_run_record(record)


def test_run_record_requires_success_evidence_or_failure_reason() -> None:
    completed = _completed_record()
    completed.pop("metrics")
    with pytest.raises(ValueError, match="metrics"):
        validate_run_record(completed)

    failed = _failed_record()
    failed.pop("failure_reason")
    with pytest.raises(ValueError, match="failure_reason"):
        validate_run_record(failed)

    failed_with_metrics = _failed_record()
    failed_with_metrics["metrics"] = {"nmse": 1.0}
    with pytest.raises(ValueError, match="must not include metrics"):
        validate_run_record(failed_with_metrics)


def test_completed_with_fallback_requires_intention_to_deploy_evidence() -> None:
    validate_run_record(_fallback_record())

    wrong_flag = _fallback_record()
    wrong_flag["fallback_used"] = False
    with pytest.raises(ValueError, match="fallback_used=true"):
        validate_run_record(wrong_flag)

    no_reason = _fallback_record()
    no_reason.pop("failure_reason")
    with pytest.raises(ValueError, match="failure_reason"):
        validate_run_record(no_reason)

    no_runtime = _fallback_record()
    no_runtime.pop("runtime_seconds")
    with pytest.raises(ValueError, match="runtime_seconds"):
        validate_run_record(no_runtime)


def test_failed_record_requires_boolean_audit_flags_and_allows_optional_resources() -> None:
    minimal = _failed_record()
    minimal.pop("runtime_seconds")
    minimal.pop("peak_memory_bytes")
    minimal.pop("artifact_hashes")
    validate_run_record(minimal)

    missing_rollback = _failed_record()
    missing_rollback.pop("rollback")
    with pytest.raises(ValueError, match="rollback must be a boolean"):
        validate_run_record(missing_rollback)

    invalid_optional_runtime = _failed_record()
    invalid_optional_runtime["runtime_seconds"] = float("nan")
    with pytest.raises(ValueError, match="finite nonnegative"):
        validate_run_record(invalid_optional_runtime)


@pytest.mark.parametrize(
    "sensitive_extra",
    [
        {"patient_id": "subject-01"},
        {"metadata": {"raw_path": "relative/raw/file.h5"}},
        {"failure_reason": "failed while reading C:\\private\\volume.h5"},
        {"metadata": {"source": "/restricted/volume.h5"}},
        {"metadata": {"source": "restricted/raw/volume.h5"}},
        {"subject_id": "subject-01"},
    ],
)
def test_run_record_rejects_patient_identifiers_and_raw_paths(
    sensitive_extra: dict[str, object],
) -> None:
    record = _completed_record()
    record.update(sensitive_extra)
    with pytest.raises(ValueError, match=r"path|patient"):
        validate_run_record(record)


def test_append_is_canonical_append_only_and_rejects_duplicate(tmp_path: Path) -> None:
    ledger = tmp_path / "runs.jsonl"
    first = _completed_record("run-001")
    second = _failed_record("run-002")

    append_run_record(ledger, first)
    first_bytes = ledger.read_bytes()
    assert first_bytes == canonical_config_bytes(first) + b"\n"
    append_run_record(ledger, second)
    assert ledger.read_bytes().startswith(first_bytes)
    assert [json.loads(line)["run_id"] for line in ledger.read_text().splitlines()] == [
        "run-001",
        "run-002",
    ]

    with pytest.raises(ValueError, match="duplicate run_id"):
        append_run_record(ledger, _completed_record("run-001"))
    assert len(ledger.read_text().splitlines()) == 2


def test_append_rejects_corrupt_or_truncated_existing_ledger(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.jsonl"
    corrupt.write_text("not-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1 is invalid JSON"):
        append_run_record(corrupt, _completed_record())

    truncated = tmp_path / "truncated.jsonl"
    truncated.write_bytes(canonical_config_bytes(_completed_record("existing")))
    with pytest.raises(ValueError, match="truncated"):
        append_run_record(truncated, _completed_record("new"))


def test_concurrent_unique_appends_produce_complete_json_lines(tmp_path: Path) -> None:
    ledger = tmp_path / "concurrent.jsonl"
    records = [_completed_record(f"run-{index:03d}") for index in range(16)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda record: append_run_record(ledger, record), records))

    parsed = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert len(parsed) == 16
    assert {record["run_id"] for record in parsed} == {record["run_id"] for record in records}


def test_concurrent_duplicate_run_id_allows_exactly_one_append(tmp_path: Path) -> None:
    ledger = tmp_path / "duplicate-race.jsonl"
    records = [_completed_record("same-run") for _ in range(8)]

    def attempt(record: dict[str, object]) -> str:
        try:
            append_run_record(ledger, record)
        except ValueError:
            return "rejected"
        return "appended"

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(attempt, records))
    assert outcomes.count("appended") == 1
    assert outcomes.count("rejected") == 7
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 1


def test_append_run_ledger_cli(tmp_path: Path) -> None:
    ledger = tmp_path / "cli-ledger.jsonl"
    record_path = tmp_path / "record.json"
    record_path.write_text(json.dumps(_completed_record("cli-run")), encoding="utf-8")
    script = Path(__file__).parents[1] / "scripts" / "append_run_ledger.py"

    completed = subprocess.run(
        [sys.executable, str(script), "--ledger", str(ledger), "--record", str(record_path)],
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout)["run_id"] == "cli-run"
    assert json.loads(ledger.read_text(encoding="utf-8"))["run_id"] == "cli-run"


def test_concurrent_cli_processes_preserve_jsonl_records(tmp_path: Path) -> None:
    ledger = tmp_path / "multiprocess-ledger.jsonl"
    script = Path(__file__).parents[1] / "scripts" / "append_run_ledger.py"
    record_paths: list[Path] = []
    for index in range(8):
        record_path = tmp_path / f"record-{index}.json"
        record_path.write_text(
            json.dumps(_completed_record(f"process-run-{index}")), encoding="utf-8"
        )
        record_paths.append(record_path)

    def invoke(record_path: Path) -> None:
        subprocess.run(
            [
                sys.executable,
                str(script),
                "--ledger",
                str(ledger),
                "--record",
                str(record_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(invoke, record_paths))

    records = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 8
    assert {record["run_id"] for record in records} == {
        f"process-run-{index}" for index in range(8)
    }


def test_seal_protocol_cli(tmp_path: Path) -> None:
    protocol = tmp_path / "protocol.md"
    config = tmp_path / "config.yaml"
    output = tmp_path / "seal.json"
    protocol.write_text("# Protocol\n", encoding="utf-8")
    config.write_text("study: safetta\nstatus: sealed\nsealed_test_locked: true\n", encoding="utf-8")
    script = Path(__file__).parents[1] / "scripts" / "seal_protocol.py"

    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--project-root",
            str(tmp_path),
            "--protocol",
            protocol.name,
            "--config",
            config.name,
            "--output",
            output.name,
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    summary = json.loads(completed.stdout)
    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert summary["manifest"] == "seal.json"
    assert summary["seal_hash"] == hash_artifact(output)
    assert summary["config_hash"] == manifest["config"]["canonical_sha256"]
    assert summary["sealed_test_locked"] is True
