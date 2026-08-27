"""Fail-closed tests for governance and sensitivity evidence builders."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from safetta_mri.evidence import (
    build_data_governance_attestation,
    build_sensitivity_development_ledger,
    build_sensitivity_validation_manifest,
    publish_json_bundle_exclusive,
    render_json_artifact,
)
from safetta_mri.provenance import (
    canonical_config_hash,
    hash_artifact,
    validate_data_governance_attestation,
    validate_sensitivity_development_ledger,
    validate_sensitivity_validation_manifest,
)

HASH_A = "a" * 64
HASH_B = "b" * 64


def _split() -> dict[str, object]:
    payload: dict[str, object] = {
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
                {"volume_id": "source-dev", "role": "dev"},
                {"volume_id": "source-train", "role": "train"},
            ],
        },
        "tta_development_volume_ids": ["tta-dev-1", "tta-dev-2"],
        "sealed_test_volume_ids": ["sealed-test-1"],
    }
    return {**payload, "manifest_sha256": canonical_config_hash(payload)}


def _raw_ledger() -> dict[str, object]:
    return {
        "schema_version": 1,
        "purpose": "sensitivity_development_observations_v1",
        "run_id": "sensitivity-dev-run-v1",
        "instrumentation_id": "complete-access-audit-v1",
        "evaluator_id": "fixture-evaluator",
        "recorded_at_utc": "2026-08-18T02:00:00+00:00",
        "estimator_id": "engineering-acs-zero-fill-rss-v1",
        "access_audit_scope": "complete_instrumented_sensitivity_validation_run_v1",
        "access_log_complete": True,
        "accessed_volume_ids": ["tta-dev-1", "tta-dev-2"],
        "observations": [
            {"volume_id": "tta-dev-2", "endpoint_id": "map_nmse", "observed_value": 0.03},
            {"volume_id": "tta-dev-1", "endpoint_id": "map_nmse", "observed_value": 0.01},
            {"volume_id": "tta-dev-2", "endpoint_id": "map_ssim", "observed_value": 0.90},
            {"volume_id": "tta-dev-1", "endpoint_id": "map_ssim", "observed_value": 0.94},
        ],
    }


def _plan() -> dict[str, object]:
    return {
        "plan_id": "sensitivity-acceptance-v1",
        "declared_at_utc": "2026-08-18T01:00:00+00:00",
        "criteria": [
            {
                "endpoint_id": "map_nmse",
                "aggregation": "mean_over_tta_development_volumes",
                "direction": "at_most",
                "threshold": 0.03,
            },
            {
                "endpoint_id": "map_ssim",
                "aggregation": "mean_over_tta_development_volumes",
                "direction": "at_least",
                "threshold": 0.90,
            },
        ],
    }


def _governance_metadata() -> dict[str, object]:
    return {
        "schema_version": 2,
        "purpose": "data_governance_integrity_attestation_v2",
        "attestation_id": "fixture-attestation-v2",
        "dataset_id": "fixture-dataset",
        "decision": "authorized",
        "software_validation_scope": "integrity_and_schema_only_not_legal_or_ethics_sufficiency",
        "accountable_reviewer": {
            "reviewer_id": "fixture-reviewer",
            "reviewer_role": "institutional_data_steward",
            "reviewed_at_utc": "2026-08-18T03:00:00+00:00",
            "legal_and_ethics_sufficiency_determined_by_human": True,
        },
        "dataset_release": {"release_id": "release-v1", "release_date": "2026-01-01"},
        "terms_or_dua": {
            "document_id": "dua-v1",
            "document_version": "v1",
            "effective_date": "2026-01-01",
            "accepted_at_utc": "2026-08-01T00:00:00+00:00",
        },
        "institutional_determination": {
            "determination_id": "irb-determination-v1",
            "document_version": "v1",
            "determination_type": "institutional_not_human_subjects_research",
            "decision_date": "2026-07-01",
            "expires_at_utc": None,
        },
        "access_authorization": {
            "authorization_id": "access-v1",
            "document_version": "v1",
            "granted_at_utc": "2026-08-01T00:00:00+00:00",
            "expires_at_utc": "2027-08-01T00:00:00+00:00",
        },
        "retention_and_disclosure": {
            "policy_id": "retention-v1",
            "document_version": "v1",
            "effective_date": "2026-01-01",
            "retention_condition_code": "delete_after_access_termination",
            "redistribution_permitted": False,
            "aggregate_results_publication_permitted": True,
        },
        "access_authorized": True,
        "terms_accepted": True,
        "institutional_use_authorized": True,
        "sealed_test_use_authorized": True,
        "grouping_key_verified": False,
    }


def _governance_evidence(tmp_path: Path) -> dict[str, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = {}
    for role in (
        "dataset_release",
        "terms_or_dua",
        "institutional_determination",
        "access_authorization",
        "retention_and_disclosure",
    ):
        path = tmp_path / f"private-{role}.bin"
        path.write_bytes(f"private fixture evidence for {role}".encode())
        paths[role] = path
    return paths


def _built_sensitivity() -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    split = _split()
    ledger = build_sensitivity_development_ledger(
        _raw_ledger(),
        protocol_config_sha256=HASH_A,
        implementation_manifest_sha256=HASH_B,
        data_split_manifest_sha256="c" * 64,
        data_split_manifest=split,
    )
    ledger_hash = hashlib.sha256(render_json_artifact(ledger)).hexdigest()
    manifest = build_sensitivity_validation_manifest(
        protocol_config_sha256=HASH_A,
        implementation_manifest_sha256=HASH_B,
        data_split_manifest_sha256="c" * 64,
        data_split_manifest=split,
        development_ledger_sha256=ledger_hash,
        development_ledger=ledger,
        acceptance_plan=_plan(),
        expected_estimator_id="engineering-acs-zero-fill-rss-v1",
    )
    return split, ledger, manifest


def test_governance_builder_hashes_private_evidence_and_limits_software_scope(
    tmp_path: Path,
) -> None:
    paths = _governance_evidence(tmp_path)
    manifest = build_data_governance_attestation(_governance_metadata(), evidence_paths=paths)
    assert manifest["decision"] == "authorized"
    assert manifest["software_validation_scope"].endswith("not_legal_or_ethics_sufficiency")
    for role, path in paths.items():
        assert manifest[role]["evidence_sha256"] == hash_artifact(path)
    assert validate_data_governance_attestation(manifest)["analysis_unit"] == ("acquisition_volume")


def test_governance_v2_rejects_tamper_expiry_and_manual_authorization(tmp_path: Path) -> None:
    manifest = build_data_governance_attestation(
        _governance_metadata(), evidence_paths=_governance_evidence(tmp_path)
    )
    tampered = deepcopy(manifest)
    tampered["dataset_release"]["release_id"] = "changed"
    with pytest.raises(ValueError, match="canonical digest"):
        validate_data_governance_attestation(tampered)

    expired_metadata = _governance_metadata()
    expired_metadata["access_authorization"]["expires_at_utc"] = "2026-08-02T00:00:00+00:00"
    with pytest.raises(ValueError, match="expired"):
        build_data_governance_attestation(
            expired_metadata, evidence_paths=_governance_evidence(tmp_path / "expired")
        )

    not_human = _governance_metadata()
    not_human["accountable_reviewer"]["legal_and_ethics_sufficiency_determined_by_human"] = False
    with pytest.raises(ValueError, match="human legal/ethics determination"):
        build_data_governance_attestation(
            not_human, evidence_paths=_governance_evidence(tmp_path / "not-human")
        )

    with pytest.raises(ValueError, match="schema v2"):
        validate_data_governance_attestation(
            {
                "schema_version": 1,
                "attestation_id": "legacy",
                "dataset_id": "fixture-dataset",
            }
        )


def test_sensitivity_decision_is_recomputed_from_exact_development_ledger() -> None:
    split, ledger, manifest = _built_sensitivity()
    assert manifest["decision"] == "accepted"
    assert manifest["engineering_default_only"] is False
    assert [item["aggregated_value"] for item in manifest["observed_results"]] == pytest.approx(
        [
            0.02,
            0.92,
        ]
    )
    normalized = validate_sensitivity_validation_manifest(
        manifest,
        protocol_config_sha256=HASH_A,
        implementation_manifest_sha256=HASH_B,
        data_split_manifest_sha256="c" * 64,
        data_split_manifest=split,
        development_ledger_sha256=manifest["development_ledger_sha256"],
        development_ledger=ledger,
        expected_estimator_id="engineering-acs-zero-fill-rss-v1",
    )
    assert normalized["sealed_test_data_accessed"] is False


def test_sensitivity_rejects_manual_acceptance_posthoc_threshold_and_incomplete_coverage() -> None:
    split, ledger, manifest = _built_sensitivity()
    failed = deepcopy(manifest)
    failed["acceptance_plan"]["criteria"][0]["threshold"] = 0.001
    payload = dict(failed)
    payload.pop("manifest_sha256")
    failed["manifest_sha256"] = canonical_config_hash(payload)
    with pytest.raises(ValueError, match=r"observed_results|recomputed decision"):
        validate_sensitivity_validation_manifest(
            failed,
            protocol_config_sha256=HASH_A,
            implementation_manifest_sha256=HASH_B,
            data_split_manifest_sha256="c" * 64,
            data_split_manifest=split,
            development_ledger_sha256=manifest["development_ledger_sha256"],
            development_ledger=ledger,
        )

    posthoc = deepcopy(manifest)
    posthoc["acceptance_plan"]["declared_at_utc"] = "2026-08-18T03:00:00+00:00"
    payload = dict(posthoc)
    payload.pop("manifest_sha256")
    posthoc["manifest_sha256"] = canonical_config_hash(payload)
    with pytest.raises(ValueError, match="declared after observations"):
        validate_sensitivity_validation_manifest(
            posthoc,
            protocol_config_sha256=HASH_A,
            implementation_manifest_sha256=HASH_B,
            data_split_manifest_sha256="c" * 64,
            data_split_manifest=split,
            development_ledger_sha256=manifest["development_ledger_sha256"],
            development_ledger=ledger,
        )

    incomplete = deepcopy(ledger)
    incomplete["observations"] = incomplete["observations"][:-1]
    with pytest.raises(ValueError, match="exactly cover"):
        validate_sensitivity_validation_manifest(
            manifest,
            protocol_config_sha256=HASH_A,
            implementation_manifest_sha256=HASH_B,
            data_split_manifest_sha256="c" * 64,
            data_split_manifest=split,
            development_ledger_sha256=manifest["development_ledger_sha256"],
            development_ledger=incomplete,
        )


def test_sensitivity_rejects_sealed_test_access_wrong_binding_and_legacy_assertion() -> None:
    split, ledger, manifest = _built_sensitivity()
    leaked = deepcopy(ledger)
    leaked["accessed_volume_ids"] = ["sealed-test-1", "tta-dev-1", "tta-dev-2"]
    with pytest.raises(ValueError, match=r"exactly equal|sealed-test"):
        validate_sensitivity_development_ledger(
            leaked,
            protocol_config_sha256=HASH_A,
            implementation_manifest_sha256=HASH_B,
            data_split_manifest_sha256="c" * 64,
            estimator_id="engineering-acs-zero-fill-rss-v1",
            tta_development_volume_ids=["tta-dev-1", "tta-dev-2"],
            sealed_test_volume_ids=["sealed-test-1"],
        )
    with pytest.raises(ValueError, match="different full data-split manifest"):
        validate_sensitivity_validation_manifest(
            manifest,
            protocol_config_sha256=HASH_A,
            implementation_manifest_sha256=HASH_B,
            data_split_manifest_sha256="d" * 64,
            data_split_manifest=split,
            development_ledger_sha256=manifest["development_ledger_sha256"],
            development_ledger=ledger,
        )
    with pytest.raises(ValueError, match="schema v2"):
        validate_sensitivity_validation_manifest(
            {
                "schema_version": 1,
                "estimator_id": "engineering-acs-zero-fill-rss-v1",
                "decision": "accepted",
                "sealed_test_data_accessed": False,
            },
            protocol_config_sha256=HASH_A,
            implementation_manifest_sha256=HASH_B,
            data_split_manifest_sha256="c" * 64,
            data_split_manifest=split,
            development_ledger_sha256=manifest["development_ledger_sha256"],
            development_ledger=ledger,
        )


def test_local_builder_clis_publish_strict_artifacts_without_private_paths(tmp_path: Path) -> None:
    project_root = Path(__file__).parents[1]
    governance_metadata = tmp_path / "governance-metadata.json"
    governance_metadata.write_text(json.dumps(_governance_metadata()), encoding="utf-8")
    evidence = _governance_evidence(tmp_path)
    governance_output = tmp_path / "governance.json"
    governance_cli = project_root / "scripts" / "build_governance_attestation.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(governance_cli),
            "--metadata",
            str(governance_metadata),
            "--dataset-release-evidence",
            str(evidence["dataset_release"]),
            "--terms-or-dua-evidence",
            str(evidence["terms_or_dua"]),
            "--institutional-determination-evidence",
            str(evidence["institutional_determination"]),
            "--access-authorization-evidence",
            str(evidence["access_authorization"]),
            "--retention-and-disclosure-evidence",
            str(evidence["retention_and_disclosure"]),
            "--output",
            str(governance_output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(completed.stdout)["software_decided_legal_sufficiency"] is False
    assert str(tmp_path) not in governance_output.read_text(encoding="utf-8")

    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(
        json.dumps(
            {"model": {"sensitivity_estimator_candidate": "engineering-acs-zero-fill-rss-v1"}}
        ),
        encoding="utf-8",
    )
    implementation_path = tmp_path / "implementation.json"
    implementation_path.write_text('{"implementation":"fixture"}\n', encoding="utf-8")
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps(_split()), encoding="utf-8")
    raw_path = tmp_path / "raw-ledger.json"
    raw_path.write_text(json.dumps(_raw_ledger()), encoding="utf-8")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(_plan()), encoding="utf-8")
    ledger_output = tmp_path / "ledger.json"
    validation_output = tmp_path / "sensitivity.json"
    sensitivity_cli = project_root / "scripts" / "build_sensitivity_validation.py"
    sensitivity_run = subprocess.run(
        [
            sys.executable,
            str(sensitivity_cli),
            "--protocol-config",
            str(protocol_path),
            "--implementation-manifest",
            str(implementation_path),
            "--data-split-manifest",
            str(split_path),
            "--raw-development-ledger",
            str(raw_path),
            "--acceptance-plan",
            str(plan_path),
            "--ledger-output",
            str(ledger_output),
            "--validation-output",
            str(validation_output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(sensitivity_run.stdout)
    assert summary["decision_recomputed"] is True
    assert summary["development_ledger_artifact_sha256"] == hash_artifact(ledger_output)
    assert json.loads(validation_output.read_text(encoding="utf-8"))["decision"] == "accepted"


def test_new_evidence_schemas_are_valid_json() -> None:
    schema_root = Path(__file__).parents[1] / "schemas"
    for name in (
        "data_governance_attestation.schema.json",
        "sensitivity_development_ledger.schema.json",
        "sensitivity_validation.schema.json",
    ):
        parsed = json.loads((schema_root / name).read_text(encoding="utf-8"))
        assert parsed["$schema"] == "https://json-schema.org/draft/2020-12/schema"


def test_multi_artifact_evidence_publish_rolls_back_on_collision(tmp_path: Path) -> None:
    first = tmp_path / "first.json"
    occupied = tmp_path / "occupied.json"
    occupied.write_text("do-not-overwrite", encoding="utf-8")
    with pytest.raises(FileExistsError):
        publish_json_bundle_exclusive({first: {"value": 1}, occupied: {"value": 2}})
    assert not first.exists()
    assert occupied.read_text(encoding="utf-8") == "do-not-overwrite"
