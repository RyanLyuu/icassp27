"""Tests for the protocol-locked confirmatory result analysis."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
import yaml
from calibration_fixture import (
    add_inference_calibration_policy,
    write_inference_calibration_fixture,
)

from safetta_mri.environment import capture_environment_snapshot
from safetta_mri.evidence import (
    build_sensitivity_development_ledger,
    build_sensitivity_validation_manifest,
    render_json_artifact,
)
from safetta_mri.implementation import create_implementation_manifest
from safetta_mri.provenance import canonical_config_hash, hash_artifact, seal_protocol
from safetta_mri.results import (
    materialize_results,
    publish_materialized_results,
    verify_result_bindings,
)
from safetta_mri.slice_selection import SLICE_SELECTOR_VERSION, select_adaptation_slices

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _PROJECT_ROOT / "scripts" / "analyze_results.py"
_SPEC = importlib.util.spec_from_file_location("safetta_analyze_results", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_ANALYSIS = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _ANALYSIS
_SPEC.loader.exec_module(_ANALYSIS)

build_expected_design = _ANALYSIS.build_expected_design
run_analysis = _ANALYSIS.run_analysis
validate_expected_design = _ANALYSIS.validate_expected_design
validate_terminal_manifest = _ANALYSIS.validate_terminal_manifest
validate_metrics_against_design = _ANALYSIS.validate_metrics_against_design
validate_resources_against_design = _ANALYSIS.validate_resources_against_design
validate_seal_binding = _ANALYSIS.validate_seal_binding


def _governance_v2(dataset_id: str) -> dict[str, object]:
    manifest: dict[str, object] = {
        "schema_version": 2,
        "purpose": "data_governance_integrity_attestation_v2",
        "attestation_id": "unit-test-attestation-v2",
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
            "evidence_sha256": "a" * 64,
        },
        "terms_or_dua": {
            "document_id": "fixture-dua-v1",
            "document_version": "v1",
            "effective_date": "2026-01-01",
            "accepted_at_utc": "2026-08-01T00:00:00+00:00",
            "evidence_sha256": "b" * 64,
        },
        "institutional_determination": {
            "determination_id": "fixture-determination-v1",
            "document_version": "v1",
            "determination_type": "institutional_not_human_subjects_research",
            "decision_date": "2026-07-01",
            "expires_at_utc": None,
            "evidence_sha256": "c" * 64,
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
        "grouping_key_verified": False,
    }
    manifest["manifest_sha256"] = canonical_config_hash(manifest)
    return manifest


def _protocol() -> dict:
    with (_PROJECT_ROOT / "configs" / "protocol.yaml").open(encoding="utf-8") as handle:
        protocol = yaml.safe_load(handle)
    protocol["sealed_test_locked"] = True
    protocol["confirmatory_analysis"]["bootstrap_replicates"] = 100
    protocol["confirmatory_analysis"]["pvalue_replicates"] = 100
    protocol["confirmatory_analysis"]["sign_flip_sensitivity_replicates"] = 100
    protocol["confirmatory_analysis"]["analysis_seed"] = 7
    protocol["randomness"]["training_seeds"] = [11, 22, 33]
    protocol["randomness"]["evaluation_mask_seeds"] = [0, 1]
    return protocol


def _manifest() -> dict[str, object]:
    volume_ids = tuple(f"pseudovol-{index:03d}" for index in range(1, 9))
    return build_expected_design(
        design_id="unit-test-design",
        volume_ids=volume_ids,
        condition_ids=("C0", "C1", "C2", "C3"),
        mask_seeds=(0, 1),
        training_seeds=(11, 22, 33),
        method_ids=("B3", "B4", "B5", "P"),
        slice_role_manifest_sha256="a" * 64,
        slice_role_sha256_by_volume={
            volume: f"{index:064x}" for index, volume in enumerate(volume_ids, start=1)
        },
    )


def _seal_binding(
    *, planned_hash: str = "e" * 64, estimator_id: str = "formal-sense-v1"
) -> dict[str, object]:
    return {
        "status": "pass",
        "seal_manifest_relative_path": "evidence/seal.json",
        "seal_manifest_sha256": "1" * 64,
        "protocol_config_sha256": "2" * 64,
        "protocol_config_artifact_sha256": "7" * 64,
        "protocol_document_sha256": "3" * 64,
        "implementation_manifest_sha256": "4" * 64,
        "environment_snapshot_relative_path": "evidence/environment_snapshot.json",
        "environment_snapshot_sha256": "8" * 64,
        "source_checkpoint_manifest_sha256": "5" * 64,
        "slice_role_manifest_sha256": "a" * 64,
        "sensitivity_validation_sha256": "6" * 64,
        "inference_calibration_sha256": "9" * 64,
        "inference_calibration_decision": "accepted",
        "sensitivity_validation_estimator_id": estimator_id,
        "sensitivity_validation_decision": "accepted",
        "expected_design_sha256": planned_hash,
        "analysis_unit": "acquisition_volume",
        "patient_disjointness": "unverified_without_authorized_grouping_key",
        "patient_disjoint_limitation": True,
    }


def _terminal(
    manifest: dict[str, object],
    status: str = "completed",
    *,
    binding: dict[str, object] | None = None,
    planned_hash: str = "e" * 64,
) -> dict[str, object]:
    binding = binding or _seal_binding(planned_hash=planned_hash)
    estimator_id = str(binding["sensitivity_validation_estimator_id"])
    return {
        "schema_version": 1,
        "design_id": manifest["design_id"],
        "planned_design_sha256": planned_hash,
        "seal_manifest_sha256": binding["seal_manifest_sha256"],
        "protocol_config_sha256": binding["protocol_config_sha256"],
        "protocol_document_sha256": binding["protocol_document_sha256"],
        "implementation_manifest_sha256": binding["implementation_manifest_sha256"],
        "environment_snapshot_sha256": binding["environment_snapshot_sha256"],
        "source_checkpoint_manifest_sha256": binding["source_checkpoint_manifest_sha256"],
        "slice_role_manifest_sha256": manifest["slice_role_manifest_sha256"],
        "sensitivity_validation_sha256": binding["sensitivity_validation_sha256"],
        "inference_calibration_sha256": binding["inference_calibration_sha256"],
        "analysis_unit": "acquisition_volume",
        "patient_disjointness": "unverified_without_authorized_grouping_key",
        "patient_disjoint_limitation": True,
        "cells": [
            dict(cell)
            | {
                "status": status,
                "failure_reason": None,
                "fallback_used": False,
                "fallback_description": None,
                "estimator_id": estimator_id,
                "sensitivity_validation_sha256": binding["sensitivity_validation_sha256"],
                "sensitivity_validation_decision": "accepted",
                "engineering_default_only": False,
            }
            for cell in manifest["cells"]
        ],
    }


def _validated_terminal(
    manifest: dict[str, object],
    design: dict[str, object],
    protocol: dict,
    status: str = "completed",
    *,
    raw_terminal: dict[str, object] | None = None,
    binding: dict[str, object] | None = None,
    planned_hash: str = "e" * 64,
) -> dict[str, object]:
    binding = binding or _seal_binding(planned_hash=planned_hash)
    return validate_terminal_manifest(
        raw_terminal or _terminal(manifest, status, binding=binding, planned_hash=planned_hash),
        design,
        protocol,
        planned_design_sha256=planned_hash,
        seal_binding=binding,
    )


def _metrics(
    manifest: dict[str, object], terminal_manifest: dict[str, object] | None = None
) -> pd.DataFrame:
    terminal_manifest = terminal_manifest or _terminal(manifest)
    terminal_by_key = {
        tuple(cell[key] for key in _ANALYSIS.DESIGN_KEYS): cell
        for cell in terminal_manifest["cells"]
    }
    ratios = {"B3": 1.0, "B4": 0.98, "B5": 1.0, "P": 0.90}
    rows = []
    for cell in manifest["cells"]:
        key_tuple = tuple(cell[key] for key in _ANALYSIS.DESIGN_KEYS)
        terminal_cell = terminal_by_key[key_tuple]
        if terminal_cell["status"] != "completed":
            continue
        ratio = ratios[cell["method"]]
        if terminal_cell["fallback_used"]:
            ratio = ratios[{"B4": "B3", "P": "B5"}[cell["method"]]]
        rows.append(
            {key: cell[key] for key in _ANALYSIS.DESIGN_KEYS}
            | {
                "nmse": 0.05 * ratio,
                "slice_role_sha256": cell["slice_role_sha256"],
                "endpoint_slice_scope": "full_volume_all_slices",
            }
        )
    return pd.DataFrame(rows)


def _resources(
    manifest: dict[str, object], terminal_manifest: dict[str, object] | None = None
) -> pd.DataFrame:
    terminal_manifest = terminal_manifest or _terminal(manifest)
    terminal_by_key = {
        tuple(cell[key] for key in _ANALYSIS.DESIGN_KEYS): cell
        for cell in terminal_manifest["cells"]
    }
    rows = []
    for cell in manifest["cells"]:
        terminal_cell = terminal_by_key[tuple(cell[key] for key in _ANALYSIS.DESIGN_KEYS)]
        if terminal_cell["status"] != "completed":
            continue
        adaptive = cell["method"] in {"B4", "P"}
        fallback = bool(terminal_cell["fallback_used"])
        terminal_status = "frozen_fallback" if fallback else ("adapted" if adaptive else "frozen")
        rows.append(
            {key: cell[key] for key in _ANALYSIS.DESIGN_KEYS}
            | {
                "adaptation_seconds": 10.0 if adaptive else 0.0,
                "frozen_inference_seconds": 1.0,
                "peak_memory_bytes": 120,
                "frozen_peak_memory_bytes": 100,
                "terminal_status": terminal_status,
                "fallback_used": fallback,
            }
        )
    return pd.DataFrame(rows)


def test_builder_generates_immutable_complete_cartesian_grid() -> None:
    manifest = _manifest()
    assert len(manifest["cells"]) == 8 * 4 * 2 * 3 * 4
    assert all(set(cell) == set(_ANALYSIS.PLANNED_CELL_FIELDS) for cell in manifest["cells"])
    assert all("status" not in cell and "fallback_used" not in cell for cell in manifest["cells"])
    validated = validate_expected_design(manifest, _protocol())
    assert validated["training_seed_lock_mode"] == "explicit_values"
    assert not validated["evaluability_reasons"]


def test_analysis_manifest_schemas_are_strict_json() -> None:
    for filename in (
        "expected_design.schema.json",
        "terminal_results.schema.json",
        "result_bundle.schema.json",
    ):
        schema = json.loads((_PROJECT_ROOT / "schemas" / filename).read_text(encoding="utf-8"))
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"


def test_planned_grid_rejects_missing_cells_protocol_mismatches_and_terminal_fields() -> None:
    incomplete = _manifest()
    incomplete["cells"].pop()
    with pytest.raises(ValueError, match="complete declared Cartesian product"):
        validate_expected_design(incomplete, _protocol())
    bad_method = _manifest()
    bad_method["method_ids"][-1] = "UNLOCKED"
    with pytest.raises(ValueError, match="protocol-locked factorial methods"):
        validate_expected_design(bad_method, _protocol())
    terminal_field = _manifest()
    terminal_field["cells"][0]["status"] = "pending"
    with pytest.raises(ValueError, match="unsupported fields"):
        validate_expected_design(terminal_field, _protocol())
    with pytest.raises(ValueError, match="path-free identifiers"):
        build_expected_design(
            design_id="unit-test-design",
            volume_ids=(r"E:\secret\volume.h5",),
            condition_ids=("C0",),
            mask_seeds=(0,),
            training_seeds=(11,),
            method_ids=("P",),
            slice_role_manifest_sha256="a" * 64,
            slice_role_sha256_by_volume={r"E:\secret\volume.h5": "b" * 64},
        )


def test_terminal_manifest_exactly_covers_grid_and_enforces_outcome_grammar() -> None:
    protocol = _protocol()
    manifest = _manifest()
    design = validate_expected_design(manifest, protocol)
    missing = _terminal(manifest)
    missing["cells"].pop()
    with pytest.raises(ValueError, match="exactly cover"):
        _validated_terminal(manifest, design, protocol, raw_terminal=missing)
    failed = _terminal(manifest)
    failed["cells"][0]["status"] = "failed"
    with pytest.raises(ValueError, match="requires failure_reason"):
        _validated_terminal(manifest, design, protocol, raw_terminal=failed)
    unplanned = _terminal(manifest)
    p_cell = next(cell for cell in unplanned["cells"] if cell["method"] == "P")
    p_cell["fallback_used"] = True
    p_cell["fallback_description"] = "some_other_fallback"
    with pytest.raises(ValueError, match="not a completed protocol-planned"):
        _validated_terminal(manifest, design, protocol, raw_terminal=unplanned)
    drifted = _terminal(manifest)
    drifted["cells"][0]["slice_role_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="differ from the planned grid"):
        _validated_terminal(manifest, design, protocol, raw_terminal=drifted)


def test_terminal_binding_hash_mismatch_is_rejected() -> None:
    protocol = _protocol()
    manifest = _manifest()
    design = validate_expected_design(manifest, protocol)
    wrong_planned = _terminal(manifest)
    with pytest.raises(ValueError, match="planned_design_sha256 does not match sealed bytes"):
        validate_terminal_manifest(
            wrong_planned,
            design,
            protocol,
            planned_design_sha256="d" * 64,
            seal_binding=_seal_binding(planned_hash="d" * 64),
        )
    wrong_seal = _terminal(manifest)
    wrong_seal["protocol_document_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="does not match the verified seal"):
        _validated_terminal(manifest, design, protocol, raw_terminal=wrong_seal)
    false_patient_claim = _terminal(manifest)
    false_patient_claim["patient_disjoint_limitation"] = False
    with pytest.raises(ValueError, match="patient_disjoint_limitation must be true"):
        _validated_terminal(manifest, design, protocol, raw_terminal=false_patient_claim)


def test_completed_planned_fallback_is_included_and_reported() -> None:
    protocol = _protocol()
    manifest = _manifest()
    design = validate_expected_design(manifest, protocol)
    raw_terminal = _terminal(manifest)
    p_cell = next(cell for cell in raw_terminal["cells"] if cell["method"] == "P")
    p_cell["fallback_used"] = True
    p_cell["fallback_description"] = "deploy_matching_frozen_reconstruction"
    terminal = _validated_terminal(manifest, design, protocol, raw_terminal=raw_terminal)
    assert terminal["fallback_count"] == 1
    assert not terminal["evaluability_reasons"]
    output = run_analysis(
        _metrics(manifest, raw_terminal),
        protocol,
        design,
        terminal,
        resources=_resources(manifest, raw_terminal),
        seal_binding=_seal_binding(),
        provenance={},
    )
    fallback_summary = output["results"]["fallbacks"]
    assert fallback_summary["fallback_count"] == 1
    assert fallback_summary["fallback_rate"] == pytest.approx(1 / len(manifest["cells"]))
    assert fallback_summary["by_method"]["P"]["fallback_count"] == 1
    fallback_rows = [
        row for row in output["results"]["efficiency"]["per_cell"] if row["fallback_used"]
    ]
    assert len(fallback_rows) == 1
    assert fallback_rows[0]["terminal_status"] == "frozen_fallback"


def test_metrics_exactly_match_completed_terminal_cells_and_full_volume_scope() -> None:
    protocol = _protocol()
    manifest = _manifest()
    design = validate_expected_design(manifest, protocol)
    raw_terminal = _terminal(manifest)
    terminal = _validated_terminal(manifest, design, protocol)
    metrics = _metrics(manifest, raw_terminal)
    validate_metrics_against_design(metrics, design, terminal)
    with pytest.raises(ValueError, match="missing_completed=1"):
        validate_metrics_against_design(metrics.iloc[:-1], design, terminal)
    failed_raw = _terminal(manifest)
    failed_raw["cells"][0]["status"] = "failed"
    failed_raw["cells"][0]["failure_reason"] = "documented execution failure"
    failed_terminal = _validated_terminal(manifest, design, protocol, raw_terminal=failed_raw)
    with pytest.raises(ValueError, match="unexpected_or_noncompleted=1"):
        validate_metrics_against_design(metrics, design, failed_terminal)
    drifted_hash = metrics.copy()
    drifted_hash.loc[0, "slice_role_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="locked expected-design cell"):
        validate_metrics_against_design(drifted_hash, design, terminal)
    secondary_scope = metrics.copy()
    secondary_scope.loc[0, "endpoint_slice_scope"] = "adaptation_subset"
    with pytest.raises(ValueError, match="full_volume_all_slices"):
        validate_metrics_against_design(secondary_scope, design, terminal)


def test_pending_or_formally_ineligible_terminal_is_not_evaluable() -> None:
    protocol = _protocol()
    manifest = _manifest()
    design = validate_expected_design(manifest, protocol)
    pending_raw = _terminal(manifest, "pending")
    pending = _validated_terminal(manifest, design, protocol, raw_terminal=pending_raw)
    output = run_analysis(pd.DataFrame(), protocol, design, pending, provenance={})
    assert output["analysis_status"] == "not_evaluable"
    assert "terminal cells are pending" in output["evaluability_reasons"][0]
    ineligible_raw = _terminal(manifest)
    for cell in ineligible_raw["cells"]:
        cell["engineering_default_only"] = True
    ineligible = _validated_terminal(manifest, design, protocol, raw_terminal=ineligible_raw)
    output = run_analysis(
        _metrics(manifest, ineligible_raw), protocol, design, ineligible, provenance={}
    )
    assert output["analysis_status"] == "not_evaluable"
    assert any("engineering-default-only" in reason for reason in output["evaluability_reasons"])


def test_missing_resources_or_seal_keeps_statistics_but_is_not_evaluable() -> None:
    protocol = _protocol()
    manifest = _manifest()
    design = validate_expected_design(manifest, protocol)
    terminal = _validated_terminal(manifest, design, protocol)
    output = run_analysis(_metrics(manifest), protocol, design, terminal, provenance={})
    assert output["analysis_status"] == "not_evaluable"
    assert output["results"]["comparisons"]
    assert output["gates"]["adaptation_time"]["status"] == "not_evaluable"
    assert output["gates"]["peak_memory"]["status"] == "not_evaluable"
    assert output["gates"]["seal_binding"]["status"] == "not_evaluable"


def test_resource_ledger_is_strict_and_efficiency_failures_fail_claim() -> None:
    protocol = _protocol()
    manifest = _manifest()
    design = validate_expected_design(manifest, protocol)
    terminal = _validated_terminal(manifest, design, protocol)
    resources = _resources(manifest)
    validate_resources_against_design(resources, design, terminal, protocol)
    invalid = resources.copy()
    invalid.loc[0, "peak_memory_bytes"] = -1
    with pytest.raises(ValueError, match="finite and nonnegative"):
        validate_resources_against_design(invalid, design, terminal, protocol)
    p_index = resources.index[resources["method"] == "P"][0]
    invalid_terminal = resources.copy()
    invalid_terminal.loc[p_index, "terminal_status"] = "frozen"
    with pytest.raises(ValueError, match="terminal_status must map"):
        validate_resources_against_design(invalid_terminal, design, terminal, protocol)
    resources.loc[p_index, "adaptation_seconds"] = 61.0
    resources.loc[p_index, "peak_memory_bytes"] = 151
    output = run_analysis(
        _metrics(manifest),
        protocol,
        design,
        terminal,
        resources=resources,
        seal_binding=_seal_binding(),
        provenance={},
    )
    assert output["analysis_status"] == "fail"
    assert output["gates"]["adaptation_time"]["status"] == "fail"
    assert output["gates"]["peak_memory"]["status"] == "fail"


def test_protocol_locks_holm_family_interaction_and_runtime_randomness() -> None:
    manifest = _manifest()
    bad_interaction = _protocol()
    bad_interaction["confirmatory_analysis"]["interaction"]["beneficial_direction"] = "positive"
    with pytest.raises(ValueError, match="protocol interaction must lock"):
        validate_expected_design(manifest, bad_interaction)
    bad_family = _protocol()
    bad_family["confirmatory_analysis"]["multiplicity_family"] = ["P_vs_B5", "P_vs_B4"]
    with pytest.raises(ValueError, match="multiplicity_family must exactly equal"):
        validate_expected_design(manifest, bad_family)
    missing_secondary = _protocol()
    del missing_secondary["confirmatory_analysis"]["secondary_comparisons"]
    with pytest.raises(ValueError, match="missing a required locked analysis field"):
        validate_expected_design(manifest, missing_secondary)
    crossed_seed_bootstrap = _protocol()
    crossed_seed_bootstrap["confirmatory_analysis"]["bootstrap"] = "crossed_volume_by_training_seed"
    with pytest.raises(ValueError, match="fixed_seed_volume_only_after_seed_averaging"):
        validate_expected_design(manifest, crossed_seed_bootstrap)
    protocol = _protocol()
    design = validate_expected_design(manifest, protocol)
    terminal = _validated_terminal(manifest, design, protocol)
    with pytest.raises(ValueError, match="analysis_seed override"):
        run_analysis(_metrics(manifest), protocol, design, terminal, analysis_seed=8, provenance={})
    with pytest.raises(ValueError, match="pvalue_replicates assertion"):
        run_analysis(
            _metrics(manifest), protocol, design, terminal, pvalue_replicates=101, provenance={}
        )
    pending_raw = _terminal(manifest, "pending")
    pending = _validated_terminal(manifest, design, protocol, raw_terminal=pending_raw)
    with pytest.raises(ValueError, match="analysis_seed override"):
        run_analysis(pd.DataFrame(), protocol, design, pending, analysis_seed=8, provenance={})


def _write_real_sealed_fixture(
    tmp_path: Path,
) -> tuple[dict, dict[str, object], Path, Path, Path]:
    configs = tmp_path / "configs"
    protocol_dir = tmp_path / "protocol"
    evidence = tmp_path / "evidence"
    configs.mkdir()
    protocol_dir.mkdir()
    evidence.mkdir()
    (tmp_path / "src" / "safetta_mri").mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "schemas").mkdir()
    (tmp_path / "src" / "safetta_mri" / "fixture.py").write_text(
        '"""Formal implementation fixture."""\n', encoding="utf-8"
    )
    (tmp_path / "scripts" / "fixture.py").write_text(
        '"""Formal script fixture."""\n', encoding="utf-8"
    )
    (tmp_path / "schemas" / "fixture.json").write_text('{"type":"object"}\n', encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "fixture"\nversion = "0.0.0"\n', encoding="utf-8"
    )
    (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    protocol_path = protocol_dir / "experiment_protocol.md"
    config_path = configs / "protocol.yaml"
    source_config_path = configs / "source_training.yaml"
    design_path = evidence / "expected_design.json"
    slice_path = evidence / "slice_roles.json"
    seal_path = evidence / "seal.json"
    protocol_path.write_text("# locked protocol\n", encoding="utf-8")
    source_config_path.write_bytes(
        (_PROJECT_ROOT / "configs" / "source_training.yaml").read_bytes()
    )

    protocol = _protocol()
    protocol["status"] = "sealed"
    protocol["source_training"]["isolated_config"] = "configs/source_training.yaml"
    with source_config_path.open(encoding="utf-8") as handle:
        protocol["source_training"]["isolated_config_semantic_sha256"] = canonical_config_hash(
            yaml.safe_load(handle)
        )
    volumes = tuple(f"pseudovol-{index:03d}" for index in range(1, 9))
    selection = select_adaptation_slices(
        12,
        requested=protocol["adaptation"]["slices_per_volume"],
        edge_fraction=protocol["adaptation"]["adaptation_edge_fraction"],
        short_volume_policy=protocol["adaptation"]["short_volume_policy"],
    )
    role_hashes = {}
    slice_volumes = []
    for volume in volumes:
        role_payload = {
            "schema_version": 1,
            "selector_version": SLICE_SELECTOR_VERSION,
            "number_of_slices": selection.number_of_slices,
            "primary_evaluation_indices": list(range(selection.number_of_slices)),
            "adaptation_indices": list(selection.adaptation_indices),
            "non_adaptation_indices": list(selection.non_adaptation_indices),
        }
        role_hash = canonical_config_hash(role_payload)
        role_hashes[volume] = role_hash
        slice_volumes.append(
            {
                "volume_id": volume,
                "selector_version": SLICE_SELECTOR_VERSION,
                "n_slices": selection.number_of_slices,
                "adaptation_indices": list(selection.adaptation_indices),
                "non_adaptation_indices": list(selection.non_adaptation_indices),
                "primary_evaluation_indices": list(range(selection.number_of_slices)),
                "slice_role_sha256": role_hash,
            }
        )
    slice_payload = {
        "schema_version": 1,
        "selector_version": SLICE_SELECTOR_VERSION,
        "selector_settings": {
            "requested": protocol["adaptation"]["slices_per_volume"],
            "edge_fraction": protocol["adaptation"]["adaptation_edge_fraction"],
            "short_volume_policy": protocol["adaptation"]["short_volume_policy"],
        },
        "volumes": slice_volumes,
    }
    slice_manifest = dict(slice_payload)
    slice_manifest["manifest_sha256"] = canonical_config_hash(slice_payload)
    slice_path.write_text(json.dumps(slice_manifest, indent=2), encoding="utf-8")
    slice_artifact_hash = hashlib.sha256(slice_path.read_bytes()).hexdigest()
    planned = build_expected_design(
        design_id="unit-test-design",
        volume_ids=volumes,
        condition_ids=("C0", "C1", "C2", "C3"),
        mask_seeds=(0, 1),
        training_seeds=(11, 22, 33),
        method_ids=("B3", "B4", "B5", "P"),
        slice_role_manifest_sha256=slice_artifact_hash,
        slice_role_sha256_by_volume=role_hashes,
    )
    design_path.write_text(json.dumps(planned, indent=2), encoding="utf-8")

    implementation_path = evidence / "implementation.json"
    governance_path = evidence / "data_governance_attestation.json"
    governance_path.write_text(
        json.dumps(_governance_v2(str(protocol["data"]["primary_candidate"]))),
        encoding="utf-8",
    )
    source_split = {
        "schema_version": 1,
        "purpose": "source_train_dev_only",
        "grouping_unit": "acquisition_volume",
        "seed": "unit-test-source-split-v1",
        "assignments": [
            {"volume_id": "source-dev-1", "role": "dev"},
            {"volume_id": "source-train-1", "role": "train"},
        ],
    }
    split_payload = {
        "schema_version": 1,
        "purpose": "formal_volume_roles_v1",
        "dataset_id": protocol["data"]["primary_candidate"],
        "grouping_unit": "acquisition_volume",
        "volume_id_derivation": protocol["identifiers"]["volume_id_derivation"],
        "patient_disjoint_verified": False,
        "source_split": source_split,
        "tta_development_volume_ids": ["tta-dev-1"],
        "sealed_test_volume_ids": list(volumes),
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
    environment_path = evidence / "environment_snapshot.json"
    readiness_paths = {
        "data_governance_attestation": "evidence/data_governance_attestation.json",
        "data_split_manifest": "evidence/data_split_manifest.json",
        "environment_snapshot": "evidence/environment_snapshot.json",
    }
    split_hash = canonical_config_hash(source_split)
    checkpoint_path = evidence / "source_checkpoints.json"
    checkpoints = []
    for seed in (11, 22, 33):
        for initializer, methods, architecture_signature, artifact_label in (
            ("fixed_descriptor_encoder", ["B3", "B4"], "b" * 64, "fixed"),
            ("spatial_encoder", ["B5", "P"], "c" * 64, "spatial"),
        ):
            identity = {
                "schema": "source-checkpoint-group-v1",
                "config_hash": protocol["source_training"]["isolated_config_semantic_sha256"],
                "split_manifest_hash": split_hash,
                "seed": seed,
                "initializer_kind": initializer,
                "model_architecture_id": protocol["model"]["backbone"],
                "model_architecture_signature": architecture_signature,
                "training_objective_version": protocol["source_training"]["objective"],
                "mask_generator_version": protocol["retrospective_sampling"]["generator_version"],
                "sensitivity_estimator_id": protocol["model"]["sensitivity_estimator_candidate"],
            }
            checkpoints.append(
                {
                    "config_hash": protocol["source_training"]["isolated_config_semantic_sha256"],
                    "split_manifest_hash": split_hash,
                    "seed": seed,
                    "initializer_kind": initializer,
                    "methods": methods,
                    "model_architecture_id": protocol["model"]["backbone"],
                    "model_architecture_signature": architecture_signature,
                    "backbone_architecture_signature": "a" * 64,
                    "training_objective_version": protocol["source_training"]["objective"],
                    "mask_generator_version": protocol["retrospective_sampling"][
                        "generator_version"
                    ],
                    "sensitivity_estimator_id": protocol["model"][
                        "sensitivity_estimator_candidate"
                    ],
                    "checkpoint_group_id": f"srcgrp-{canonical_config_hash(identity)}",
                    "epoch": 2,
                    "step": 10,
                    "selection_metric": "development_magnitude_l1",
                    "selection_direction": "minimize",
                    "selection_value": 0.1,
                    "checkpoint_artifact_sha256": hashlib.sha256(
                        f"artifact:{seed}:{artifact_label}".encode()
                    ).hexdigest(),
                    "checkpoint_state_sha256": hashlib.sha256(
                        f"{seed}:{initializer}".encode()
                    ).hexdigest(),
                }
            )
    checkpoint_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "source_training_config_semantic_sha256": protocol["source_training"][
                    "isolated_config_semantic_sha256"
                ],
                "checkpoints": checkpoints,
            }
        ),
        encoding="utf-8",
    )
    sensitivity_path = evidence / "sensitivity_validation.json"
    protocol["seal_requirements"] = {
        **readiness_paths,
        "expected_design_manifest": "evidence/expected_design.json",
        "inference_calibration": "evidence/inference-calibration.json",
        "implementation_manifest": "evidence/implementation.json",
        "sensitivity_development_ledger": "evidence/sensitivity_development_ledger.json",
        "sensitivity_validation": "evidence/sensitivity_validation.json",
        "slice_role_manifest": "evidence/slice_roles.json",
        "source_checkpoint_manifest": "evidence/source_checkpoints.json",
        "source_training_config": "configs/source_training.yaml",
    }
    add_inference_calibration_policy(protocol)
    config_path.write_text(yaml.safe_dump(protocol, sort_keys=False), encoding="utf-8")
    create_implementation_manifest(project_root=tmp_path, output_path=implementation_path)
    implementation_hash = hash_artifact(implementation_path)
    capture_environment_snapshot(
        uv_lock_path=tmp_path / "uv.lock",
        implementation_manifest_path=implementation_path,
        protocol_config_path=config_path,
        output=environment_path,
        captured_at=datetime(2026, 8, 18, tzinfo=UTC),
    )
    config_hash = canonical_config_hash(protocol)
    split_hash = hash_artifact(split_path)
    ledger = build_sensitivity_development_ledger(
        {
            "schema_version": 1,
            "purpose": "sensitivity_development_observations_v1",
            "run_id": "fixture-sensitivity-dev-v1",
            "instrumentation_id": "fixture-complete-access-audit-v1",
            "evaluator_id": "fixture-evaluator",
            "recorded_at_utc": "2026-08-18T02:00:00+00:00",
            "estimator_id": protocol["model"]["sensitivity_estimator_candidate"],
            "access_audit_scope": "complete_instrumented_sensitivity_validation_run_v1",
            "access_log_complete": True,
            "accessed_volume_ids": ["tta-dev-1"],
            "observations": [
                {
                    "volume_id": "tta-dev-1",
                    "endpoint_id": "map_nmse",
                    "observed_value": 0.01,
                }
            ],
        },
        protocol_config_sha256=config_hash,
        implementation_manifest_sha256=implementation_hash,
        data_split_manifest_sha256=split_hash,
        data_split_manifest={
            **split_payload,
            "manifest_sha256": canonical_config_hash(split_payload),
        },
    )
    ledger_path = evidence / "sensitivity_development_ledger.json"
    ledger_path.write_bytes(render_json_artifact(ledger))
    sensitivity = build_sensitivity_validation_manifest(
        protocol_config_sha256=config_hash,
        implementation_manifest_sha256=implementation_hash,
        data_split_manifest_sha256=split_hash,
        data_split_manifest={
            **split_payload,
            "manifest_sha256": canonical_config_hash(split_payload),
        },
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
        expected_estimator_id=str(protocol["model"]["sensitivity_estimator_candidate"]),
    )
    sensitivity_path.write_bytes(render_json_artifact(sensitivity))
    write_inference_calibration_fixture(
        project_root=tmp_path,
        protocol_config_path=config_path,
        expected_design_path=evidence / "expected_design.json",
        implementation_manifest_path=implementation_path,
    )
    seal_protocol(
        protocol_path=protocol_path,
        config_path=config_path,
        output_path=seal_path,
        project_root=tmp_path,
    )
    return protocol, planned, config_path, protocol_path, seal_path


def _failed_formal_outcomes(bindings) -> list[dict[str, object]]:
    outcomes: list[dict[str, object]] = []
    for cell in bindings.planned_cells:
        method = str(cell["method"])
        training_seed = int(cell["training_seed"])
        checkpoint = next(
            record
            for record in bindings.source_checkpoints
            if record["seed"] == training_seed and method in record["methods"]
        )
        key = {field: cell[field] for field in _ANALYSIS.DESIGN_KEYS}
        outcomes.append(
            {
                "schema_version": 1,
                "run_id": canonical_config_hash(key),
                "expected_design_key": key,
                **key,
                "config_sha256": bindings.protocol_config_sha256,
                "protocol_sha256": bindings.protocol_document_sha256,
                "implementation_sha256": bindings.implementation_manifest_sha256,
                "environment_snapshot_sha256": bindings.environment_snapshot_sha256,
                "checkpoint_artifact_sha256": checkpoint["checkpoint_artifact_sha256"],
                "checkpoint_state_sha256": checkpoint["checkpoint_state_sha256"],
                "sensitivity_estimator_id": bindings.sensitivity_validation["estimator_id"],
                "execution_scope": "sealed_formal",
                "seal_sha256": bindings.seal_manifest_sha256,
                "normalization_unit": "slice_within_acquisition_volume",
                "sensitivity_validation_sha256": bindings.sensitivity_validation_sha256,
                "sensitivity_formal_use_approved": True,
                "target_access_phase": "offline_evaluation_only",
                "adaptation_target_access": False,
                "model_selection_target_access": False,
                "full_measurement_final_pass": False,
                "memory_scope": "end_to_end_method_peak_gpu_allocated_bytes",
                "residual_initialization": "zero_per_volume",
                "residual_initial_norm": 0.0 if method in {"B4", "P"} else None,
                "status": "failed",
                "fallback_used": False,
                "fallback_description": None,
                "failure_code": "fixture_failure",
                "failure_stage": "fixture_setup",
                "failure_reason": "deliberate failed-cell fixture; no scientific result",
                "metrics": None,
                "adaptation_subset_metrics": None,
                "non_adaptation_subset_metrics": None,
                "adaptation_seconds": None,
                "frozen_inference_seconds": None,
                "final_inference_seconds": None,
                "peak_memory_bytes": None,
                "peak_memory_numerator_bytes": None,
                "frozen_peak_memory_bytes_denominator": None,
                "peak_memory_ratio_vs_frozen": None,
                "selected_latent_sha256": None,
                "n_reconstructed_slices": 0,
                "guard_audit": None,
                "guard_rolled_back": None,
                "guard_selected_baseline": None,
                "deployment_source_method": None,
            }
        )
    return outcomes


def test_real_seal_to_analysis_roundtrip_uses_public_sensitivity_schema(tmp_path: Path) -> None:
    protocol, manifest, config_path, protocol_path, seal_path = _write_real_sealed_fixture(tmp_path)
    design_path = tmp_path / "evidence" / "expected_design.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    binding = validate_seal_binding(
        seal,
        seal_manifest_path=seal_path,
        project_root=tmp_path,
        protocol_config_path=config_path,
        protocol_document_path=protocol_path,
        expected_design_path=design_path,
    )
    assert binding["status"] == "pass"
    assert binding["protocol_config_sha256"] == canonical_config_hash(protocol)
    assert binding["sensitivity_validation_decision"] == "accepted"
    assert binding["inference_calibration_decision"] == "accepted"
    assert binding["inference_calibration_sha256"] == hash_artifact(
        tmp_path / "evidence" / "inference-calibration.json"
    )
    assert binding["analysis_unit"] == "acquisition_volume"
    assert binding["patient_disjoint_limitation"] is True
    result_bindings = verify_result_bindings(
        project_root=tmp_path,
        seal_manifest_path=seal_path,
        planned_design_path=design_path,
    )
    assert result_bindings.planned_design_sha256 == binding["expected_design_sha256"]
    assert result_bindings.protocol_config_sha256 == binding["protocol_config_sha256"]
    assert result_bindings.patient_disjoint_limitation is True
    planned_hash = hashlib.sha256(design_path.read_bytes()).hexdigest()
    design = validate_expected_design(manifest, protocol)
    raw_terminal = _terminal(manifest, binding=binding, planned_hash=planned_hash)
    terminal = _validated_terminal(
        manifest,
        design,
        protocol,
        raw_terminal=raw_terminal,
        binding=binding,
        planned_hash=planned_hash,
    )
    output = run_analysis(
        _metrics(manifest, raw_terminal),
        protocol,
        design,
        terminal,
        resources=_resources(manifest, raw_terminal),
        seal_binding=binding,
        provenance={},
    )
    assert output["analysis_status"] == "pass"
    assert output["seal_binding"]["expected_design_sha256"] == planned_hash
    original_planned_hash = planned_hash
    raw_terminal["cells"][0]["status"] = "pending"
    assert hashlib.sha256(design_path.read_bytes()).hexdigest() == original_planned_hash


def test_cli_defaults_to_protocol_and_rejects_randomness_overrides(tmp_path: Path) -> None:
    protocol, manifest, config_path, protocol_path, seal_path = _write_real_sealed_fixture(tmp_path)
    design_path = tmp_path / "evidence" / "expected_design.json"
    del manifest
    bindings = verify_result_bindings(
        project_root=tmp_path,
        seal_manifest_path=seal_path,
        planned_design_path=design_path,
    )
    raw_path = tmp_path / "results" / "raw.jsonl"
    raw_path.parent.mkdir()
    outcomes = _failed_formal_outcomes(bindings)
    raw_path.write_bytes(b"".join(json.dumps(item).encode() + b"\n" for item in outcomes))
    materialized = materialize_results(
        outcomes,
        bindings=bindings,
        materialized_at=datetime(2026, 8, 18, 1, 2, tzinfo=UTC),
    )
    terminal_path = tmp_path / "results" / "terminal.json"
    ledger_path = tmp_path / "results" / "runs.jsonl"
    metrics_path = tmp_path / "results" / "metrics.csv"
    resources_path = tmp_path / "results" / "resources.csv"
    bundle_path = tmp_path / "results" / "result-bundle.json"
    output_path = tmp_path / "results" / "analysis.json"
    publish_materialized_results(
        materialized,
        project_root=tmp_path,
        bindings=bindings,
        raw_outcomes_path=raw_path,
        result_bundle_path=bundle_path,
        terminal_manifest_path=terminal_path,
        ledger_path=ledger_path,
        metrics_path=metrics_path,
        resources_path=resources_path,
    )
    base_command = [
        sys.executable,
        str(_SCRIPT_PATH),
        "--result-bundle",
        str(bundle_path),
        "--raw-outcomes",
        str(raw_path),
        "--ledger",
        str(ledger_path),
        "--metrics",
        str(metrics_path),
        "--protocol",
        str(config_path),
        "--expected-design",
        str(design_path),
        "--terminal-manifest",
        str(terminal_path),
        "--resources",
        str(resources_path),
        "--seal-manifest",
        str(seal_path),
        "--protocol-document",
        str(protocol_path),
        "--project-root",
        str(tmp_path),
        "--output",
        str(output_path),
    ]
    completed = subprocess.run(
        base_command,
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert output["analysis_status"] == "not_evaluable"
    assert (
        output["inputs"]["result_bundle"]["sha256"]
        == hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    )
    assert (
        output["inputs"]["environment_snapshot"]["sha256"] == bindings.environment_snapshot_sha256
    )
    assert (
        output["terminal_manifest"]["environment_snapshot_sha256"]
        == bindings.environment_snapshot_sha256
    )
    assert (
        output["analysis_parameters"]["analysis_seed"]
        == protocol["confirmatory_analysis"]["analysis_seed"]
    )
    assert (
        output["analysis_parameters"]["pvalue_replicates"]
        == protocol["confirmatory_analysis"]["pvalue_replicates"]
    )

    bad_seed = subprocess.run(
        [*base_command, "--analysis-seed", "8"],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_seed.returncode != 0
    assert "analysis_seed override" in bad_seed.stderr
    bad_permutations = subprocess.run(
        [*base_command, "--pvalue-replicates", "101"],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_permutations.returncode != 0
    assert "pvalue_replicates assertion" in bad_permutations.stderr

    repeated = subprocess.run(
        base_command,
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert repeated.returncode != 0
    assert "formal analysis output is immutable" in repeated.stderr

    tampered_payload = metrics_path.read_bytes() + b"\n"
    metrics_path.write_bytes(tampered_payload)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["artifacts"]["metrics"] = {
        "sha256": hashlib.sha256(tampered_payload).hexdigest(),
        "size_bytes": len(tampered_payload),
    }
    bundle.pop("bundle_manifest_sha256")
    bundle["bundle_manifest_sha256"] = canonical_config_hash(bundle)
    bundle_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    tampered_output = tmp_path / "results" / "tampered-analysis.json"
    tampered_command = [*base_command[:-1], str(tampered_output)]
    tampered = subprocess.run(
        tampered_command,
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert tampered.returncode != 0
    assert "independent raw-outcome rematerialization" in tampered.stderr
    assert not tampered_output.exists()


def test_analysis_output_exclusive_publish_cleans_up_after_link_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "results" / "analysis.json"

    def fail_link(source: Path, target: Path) -> None:
        del source, target
        raise OSError("injected analysis publication failure")

    monkeypatch.setattr(_ANALYSIS.os, "link", fail_link)
    with pytest.raises(OSError, match="injected analysis publication failure"):
        _ANALYSIS._publish_analysis_output(
            output,
            b'{"status":"fixture"}\n',
            project_root=tmp_path.resolve(),
        )
    assert not output.exists()
    assert not list(output.parent.glob(".*.tmp"))


def test_complete_analysis_reports_interaction_holm_and_condition_harm_gates() -> None:
    protocol = _protocol()
    manifest = _manifest()
    design = validate_expected_design(manifest, protocol)
    terminal = _validated_terminal(manifest, design, protocol)
    provenance = {
        "metrics": {"filename": "volume_metrics.csv", "sha256": "a" * 64},
        "protocol": {"filename": "protocol.yaml", "sha256": "b" * 64},
        "expected_design": {"filename": "expected.json", "sha256": "c" * 64},
    }
    output = run_analysis(
        _metrics(manifest),
        protocol,
        design,
        terminal,
        resources=_resources(manifest),
        seal_binding=_seal_binding(),
        provenance=provenance,
    )
    assert output["analysis_version"] == "3.0.0"
    assert output["analysis_status"] == "pass"
    assert output["inputs"] == provenance
    assert output["analysis_parameters"]["analysis_seed"] == 7
    assert output["analysis_parameters"]["pvalue_replicates"] == 100
    assert output["analysis_parameters"]["sign_flip_sensitivity_replicates"] == 100
    assert output["independence"]["patient_disjoint_limitation"] is True
    assert output["independence"]["patient_level_claim_permitted"] is False
    assert "cannot support a patient-level claim" in output["independence"]["limitation"]
    assert output["gates"]["minimum_improvement_vs_B5"]["protocol_default_status"] == "pass"
    assert output["gates"]["minimum_improvement_vs_B5"]["holm_adjusted_p_value"] < 0.05
    assert output["gates"]["benefit_vs_B4"]["status"] == "pass"
    assert output["gates"]["factorial_interaction"]["status"] == "pass"
    assert output["gates"]["C0_no_harm_vs_B5"]["status"] == "pass"
    harm = output["gates"]["degradation_fraction"]
    assert set(harm["by_condition"]) == {"C1", "C2", "C3"}
    assert harm["primary_composite"]["protocol_default_status"] == "pass"
    assert harm["primary_composite"]["observed_point_rule_status"] == "pass"
    assert harm["primary_composite"]["conservative_ci_rule_status"] == "pass"
    assert (
        harm["primary_composite"]["protocol_default_rule"]
        == "upper_confidence_bound_fraction <= maximum_fraction"
    )
    assert harm["protocol_default_status"] == "pass"
    interaction = output["results"]["factorial_log_nmse_interaction"]["composite"]
    assert interaction["volume_studentized_wild_bootstrap_p_value_after_seed_averaging"] > 0.0
    assert interaction["sensitivity_volume_sign_flip_p_value_after_seed_averaging"] > 0.0
    assert interaction["holm_adjusted_p_value"] < 0.05
    assert "fixed prespecified training checkpoints" in interaction["p_value_limitation"]
    assert (
        output["analysis_parameters"]["bootstrap_scheme"]
        == "volume-only resampling after averaging fixed prespecified training seeds"
    )
    assert (
        output["analysis_parameters"]["training_seed_role"]
        == "fixed_prespecified_algorithmic_replicates"
    )
    assert output["independence"]["bootstrap_clusters"] == ["acquisition_volume"]
    secondary = output["results"]["secondary_comparisons"]["B5_vs_B3"]
    assert secondary["protocol_explicit"] is True
    assert secondary["multiplicity_family_member"] is False
    assert secondary["claim_gate"] is False
    assert secondary["composite"]["n_training_seeds"] == 3
    assert output["analysis_parameters"]["multiplicity_family"] == [
        "P_vs_B5",
        "P_vs_B4",
        "factorial_interaction",
    ]
    serialized = json.dumps(output, allow_nan=False)
    assert "E:\\" not in serialized


def test_material_harm_gate_fails_one_condition_independently() -> None:
    protocol = _protocol()
    manifest = _manifest()
    design = validate_expected_design(manifest, protocol)
    terminal = _validated_terminal(manifest, design, protocol)
    metrics = _metrics(manifest)
    damaged = (metrics["method"] == "P") & (metrics["condition_id"] == "C2")
    metrics.loc[damaged, "nmse"] = 0.06
    output = run_analysis(
        metrics,
        protocol,
        design,
        terminal,
        resources=_resources(manifest),
        seal_binding=_seal_binding(),
        provenance={},
    )
    harm = output["gates"]["degradation_fraction"]
    assert harm["primary_composite"]["relative_nmse_degradation_threshold"] == 0.10
    assert harm["by_condition"]["C1"]["protocol_default_status"] == "pass"
    assert harm["by_condition"]["C2"]["protocol_default_status"] == "fail"
    assert harm["by_condition"]["C3"]["protocol_default_status"] == "pass"
    assert harm["protocol_default_status"] == "fail"
    assert output["analysis_status"] == "fail"


def test_material_harm_claim_gate_uses_cluster_bootstrap_upper_bound() -> None:
    protocol = _protocol()
    manifest = _manifest()
    design = validate_expected_design(manifest, protocol)
    terminal = _validated_terminal(manifest, design, protocol)
    metrics = _metrics(manifest)
    damaged = (
        (metrics["method"] == "P")
        & (metrics["condition_id"] == "C2")
        & (metrics["volume_id"] == "pseudovol-001")
        & (metrics["training_seed"] == 11)
    )
    metrics.loc[damaged, "nmse"] = 0.06
    output = run_analysis(
        metrics,
        protocol,
        design,
        terminal,
        resources=_resources(manifest),
        seal_binding=_seal_binding(),
        provenance={},
    )
    c2 = output["gates"]["degradation_fraction"]["by_condition"]["C2"]
    assert c2["observed_fraction"] < c2["maximum_fraction"]
    assert c2["observed_point_rule_status"] == "pass"
    assert c2["upper_confidence_bound_fraction"] > c2["maximum_fraction"]
    assert c2["conservative_ci_rule_status"] == "fail"
    assert c2["protocol_default_status"] == "fail"
    assert output["analysis_status"] == "fail"


def test_analysis_rejects_legacy_negative_adaptation_protocol_names() -> None:
    protocol = _protocol()
    legacy = deepcopy(protocol)
    failures = legacy["failure_gates"]
    failures["negative_adaptation_threshold"] = failures.pop(
        "material_harm_relative_nmse_threshold"
    )
    manifest = _manifest()
    with pytest.raises(ValueError, match="legacy harm fields"):
        validate_expected_design(manifest, legacy)
