"""Tests for the sealed benchmark-to-analysis result bridge."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
import torch
from calibration_fixture import (
    add_inference_calibration_policy,
    write_inference_calibration_fixture,
)

import safetta_mri.results as results_module
from safetta_mri.benchmark import build_slice_role_manifest
from safetta_mri.environment import capture_environment_snapshot
from safetta_mri.evidence import (
    build_sensitivity_development_ledger,
    build_sensitivity_validation_manifest,
    render_json_artifact,
)
from safetta_mri.implementation import create_implementation_manifest
from safetta_mri.masks import generate_cartesian_mask
from safetta_mri.provenance import (
    canonical_config_hash,
    hash_artifact,
    load_config_file,
    seal_protocol,
    validate_run_record,
)
from safetta_mri.results import (
    benchmark_conditions_from_verified_seal,
    benchmark_protocol_from_verified_seal,
    load_raw_outcomes_jsonl,
    materialize_results,
    publish_materialized_results,
    validate_raw_outcome_record,
    validate_result_bundle_manifest,
    verify_materialized_result_bundle,
    verify_result_bindings,
)
from safetta_mri.splits import split_cartesian_mask


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _governance_v2(*, grouping_key_verified: bool = False) -> dict[str, object]:
    manifest: dict[str, object] = {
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
        "grouping_key_verified": grouping_key_verified,
    }
    manifest["manifest_sha256"] = canonical_config_hash(manifest)
    return manifest


def _context(
    tmp_path: Path,
    *,
    planned_condition_ids: tuple[str, ...] = ("C0", "C1", "C2", "C3"),
    planned_mask_seeds: tuple[int, ...] = (29,),
    planned_training_seeds: tuple[int, ...] = (17, 18, 19),
    sealed_test_volume_ids: tuple[str, ...] = ("vol-001",),
    grouping_key_verified: bool = False,
    patient_disjoint_verified: bool = False,
    align_protocol_axes: bool = False,
):
    evidence = tmp_path / "evidence"
    configs = tmp_path / "configs"
    protocol_dir = tmp_path / "protocol"
    evidence.mkdir()
    configs.mkdir()
    protocol_dir.mkdir()
    (tmp_path / "src" / "safetta_mri").mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "schemas").mkdir()
    (tmp_path / "src" / "safetta_mri" / "fixture.py").write_text(
        '"""Formal implementation fixture."""\n', encoding="utf-8"
    )
    (tmp_path / "scripts" / "fixture.py").write_text(
        '"""Formal script fixture."""\n', encoding="utf-8"
    )
    _write_json(tmp_path / "schemas" / "fixture.json", {"type": "object"})
    (configs / "fixture.yaml").write_text("fixture: true\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "fixture"\nversion = "0.0.0"\n', encoding="utf-8"
    )
    (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    protocol_document = protocol_dir / "experiment.md"
    protocol_document.write_text("# Sealed test protocol\n", encoding="utf-8")

    source_config = configs / "source.json"
    _write_json(
        source_config,
        {
            "schema_version": 1,
            "model": {
                "architecture_id": "compact_conditioned_unrolled_sense_v1",
                "cascades": 6,
                "latent_dim": 32,
                "hidden_channels": 24,
                "bottleneck_channels": 32,
                "operator_encoder_hidden_channels": 24,
                "operator_encoder_kernel_size": 5,
                "film_strength": 0.1,
                "base_dc_step": 0.1,
                "minimum_dc_step": 0.0001,
                "maximum_dc_step": 1.0,
                "dc_modulation_bound": 0.5,
            },
            "source_operators": {
                "family": "variable_density_random",
                "conditions": [{"effective_acceleration": 4, "acs_fraction": 0.08}],
            },
            "training": {
                "augmentation_probability": 0.5,
                "augmentation_removal_fraction": 0.2,
            },
        },
    )
    source_hash = canonical_config_hash(load_config_file(source_config))

    implementation = evidence / "implementation.json"
    slice_manifest = build_slice_role_manifest({"vol-001": 3}, requested=1, edge_fraction=0.0)
    slice_path = evidence / "slice-roles.json"
    _write_json(slice_path, slice_manifest)
    slice_artifact_hash = hash_artifact(slice_path)
    role_hash = slice_manifest["volumes"][0]["slice_role_sha256"]
    planned = {
        "schema_version": 3,
        "design_id": "design-v1",
        "slice_role_manifest_sha256": slice_artifact_hash,
        "volume_ids": ["vol-001"],
        "condition_ids": list(planned_condition_ids),
        "mask_seeds": list(planned_mask_seeds),
        "training_seeds": list(planned_training_seeds),
        "method_ids": ["B3", "B4", "B5", "P"],
        "cells": [
            {
                "volume_id": "vol-001",
                "condition_id": condition,
                "mask_seed": mask_seed,
                "training_seed": training_seed,
                "method": method,
                "slice_role_sha256": role_hash,
            }
            for condition in planned_condition_ids
            for mask_seed in planned_mask_seeds
            for training_seed in planned_training_seeds
            for method in ("B3", "B4", "B5", "P")
        ],
    }
    planned_path = evidence / "planned-design.json"
    _write_json(planned_path, planned)

    _write_json(
        evidence / "data_governance_attestation.json",
        _governance_v2(grouping_key_verified=grouping_key_verified),
    )
    source_split = {
        "schema_version": 1,
        "purpose": "source_train_dev_only",
        "grouping_unit": "acquisition_volume",
        "seed": "fixture-source-split-v1",
        "assignments": [
            {"volume_id": "source-dev-1", "role": "dev"},
            {"volume_id": "source-train-1", "role": "train"},
        ],
    }
    split_payload = {
        "schema_version": 1,
        "purpose": "formal_volume_roles_v1",
        "dataset_id": "fixture-dataset",
        "grouping_unit": "acquisition_volume",
        "volume_id_derivation": "hmac_sha256_v1",
        "patient_disjoint_verified": patient_disjoint_verified,
        "source_split": source_split,
        "tta_development_volume_ids": ["tta-dev-1"],
        "sealed_test_volume_ids": list(sealed_test_volume_ids),
    }
    split_path = evidence / "data_split_manifest.json"
    _write_json(
        split_path,
        {**split_payload, "manifest_sha256": canonical_config_hash(split_payload)},
    )
    split_hash = canonical_config_hash(source_split)

    def checkpoint(
        *,
        seed: int,
        initializer_kind: str,
        methods: list[str],
        architecture_signature: str,
        artifact_hash: str,
        state_hash: str,
    ) -> dict[str, object]:
        identity = {
            "schema": "source-checkpoint-group-v1",
            "config_hash": source_hash,
            "split_manifest_hash": split_hash,
            "seed": seed,
            "initializer_kind": initializer_kind,
            "model_architecture_id": "compact_conditioned_unrolled_sense_v1",
            "model_architecture_signature": architecture_signature,
            "training_objective_version": "reconstruction_rss_magnitude_l1_v1",
            "mask_generator_version": "retrospective-cartesian-v1",
            "sensitivity_estimator_id": "engineering-acs-zero-fill-rss-v1",
        }
        return {
            **{key: value for key, value in identity.items() if key != "schema"},
            "methods": methods,
            "backbone_architecture_signature": "c" * 64,
            "checkpoint_group_id": f"srcgrp-{canonical_config_hash(identity)}",
            "epoch": 2,
            "step": 10,
            "selection_metric": "development_magnitude_l1",
            "selection_direction": "minimize",
            "selection_value": 0.1,
            "checkpoint_artifact_sha256": artifact_hash,
            "checkpoint_state_sha256": state_hash,
        }

    checkpoint_path = evidence / "checkpoints.json"
    _write_json(
        checkpoint_path,
        {
            "schema_version": 2,
            "source_training_config_semantic_sha256": source_hash,
            "checkpoints": [
                checkpoint(
                    seed=seed,
                    initializer_kind=initializer_kind,
                    methods=methods,
                    architecture_signature=architecture_signature,
                    artifact_hash=hashlib.sha256(
                        f"artifact:{seed}:{initializer_kind}".encode()
                    ).hexdigest(),
                    state_hash=hashlib.sha256(
                        f"state:{seed}:{initializer_kind}".encode()
                    ).hexdigest(),
                )
                for seed in (planned_training_seeds if align_protocol_axes else (17, 18, 19))
                for initializer_kind, methods, architecture_signature in (
                    ("fixed_descriptor_encoder", ["B3", "B4"], "a" * 64),
                    ("spatial_encoder", ["B5", "P"], "b" * 64),
                )
            ],
        },
    )
    config_path = configs / "protocol.json"
    requirements = {
        "data_governance_attestation": "evidence/data_governance_attestation.json",
        "data_split_manifest": "evidence/data_split_manifest.json",
        "environment_snapshot": "evidence/environment_snapshot.json",
        "expected_design_manifest": "evidence/planned-design.json",
        "implementation_manifest": "evidence/implementation.json",
        "sensitivity_development_ledger": "evidence/sensitivity-development-ledger.json",
        "sensitivity_validation": "evidence/sensitivity.json",
        "slice_role_manifest": "evidence/slice-roles.json",
        "source_checkpoint_manifest": "evidence/checkpoints.json",
        "source_training_config": "configs/source.json",
    }
    config = {
        "schema_version": 1,
        "study_id": "safetta_mri_v1",
        "status": "sealed",
        "sealed_test_locked": True,
        "seal_requirements": requirements,
        "model": {
            "backbone": "compact_conditioned_unrolled_sense_v1",
            "cascades": 6,
            "latent_dim": 32,
            "hidden_channels": 24,
            "bottleneck_channels": 32,
            "operator_encoder_hidden_channels": 24,
            "operator_encoder_kernel_size": 5,
            "film_strength": 0.1,
            "base_dc_step": 0.1,
            "minimum_dc_step": 0.0001,
            "maximum_dc_step": 1.0,
            "dc_modulation_bound": 0.5,
            "sensitivity_estimator_candidate": "engineering-acs-zero-fill-rss-v1",
        },
        "data": {
            "primary_candidate": "fixture-dataset",
            "minimum_disjoint_unit": "acquisition_volume",
            "patient_disjointness": "unverified_without_authorized_grouping_key",
        },
        "identifiers": {"volume_id_derivation": "hmac_sha256_v1"},
        "preprocessing": {
            "normalization_measurements": "theta_only",
            "normalization_unit": "slice_within_acquisition_volume",
            "normalization_statistic": "complex_magnitude_rms",
        },
        "randomness": {
            "training_seeds": list(planned_training_seeds if align_protocol_axes else (17, 18, 19)),
            "evaluation_mask_seeds": list(planned_mask_seeds if align_protocol_axes else (29,)),
        },
        "retrospective_sampling": {
            "generator_version": "retrospective-cartesian-v1",
            "applies_to": ["source", "development", "test"],
        },
        "source_operators": {
            "family": "variable_density_random",
            "conditions": [{"effective_acceleration": 4, "acs_fraction": 0.08}],
        },
        "source_training": {
            "isolated_config": "configs/source.json",
            "isolated_config_semantic_sha256": source_hash,
            "objective": "reconstruction_rss_magnitude_l1_v1",
            "split_robust_augmentation": {
                "probability": 0.5,
                "non_acs_removal_fraction": 0.2,
            },
        },
        "test_operators": [
            {
                "id": "C0",
                "role": "id_safety",
                "family": "variable_density_random",
                "effective_acceleration": 4,
                "acs_fraction": 0.08,
            },
            {
                "id": "C1",
                "role": "acceleration_and_calibration_shift",
                "family": "variable_density_random",
                "effective_acceleration": 8,
                "acs_fraction": 0.04,
            },
            {
                "id": "C2",
                "role": "family_shift",
                "family": "jittered_equispaced",
                "effective_acceleration": 4,
                "acs_fraction": 0.08,
            },
            {
                "id": "C3",
                "role": "compound_operator_shift",
                "family": "jittered_equispaced",
                "effective_acceleration": 8,
                "acs_fraction": 0.04,
            },
        ],
        "measurement_split": {
            "outer_ratios": {"theta": 0.7, "lambda_opt": 0.2, "gamma_guard": 0.1},
            "stratify_by": "normalized_abs_ky",
            "frequency_bands": 4,
            "acs_destination": "theta",
            "minimum_lambda_lines": 4,
            "minimum_gamma_lines": 2,
            "seed_fields": ["volume_id", "condition_id", "mask_seed"],
        },
        "adaptation": {
            "slices_per_volume": 1,
            "slice_selector": "central_equispaced_position_v1",
            "adaptation_edge_fraction": 0.0,
            "short_volume_policy": "use_all_eligible",
            "optimizer": "adam",
            "learning_rate": 0.01,
            "latent_l2": 0.001,
            "max_steps": 20,
            "gradient_clip_norm": 1.0,
            "guard_check_every": 2,
            "guard_patience_checks": 3,
            "minimum_relative_guard_improvement": 0.001,
            "checkpoints_include_unadapted": True,
            "checkpoint_rule": "strict_global_guard_minimum",
            "patience_rule": "consecutive_checks_without_new_global_minimum",
            "acceptance_rule": "best_adapted_vs_unadapted_baseline_margin",
            "rollback_if_guard_not_improved": True,
            "epsilon": 1e-8,
        },
        "factorial_methods": [
            {"id": "B3", "operator_initializer": "fixed_descriptor_encoder", "tta": False},
            {"id": "B4", "operator_initializer": "fixed_descriptor_encoder", "tta": True},
            {"id": "B5", "operator_initializer": "spatial_encoder", "tta": False},
            {"id": "P", "operator_initializer": "spatial_encoder", "tta": True},
        ],
        "confirmatory_analysis": {
            "analysis_unit": "acquisition_volume",
            "patient_disjointness": "unverified_without_authorized_grouping_key",
            "primary_conditions": ["C1", "C2", "C3"],
            "comparisons": [
                {"method": "P", "reference": "B5"},
                {"method": "P", "reference": "B4"},
            ],
            "secondary_comparisons": [{"method": "B5", "reference": "B3"}],
            "interaction": {
                "id": "factorial_interaction",
                "formula": "(P-B5)-(B4-B3)",
                "scale": "log_nmse",
                "beneficial_direction": "negative",
            },
            "multiplicity": "holm",
            "multiplicity_family": ["P_vs_B5", "P_vs_B4", "factorial_interaction"],
            "analysis_seed": 7,
            "pvalue_replicates": 100,
            "sign_flip_sensitivity_replicates": 100,
            "sign_flip_role": "symmetry_dependent_sensitivity_only",
            "bootstrap": "fixed_seed_volume_only_after_seed_averaging",
            "training_seed_role": "fixed_prespecified_algorithmic_replicates",
            "pvalue_method": "studentized_wild_bootstrap",
            "pvalue_sidedness": "two_sided",
            "inferential_population": (
                "acquisition_volume_population_conditional_on_fixed_training_checkpoints"
            ),
            "family_wise_alpha": 0.05,
            "confidence_level": 0.95,
        },
        "failure_gates": {
            "planned_adaptation_failure_action": "deploy_matching_frozen_reconstruction",
            "completed_fallback_analysis": "intention_to_deploy_include_and_report",
            "missing_deployed_output_policy": "not_evaluable",
            "maximum_material_harm_rate": 0.10,
            "material_harm_relative_nmse_threshold": 0.10,
            "material_harm_unit": "volume_training_seed_cell",
            "material_harm_scope": ["C1", "C2", "C3", "primary_composite"],
            "material_harm_gate_applies_separately_by_condition": True,
            "material_harm_claim_rule": "upper_confidence_bound_fraction_le_maximum",
        },
    }
    add_inference_calibration_policy(config)
    _write_json(config_path, config)
    create_implementation_manifest(project_root=tmp_path, output_path=implementation)
    implementation_hash = hash_artifact(implementation)
    capture_environment_snapshot(
        uv_lock_path=tmp_path / "uv.lock",
        implementation_manifest_path=implementation,
        protocol_config_path=config_path,
        output=evidence / "environment_snapshot.json",
        captured_at=datetime(2026, 8, 18, tzinfo=UTC),
    )
    config_hash = canonical_config_hash(config)
    split = load_config_file(split_path)
    assert isinstance(split, dict)
    split_artifact_hash = hash_artifact(split_path)
    ledger = build_sensitivity_development_ledger(
        {
            "schema_version": 1,
            "purpose": "sensitivity_development_observations_v1",
            "run_id": "fixture-sensitivity-dev-v1",
            "instrumentation_id": "fixture-complete-access-audit-v1",
            "evaluator_id": "fixture-evaluator",
            "recorded_at_utc": "2026-08-18T02:00:00+00:00",
            "estimator_id": "engineering-acs-zero-fill-rss-v1",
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
        data_split_manifest_sha256=split_artifact_hash,
        data_split_manifest=split,
    )
    ledger_path = evidence / "sensitivity-development-ledger.json"
    ledger_path.write_bytes(render_json_artifact(ledger))
    sensitivity = build_sensitivity_validation_manifest(
        protocol_config_sha256=config_hash,
        implementation_manifest_sha256=implementation_hash,
        data_split_manifest_sha256=split_artifact_hash,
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
        expected_estimator_id="engineering-acs-zero-fill-rss-v1",
    )
    (evidence / "sensitivity.json").write_bytes(render_json_artifact(sensitivity))
    write_inference_calibration_fixture(
        project_root=tmp_path,
        protocol_config_path=config_path,
        expected_design_path=planned_path,
        implementation_manifest_path=implementation,
    )
    seal_path = evidence / "seal.json"
    seal_protocol(
        protocol_path=protocol_document,
        config_path=config_path,
        output_path=seal_path,
        project_root=tmp_path,
        created_at=datetime(2026, 8, 18, tzinfo=UTC),
    )
    bindings = verify_result_bindings(
        project_root=tmp_path,
        seal_manifest_path=seal_path,
        planned_design_path=planned_path,
    )
    assert bindings.inference_calibration["decision"] == "accepted"
    assert bindings.inference_calibration_sha256 == hash_artifact(
        evidence / "inference-calibration.json"
    )
    return bindings, slice_manifest


def _metric(volume: str, role_hash: str, *, n_slices: int, nmse: float) -> dict[str, object]:
    return {
        "volume_id": volume,
        "n_slices": n_slices,
        "data_range": 2.0,
        "nmse": nmse,
        "ssim": 0.8,
        "missing_k_nmse": nmse * 1.2,
        "unit": "volume",
        "slice_role_sha256": role_hash,
        "psnr_db": 25.0,
        "psnr_is_positive_infinity": False,
        "nmse_is_zero": False,
    }


def _stable_acquisition_seed(base_seed: int, *identity: str) -> int:
    payload = json.dumps([base_seed, *identity], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63)


def _tensor_hash(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("ascii"))
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _acquisition_audit(bindings, *, condition_id: str, mask_seed: int) -> dict[str, object]:
    condition = next(
        item for item in bindings.execution_config["test_operators"] if item["id"] == condition_id
    )
    realized = _stable_acquisition_seed(
        mask_seed, "formal-acquisition-mask-v1", "vol-001", condition_id
    )
    mask, metadata = generate_cartesian_mask(
        256,
        condition["effective_acceleration"],
        condition["acs_fraction"],
        realized,
        family=condition["family"],
    )
    split_config = bindings.execution_config["measurement_split"]
    ratios = split_config["outer_ratios"]
    split = split_cartesian_mask(
        mask.numpy(),
        volume_id="vol-001",
        condition_id=condition_id,
        mask_seed=mask_seed,
        acs_width=metadata.acs_count,
        fractions=(ratios["theta"], ratios["lambda_opt"], ratios["gamma_guard"]),
        n_frequency_bands=split_config["frequency_bands"],
        min_lambda_lines=split_config["minimum_lambda_lines"],
        min_gamma_lines=split_config["minimum_gamma_lines"],
    )
    theta = torch.from_numpy(split.theta.copy())
    lambda_mask = torch.from_numpy(split.lambda_opt.copy())
    gamma = torch.from_numpy(split.gamma_guard.copy())
    partition_hash = canonical_config_hash(
        {
            "theta_sha256": _tensor_hash(theta),
            "lambda_sha256": _tensor_hash(lambda_mask),
            "gamma_sha256": _tensor_hash(gamma),
            "split_seed": split.seed,
        }
    )
    return {
        "realized_mask_seed": realized,
        "split_seed": split.seed,
        "acquisition_mask_sha256": _tensor_hash(mask),
        "partition_sha256": partition_hash,
        "mask_metadata": metadata.as_dict(),
        "split_counts": {
            "theta": int(split.theta.sum()),
            "lambda_opt": int(split.lambda_opt.sum()),
            "gamma_guard": int(split.gamma_guard.sum()),
        },
    }


def _outcome(
    method: str,
    bindings,
    slice_manifest,
    *,
    condition_id: str = "C1",
    mask_seed: int = 29,
    training_seed: int = 17,
) -> dict[str, object]:
    key = {
        "volume_id": "vol-001",
        "condition_id": condition_id,
        "mask_seed": mask_seed,
        "training_seed": training_seed,
        "method": method,
    }
    role = slice_manifest["volumes"][0]
    adapted = method in {"B4", "P"}
    checkpoint = next(
        item
        for item in bindings.source_checkpoints
        if item["seed"] == training_seed and method in item["methods"]
    )
    peak = 120 if adapted else 100
    return {
        "schema_version": 1,
        "run_id": canonical_config_hash(key),
        "expected_design_key": key,
        **key,
        "config_sha256": bindings.protocol_config_sha256,
        "protocol_sha256": bindings.protocol_document_sha256,
        "implementation_sha256": bindings.implementation_manifest_sha256,
        "environment_snapshot_sha256": bindings.environment_snapshot_sha256,
        "execution_scope": "sealed_formal",
        "seal_sha256": bindings.seal_manifest_sha256,
        "checkpoint_artifact_sha256": checkpoint["checkpoint_artifact_sha256"],
        "checkpoint_state_sha256": checkpoint["checkpoint_state_sha256"],
        "sensitivity_estimator_id": "engineering-acs-zero-fill-rss-v1",
        "normalization_unit": "slice_within_acquisition_volume",
        "sensitivity_validation_sha256": bindings.sensitivity_validation_sha256,
        "sensitivity_formal_use_approved": True,
        "target_access_phase": "offline_evaluation_only",
        "adaptation_target_access": False,
        "model_selection_target_access": False,
        "full_measurement_final_pass": True,
        "memory_scope": "end_to_end_method_peak_gpu_allocated_bytes",
        "residual_initialization": "zero_per_volume",
        "residual_initial_norm": 0.0 if adapted else None,
        **_acquisition_audit(bindings, condition_id=condition_id, mask_seed=mask_seed),
        "slice_selector_version": role["selector_version"],
        "adaptation_indices": role["adaptation_indices"],
        "non_adaptation_indices": role["non_adaptation_indices"],
        "primary_evaluation_indices": role["primary_evaluation_indices"],
        "adaptation_slice_count": 1,
        "non_adaptation_slice_count": 2,
        "short_volume_used_all_eligible": False,
        "slice_role_sha256": role["slice_role_sha256"],
        "status": "completed",
        "fallback_used": False,
        "fallback_description": None,
        "failure_code": None,
        "failure_stage": None,
        "failure_reason": None,
        "metrics": _metric("vol-001", role["slice_role_sha256"], n_slices=3, nmse=0.04),
        "adaptation_subset_metrics": _metric(
            "vol-001", role["slice_role_sha256"], n_slices=1, nmse=0.05
        ),
        "non_adaptation_subset_metrics": _metric(
            "vol-001", role["slice_role_sha256"], n_slices=2, nmse=0.035
        ),
        "adaptation_seconds": 0.2 if adapted else None,
        "frozen_inference_seconds": None if adapted else 0.1,
        "final_inference_seconds": 0.12 if adapted else 0.1,
        "peak_memory_bytes": peak,
        "peak_memory_numerator_bytes": peak,
        "frozen_peak_memory_bytes_denominator": 100,
        "peak_memory_ratio_vs_frozen": peak / 100,
        "selected_latent_sha256": "7" * 64,
        "n_reconstructed_slices": 3,
        "guard_audit": {"selected_step": 1} if adapted else None,
        "guard_rolled_back": False,
        "guard_selected_baseline": False,
        "deployment_source_method": method,
    }


def _outcomes(bindings, roles) -> list[dict[str, object]]:
    return [
        _outcome(
            str(cell["method"]),
            bindings,
            roles,
            condition_id=str(cell["condition_id"]),
            mask_seed=int(cell["mask_seed"]),
            training_seed=int(cell["training_seed"]),
        )
        for cell in bindings.planned_cells
    ]


def test_roundtrip_materializes_path_free_terminal_ledger_and_csvs(tmp_path: Path) -> None:
    bindings, roles = _context(tmp_path)
    outcomes = _outcomes(bindings, roles)
    raw_path = tmp_path / "raw.jsonl"
    raw_path.write_bytes(b"".join(json.dumps(item).encode() + b"\n" for item in outcomes))
    results = materialize_results(
        outcomes,
        bindings=bindings,
        materialized_at=datetime(2026, 8, 18, 1, 2, tzinfo=UTC),
    )
    assert len(results.ledger_records) == len(results.metric_rows) == 48
    assert len(results.resource_rows) == 48
    assert results.terminal_manifest["analysis_unit"] == "acquisition_volume"
    assert results.terminal_manifest["patient_disjoint_limitation"] is True
    assert (
        results.terminal_manifest["environment_snapshot_sha256"]
        == bindings.environment_snapshot_sha256
    )
    assert (
        results.terminal_manifest["inference_calibration_sha256"]
        == bindings.inference_calibration_sha256
    )
    assert all(
        row["endpoint_slice_scope"] == "full_volume_all_slices" for row in results.metric_rows
    )
    assert all(
        record["outcome"] == outcome
        for record, outcome in zip(results.ledger_records, outcomes, strict=True)
    )
    for record in results.ledger_records:
        assert (
            record["binding"]["environment_snapshot_sha256"] == bindings.environment_snapshot_sha256
        )
        validate_run_record(record)

    analysis_path = Path(__file__).parents[1] / "scripts" / "analyze_results.py"
    specification = importlib.util.spec_from_file_location(
        "safetta_analyze_results_bridge_test", analysis_path
    )
    assert specification is not None and specification.loader is not None
    analysis = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = analysis
    specification.loader.exec_module(analysis)
    protocol_config = load_config_file(tmp_path / "configs" / "protocol.json")
    planned_manifest = load_config_file(tmp_path / "evidence" / "planned-design.json")
    validated_design = analysis.validate_expected_design(planned_manifest, protocol_config)
    validated_terminal = analysis.validate_terminal_manifest(
        results.terminal_manifest,
        validated_design,
        protocol_config,
        planned_design_sha256=bindings.planned_design_sha256,
    )
    assert validated_terminal["patient_disjoint_limitation"] is True

    output = tmp_path / "formal"
    bundle = publish_materialized_results(
        results,
        project_root=tmp_path,
        bindings=bindings,
        raw_outcomes_path=raw_path,
        result_bundle_path=output / "result-bundle.json",
        terminal_manifest_path=output / "terminal.json",
        ledger_path=output / "runs.jsonl",
        metrics_path=output / "metrics.csv",
        resources_path=output / "resources.csv",
    )
    assert bundle["verified_context_sha256"] == bindings.verified_context_sha256
    assert bundle["environment_snapshot_sha256"] == bindings.environment_snapshot_sha256
    assert bundle["inference_calibration_sha256"] == bindings.inference_calibration_sha256
    assert set(bundle["artifacts"]) == {
        "raw_outcomes",
        "terminal_manifest",
        "ledger",
        "metrics",
        "resources",
    }
    verified_bundle = verify_materialized_result_bundle(
        project_root=tmp_path,
        bindings=bindings,
        result_bundle_path=output / "result-bundle.json",
        raw_outcomes_path=raw_path,
        terminal_manifest_path=output / "terminal.json",
        ledger_path=output / "runs.jsonl",
        metrics_path=output / "metrics.csv",
        resources_path=output / "resources.csv",
    )
    assert verified_bundle == bundle
    changed_context = deepcopy(bundle)
    changed_context["verified_context_sha256"] = "f" * 64
    changed_context.pop("bundle_manifest_sha256")
    changed_context["bundle_manifest_sha256"] = canonical_config_hash(changed_context)
    with pytest.raises(ValueError, match="verified result context"):
        validate_result_bundle_manifest(changed_context, bindings)
    ledger = [json.loads(line) for line in (output / "runs.jsonl").read_text().splitlines()]
    assert ledger == list(results.ledger_records)
    with (output / "resources.csv").open(encoding="utf-8", newline="") as handle:
        resources = list(csv.DictReader(handle))
        assert [row["terminal_status"] for row in resources] == [
            "frozen",
            "adapted",
            "frozen",
            "adapted",
        ] * 12
    with pytest.raises(FileExistsError):
        publish_materialized_results(
            results,
            project_root=tmp_path,
            bindings=bindings,
            raw_outcomes_path=raw_path,
            result_bundle_path=output / "result-bundle-2.json",
            terminal_manifest_path=output / "terminal.json",
            ledger_path=output / "runs-2.jsonl",
            metrics_path=output / "metrics-2.csv",
            resources_path=output / "resources-2.csv",
        )


@pytest.mark.parametrize("tampered_role", ["metrics", "resources"])
def test_bundle_rematerialization_rejects_derived_csv_tamper_even_if_rehashed(
    tmp_path: Path, tampered_role: str
) -> None:
    bindings, roles = _context(tmp_path)
    outcomes = _outcomes(bindings, roles)
    raw_path = tmp_path / "raw.jsonl"
    raw_path.write_bytes(b"".join(json.dumps(item).encode() + b"\n" for item in outcomes))
    results = materialize_results(
        outcomes,
        bindings=bindings,
        materialized_at=datetime(2026, 8, 18, 1, 2, tzinfo=UTC),
    )
    output = tmp_path / "formal"
    paths = {
        "result_bundle": output / "result-bundle.json",
        "terminal_manifest": output / "terminal.json",
        "ledger": output / "runs.jsonl",
        "metrics": output / "metrics.csv",
        "resources": output / "resources.csv",
    }
    publish_materialized_results(
        results,
        project_root=tmp_path,
        bindings=bindings,
        raw_outcomes_path=raw_path,
        result_bundle_path=paths["result_bundle"],
        terminal_manifest_path=paths["terminal_manifest"],
        ledger_path=paths["ledger"],
        metrics_path=paths["metrics"],
        resources_path=paths["resources"],
    )
    artifact_path = paths[tampered_role]
    tampered_payload = artifact_path.read_bytes() + b"\n"
    artifact_path.write_bytes(tampered_payload)
    bundle = json.loads(paths["result_bundle"].read_text(encoding="utf-8"))
    bundle["artifacts"][tampered_role] = {
        "sha256": hashlib.sha256(tampered_payload).hexdigest(),
        "size_bytes": len(tampered_payload),
    }
    bundle.pop("bundle_manifest_sha256")
    bundle["bundle_manifest_sha256"] = canonical_config_hash(bundle)
    paths["result_bundle"].write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="independent raw-outcome rematerialization"):
        verify_materialized_result_bundle(
            project_root=tmp_path,
            bindings=bindings,
            result_bundle_path=paths["result_bundle"],
            raw_outcomes_path=raw_path,
            terminal_manifest_path=paths["terminal_manifest"],
            ledger_path=paths["ledger"],
            metrics_path=paths["metrics"],
            resources_path=paths["resources"],
        )


def test_bundle_publication_rolls_back_every_output_on_partial_link_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bindings, roles = _context(tmp_path)
    outcomes = _outcomes(bindings, roles)
    raw_path = tmp_path / "raw.jsonl"
    raw_path.write_bytes(b"".join(json.dumps(item).encode() + b"\n" for item in outcomes))
    results = materialize_results(
        outcomes,
        bindings=bindings,
        materialized_at=datetime(2026, 8, 18, 1, 2, tzinfo=UTC),
    )
    output = tmp_path / "formal"
    targets = [
        output / "terminal.json",
        output / "runs.jsonl",
        output / "metrics.csv",
        output / "resources.csv",
        output / "result-bundle.json",
    ]
    real_link = os.link
    calls = 0

    def fail_third_link(source: Path, target: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("injected link failure")
        real_link(source, target)

    monkeypatch.setattr(results_module.os, "link", fail_third_link)
    with pytest.raises(OSError, match="injected link failure"):
        publish_materialized_results(
            results,
            project_root=tmp_path,
            bindings=bindings,
            raw_outcomes_path=raw_path,
            result_bundle_path=targets[4],
            terminal_manifest_path=targets[0],
            ledger_path=targets[1],
            metrics_path=targets[2],
            resources_path=targets[3],
        )
    assert not any(path.exists() for path in targets)
    assert not list(output.glob(".*.tmp"))


def test_fallback_is_completed_terminal_and_deploys_exact_frozen_metrics(tmp_path: Path) -> None:
    bindings, roles = _context(tmp_path)
    outcomes = _outcomes(bindings, roles)
    fallback = outcomes[1]
    fallback.update(
        {
            "status": "completed_with_fallback",
            "fallback_used": True,
            "fallback_description": "deployed matching frozen B3 output after B4 failure",
            "failure_code": "out_of_memory",
            "failure_stage": "adaptation",
            "failure_reason": "out_of_memory during adaptation",
            "metrics": deepcopy(outcomes[0]["metrics"]),
            "adaptation_subset_metrics": deepcopy(outcomes[0]["adaptation_subset_metrics"]),
            "non_adaptation_subset_metrics": deepcopy(outcomes[0]["non_adaptation_subset_metrics"]),
            "frozen_inference_seconds": 0.1,
            "final_inference_seconds": 0.1,
            "selected_latent_sha256": outcomes[0]["selected_latent_sha256"],
            "deployment_source_method": "B3",
        }
    )
    results = materialize_results(outcomes, bindings=bindings)
    assert results.terminal_manifest["cells"][1]["status"] == "completed"
    assert results.terminal_manifest["cells"][1]["fallback_used"] is True
    assert results.terminal_manifest["cells"][1]["failure_reason"] is None
    assert results.resource_rows[1]["terminal_status"] == "frozen_fallback"
    assert results.ledger_records[1]["outcome"]["failure_reason"]


def test_failed_cell_is_preserved_and_excluded_from_completed_csv_rows(tmp_path: Path) -> None:
    bindings, roles = _context(tmp_path)
    outcomes = _outcomes(bindings, roles)
    failed = outcomes[-1]
    failed.update(
        {
            "status": "failed",
            "fallback_used": False,
            "failure_code": "out_of_memory",
            "failure_stage": "final_reconstruction",
            "failure_reason": "out_of_memory during final_reconstruction",
            "metrics": None,
            "adaptation_subset_metrics": None,
            "non_adaptation_subset_metrics": None,
            "full_measurement_final_pass": False,
            "final_inference_seconds": None,
            "selected_latent_sha256": None,
            "n_reconstructed_slices": 0,
            "deployment_source_method": None,
        }
    )
    results = materialize_results(outcomes, bindings=bindings)
    assert results.terminal_manifest["cells"][-1]["status"] == "failed"
    assert len(results.metric_rows) == len(results.resource_rows) == 47
    assert results.ledger_records[-1]["status"] == "failed"


def test_duplicate_missing_schema_drift_and_tamper_fail_closed(tmp_path: Path) -> None:
    bindings, roles = _context(tmp_path)
    outcomes = _outcomes(bindings, roles)
    with pytest.raises(ValueError, match="duplicate"):
        materialize_results([*outcomes, outcomes[0]], bindings=bindings)
    with pytest.raises(ValueError, match="exactly cover"):
        materialize_results(outcomes[:-1], bindings=bindings)
    drift = deepcopy(outcomes[0])
    drift["new_field"] = 1
    with pytest.raises(ValueError, match="schema drift"):
        validate_raw_outcome_record(drift)
    missing_environment = deepcopy(outcomes[0])
    del missing_environment["environment_snapshot_sha256"]
    with pytest.raises(ValueError, match="environment_snapshot_sha256"):
        validate_raw_outcome_record(missing_environment)
    changed_environment = deepcopy(outcomes)
    changed_environment[0]["environment_snapshot_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="sealed result context"):
        materialize_results(changed_environment, bindings=bindings)
    tampered = deepcopy(outcomes)
    tampered[0]["config_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="sealed result context"):
        materialize_results(tampered, bindings=bindings)
    tampered_mask = deepcopy(outcomes)
    tampered_mask[0]["realized_mask_seed"] += 1
    with pytest.raises(ValueError, match="realized_mask_seed is not protocol-derived"):
        materialize_results(tampered_mask, bindings=bindings)
    tampered_metadata = deepcopy(outcomes)
    tampered_metadata[0]["mask_metadata"]["actual_sample_count"] += 1
    with pytest.raises(ValueError, match="mask_metadata differs"):
        materialize_results(tampered_metadata, bindings=bindings)
    tampered_partition = deepcopy(outcomes)
    tampered_partition[0]["split_counts"]["theta"] += 1
    with pytest.raises(ValueError, match="split_counts differ"):
        materialize_results(tampered_partition, bindings=bindings)
    tampered_ledger = materialize_results(outcomes, bindings=bindings).ledger_records[0]
    changed = deepcopy(tampered_ledger)
    changed["binding"]["checkpoint_state_sha256"] = "e" * 64
    with pytest.raises(ValueError, match="disagrees"):
        validate_run_record(changed)


@pytest.mark.parametrize(
    ("context_kwargs", "match"),
    [
        ({"planned_condition_ids": ("C1",)}, "condition_ids"),
        ({"planned_mask_seeds": (31,)}, "mask_seeds"),
        ({"planned_training_seeds": (19, 20, 21)}, "training_seeds"),
        ({"sealed_test_volume_ids": ("vol-002",)}, "sealed-test data split IDs"),
    ],
)
def test_binding_rejects_any_planned_axis_or_sealed_test_scope_drift(
    tmp_path: Path, context_kwargs: dict[str, object], match: str
) -> None:
    root = tmp_path / match.replace(" ", "-")
    root.mkdir()
    with pytest.raises(ValueError, match=match):
        _context(root, **context_kwargs)


def test_binding_rejects_live_unsealed_config_and_old_seal_without_calibration(
    tmp_path: Path,
) -> None:
    live_root = tmp_path / "live-unsealed"
    live_root.mkdir()
    _context(live_root)
    config_path = live_root / "configs" / "protocol.json"
    config = load_config_file(config_path)
    assert isinstance(config, dict)
    config["status"] = "preregistration_draft"
    config["sealed_test_locked"] = False
    _write_json(config_path, config)
    with pytest.raises(ValueError, match=r"live protocol config.*status='sealed'"):
        verify_result_bindings(
            project_root=live_root,
            seal_manifest_path=live_root / "evidence" / "seal.json",
            planned_design_path=live_root / "evidence" / "planned-design.json",
        )

    old_root = tmp_path / "old-seal"
    old_root.mkdir()
    _context(old_root)
    seal_path = old_root / "evidence" / "seal.json"
    seal = load_config_file(seal_path)
    assert isinstance(seal, dict) and isinstance(seal["bound_artifacts"], list)
    seal["bound_artifacts"] = [
        record for record in seal["bound_artifacts"] if record["role"] != "inference_calibration"
    ]
    _write_json(seal_path, seal)
    with pytest.raises(ValueError, match=r"missing formal result roles.*inference_calibration"):
        verify_result_bindings(
            project_root=old_root,
            seal_manifest_path=seal_path,
            planned_design_path=old_root / "evidence" / "planned-design.json",
        )

    mismatch_root = tmp_path / "mismatched-role-path"
    mismatch_root.mkdir()
    _context(mismatch_root)
    calibration_path = mismatch_root / "evidence" / "inference-calibration.json"
    copied_path = mismatch_root / "evidence" / "copied-calibration.json"
    copied_path.write_bytes(calibration_path.read_bytes())
    mismatch_seal_path = mismatch_root / "evidence" / "seal.json"
    mismatch_seal = load_config_file(mismatch_seal_path)
    assert isinstance(mismatch_seal, dict) and isinstance(mismatch_seal["bound_artifacts"], list)
    for record in mismatch_seal["bound_artifacts"]:
        if record["role"] == "inference_calibration":
            record["relative_path"] = "evidence/copied-calibration.json"
    _write_json(mismatch_seal_path, mismatch_seal)
    with pytest.raises(ValueError, match="inference_calibration relative path differs"):
        verify_result_bindings(
            project_root=mismatch_root,
            seal_manifest_path=mismatch_seal_path,
            planned_design_path=mismatch_root / "evidence" / "planned-design.json",
        )


def test_binding_recomputes_calibration_semantics_even_for_rewritten_seal(
    tmp_path: Path,
) -> None:
    _context(tmp_path)
    calibration_path = tmp_path / "evidence" / "inference-calibration.json"
    calibration = load_config_file(calibration_path)
    assert isinstance(calibration, dict)
    calibration["seed_superpopulation_claim"] = "permitted"
    calibration_payload = dict(calibration)
    calibration_payload.pop("manifest_sha256")
    calibration["manifest_sha256"] = canonical_config_hash(calibration_payload)
    _write_json(calibration_path, calibration)

    seal_path = tmp_path / "evidence" / "seal.json"
    seal = load_config_file(seal_path)
    assert isinstance(seal, dict) and isinstance(seal["bound_artifacts"], list)
    for record in seal["bound_artifacts"]:
        if record["role"] == "inference_calibration":
            record["artifact_sha256"] = hash_artifact(calibration_path)
    _write_json(seal_path, seal)
    with pytest.raises(ValueError, match="superpopulation claim must remain forbidden"):
        verify_result_bindings(
            project_root=tmp_path,
            seal_manifest_path=seal_path,
            planned_design_path=tmp_path / "evidence" / "planned-design.json",
        )


@pytest.mark.parametrize(
    "context_kwargs",
    [
        {"grouping_key_verified": True},
        {"patient_disjoint_verified": True},
    ],
)
def test_seal_rejects_unsupported_patient_disjoint_claims(
    tmp_path: Path, context_kwargs: dict[str, object]
) -> None:
    root = tmp_path / next(iter(context_kwargs))
    root.mkdir()
    with pytest.raises(ValueError, match="volume-to-patient-cluster mapping"):
        _context(root, **context_kwargs)


def test_perfect_psnr_and_cpu_memory_are_explicit_fail_closed_boundaries(tmp_path: Path) -> None:
    bindings, roles = _context(tmp_path)
    outcomes = _outcomes(bindings, roles)
    metric = outcomes[0]["metrics"]
    metric.update(
        {
            "nmse": 0.0,
            "nmse_is_zero": True,
            "psnr_db": None,
            "psnr_is_positive_infinity": True,
        }
    )
    with pytest.raises(ValueError, match="strictly positive"):
        materialize_results(outcomes, bindings=bindings)
    outcomes = _outcomes(bindings, roles)
    outcomes[0]["peak_memory_bytes"] = None
    outcomes[0]["peak_memory_numerator_bytes"] = None
    with pytest.raises(ValueError, match="CPU/unavailable"):
        materialize_results(outcomes, bindings=bindings)


def test_raw_jsonl_and_verified_protocol_builder_reject_drift(tmp_path: Path) -> None:
    bindings, roles = _context(tmp_path)
    outcomes = _outcomes(bindings, roles)
    raw_path = tmp_path / "raw.jsonl"
    raw_path.write_bytes(b"".join(json.dumps(item).encode() + b"\n" for item in outcomes))
    assert len(load_raw_outcomes_jsonl(raw_path)) == 48
    protocol = benchmark_protocol_from_verified_seal(bindings)
    conditions = benchmark_conditions_from_verified_seal(bindings)
    assert protocol.execution_scope == "sealed_formal"
    assert [condition.condition_id for condition in conditions] == ["C0", "C1", "C2", "C3"]
    changed_config = deepcopy(bindings.execution_config)
    changed_config["adaptation"]["max_steps"] = 99
    changed = replace(bindings, execution_config=changed_config)
    with pytest.raises(ValueError, match="mutated"):
        benchmark_protocol_from_verified_seal(changed)
    # The builder consumes only verified bindings; an arbitrary dict cannot impersonate one.
    with pytest.raises((AttributeError, TypeError)):
        benchmark_protocol_from_verified_seal({"adaptation": changed_config["adaptation"]})  # type: ignore[arg-type]


def test_materialize_results_cli_publishes_complete_bundle(tmp_path: Path) -> None:
    bindings, roles = _context(tmp_path)
    raw_path = tmp_path / "raw.jsonl"
    raw_path.write_bytes(
        b"".join(json.dumps(item).encode() + b"\n" for item in _outcomes(bindings, roles))
    )
    project = Path(__file__).parents[1]
    script = project / "scripts" / "materialize_results.py"
    output = tmp_path / "cli-output"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(project / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--project-root",
            str(tmp_path),
            "--seal-manifest",
            str(tmp_path / "evidence" / "seal.json"),
            "--planned-design",
            str(tmp_path / "evidence" / "planned-design.json"),
            "--raw-outcomes",
            str(raw_path),
            "--result-bundle",
            str(output / "result-bundle.json"),
            "--terminal-manifest",
            str(output / "terminal.json"),
            "--ledger",
            str(output / "runs.jsonl"),
            "--metrics",
            str(output / "metrics.csv"),
            "--resources",
            str(output / "resources.csv"),
            "--materialized-at-utc",
            "2026-08-18T01:02:00Z",
        ],
        cwd=project,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(completed.stdout)
    assert summary["status"] == "materialized"
    assert summary["terminal_cells"] == 48
    assert len(summary["result_bundle_manifest_sha256"]) == 64
    assert all(
        (output / name).is_file()
        for name in (
            "result-bundle.json",
            "terminal.json",
            "runs.jsonl",
            "metrics.csv",
            "resources.csv",
        )
    )
    verify_materialized_result_bundle(
        project_root=tmp_path,
        bindings=bindings,
        result_bundle_path=output / "result-bundle.json",
        raw_outcomes_path=raw_path,
        terminal_manifest_path=output / "terminal.json",
        ledger_path=output / "runs.jsonl",
        metrics_path=output / "metrics.csv",
        resources_path=output / "resources.csv",
    )
