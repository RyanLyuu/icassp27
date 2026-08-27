"""Fail-closed bridge from benchmark outcomes to formal result artifacts.

The benchmark intentionally returns in-memory, path-free records. This module is the only
boundary that turns those records into a terminal run ledger, the two CSV inputs consumed by
the locked analysis, and a transactional exact-byte result bundle. It never edits the sealed
planned grid: raw outcomes must cover that grid exactly, and a separate terminal manifest
records what actually happened.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from safetta_mri.inference_calibration import validate_inference_calibration_manifest
from safetta_mri.provenance import (
    canonical_config_bytes,
    canonical_config_hash,
    hash_artifact,
    load_config_file,
    validate_data_governance_attestation,
    validate_data_split_manifest,
    validate_run_record,
    validate_sensitivity_validation_manifest,
    validate_source_checkpoint_manifest,
)

__all__ = [
    "DESIGN_KEYS",
    "METRIC_COLUMNS",
    "RESOURCE_COLUMNS",
    "RESULT_BUNDLE_ARTIFACT_ROLES",
    "TERMINAL_CELL_FIELDS",
    "MaterializedResults",
    "ResultBindings",
    "benchmark_conditions_from_verified_seal",
    "benchmark_protocol_from_verified_seal",
    "build_terminal_run_record",
    "load_raw_outcomes_jsonl",
    "materialize_results",
    "publish_materialized_results",
    "validate_raw_outcome_against_bindings",
    "validate_raw_outcome_record",
    "validate_result_bundle_manifest",
    "verify_materialized_result_bundle",
    "verify_result_bindings",
]

DESIGN_KEYS = ("volume_id", "condition_id", "mask_seed", "training_seed", "method")
METHODS = ("B3", "B4", "B5", "P")
ADAPTED_METHODS = frozenset({"B4", "P"})
FROZEN_PAIR = {"B4": "B3", "P": "B5"}
PLANNED_FALLBACK_DESCRIPTION = "deploy_matching_frozen_reconstruction"

TERMINAL_CELL_FIELDS = (
    *DESIGN_KEYS,
    "slice_role_sha256",
    "status",
    "failure_reason",
    "fallback_used",
    "fallback_description",
    "estimator_id",
    "sensitivity_validation_sha256",
    "sensitivity_validation_decision",
    "engineering_default_only",
)
METRIC_COLUMNS = (
    *DESIGN_KEYS,
    "nmse",
    "psnr_db",
    "psnr_is_positive_infinity",
    "ssim",
    "missing_k_nmse",
    "data_range",
    "n_slices",
    "nmse_is_zero",
    "slice_role_sha256",
    "endpoint_slice_scope",
)
RESOURCE_COLUMNS = (
    *DESIGN_KEYS,
    "adaptation_seconds",
    "frozen_inference_seconds",
    "peak_memory_bytes",
    "frozen_peak_memory_bytes",
    "terminal_status",
    "fallback_used",
)
RESULT_BUNDLE_ARTIFACT_ROLES = (
    "raw_outcomes",
    "terminal_manifest",
    "ledger",
    "metrics",
    "resources",
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_RAW_BASE_FIELDS = {
    "schema_version",
    "run_id",
    "expected_design_key",
    *DESIGN_KEYS,
    "config_sha256",
    "protocol_sha256",
    "implementation_sha256",
    "checkpoint_artifact_sha256",
    "checkpoint_state_sha256",
    "sensitivity_estimator_id",
    "execution_scope",
    "seal_sha256",
    "normalization_unit",
    "sensitivity_validation_sha256",
    "sensitivity_formal_use_approved",
    "target_access_phase",
    "adaptation_target_access",
    "model_selection_target_access",
    "full_measurement_final_pass",
    "memory_scope",
    "residual_initialization",
    "residual_initial_norm",
}
_RAW_ACQUISITION_FIELDS = {
    "realized_mask_seed",
    "split_seed",
    "acquisition_mask_sha256",
    "partition_sha256",
    "mask_metadata",
    "split_counts",
}
_RAW_SLICE_FIELDS = {
    "slice_selector_version",
    "adaptation_indices",
    "non_adaptation_indices",
    "primary_evaluation_indices",
    "adaptation_slice_count",
    "non_adaptation_slice_count",
    "short_volume_used_all_eligible",
    "slice_role_sha256",
}
_RAW_TERMINAL_FIELDS = {
    "status",
    "fallback_used",
    "fallback_description",
    "failure_code",
    "failure_stage",
    "failure_reason",
    "metrics",
    "adaptation_subset_metrics",
    "non_adaptation_subset_metrics",
    "adaptation_seconds",
    "frozen_inference_seconds",
    "final_inference_seconds",
    "peak_memory_bytes",
    "peak_memory_numerator_bytes",
    "frozen_peak_memory_bytes_denominator",
    "peak_memory_ratio_vs_frozen",
    "selected_latent_sha256",
    "n_reconstructed_slices",
    "guard_audit",
    "guard_rolled_back",
    "guard_selected_baseline",
    "deployment_source_method",
}
_RAW_FIELDS = _RAW_BASE_FIELDS | _RAW_ACQUISITION_FIELDS | _RAW_SLICE_FIELDS | _RAW_TERMINAL_FIELDS
_RAW_FIELDS = _RAW_FIELDS | {"environment_snapshot_sha256"}
_METRIC_FIELDS = {
    "volume_id",
    "n_slices",
    "data_range",
    "nmse",
    "ssim",
    "missing_k_nmse",
    "unit",
    "slice_role_sha256",
    "psnr_db",
    "psnr_is_positive_infinity",
    "nmse_is_zero",
}


def _hash(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _identifier(value: object, field: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"{field} must be a path-free identifier")
    return value


def _seed(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return value


def _finite(value: object, field: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    normalized = float(value)
    if not math.isfinite(normalized) or (minimum is not None and normalized < minimum):
        raise ValueError(f"{field} must be finite and at least {minimum}")
    return normalized


def _optional_finite(value: object, field: str, *, minimum: float = 0.0) -> float | None:
    return None if value is None else _finite(value, field, minimum=minimum)


def _exact_fields(value: Mapping[str, object], expected: set[str], label: str) -> None:
    missing = sorted(expected - set(value))
    extra = sorted(set(value) - expected)
    if missing or extra:
        raise ValueError(f"{label} schema drift: missing={missing}, unsupported={extra}")


def _design_key(record: Mapping[str, object]) -> tuple[str, str, int, int, str]:
    return (
        _identifier(record.get("volume_id"), "volume_id"),
        _identifier(record.get("condition_id"), "condition_id"),
        _seed(record.get("mask_seed"), "mask_seed"),
        _seed(record.get("training_seed"), "training_seed"),
        _identifier(record.get("method"), "method"),
    )


def _validate_metric_mapping(
    metric: object,
    *,
    volume_id: str,
    slice_role_sha256: str,
    label: str,
) -> dict[str, object]:
    if not isinstance(metric, Mapping):
        raise ValueError(f"{label} must be a mapping")
    _exact_fields(metric, _METRIC_FIELDS, label)
    if metric.get("volume_id") != volume_id or metric.get("unit") != "volume":
        raise ValueError(f"{label} must identify the same complete volume")
    n_slices = metric.get("n_slices")
    if isinstance(n_slices, bool) or not isinstance(n_slices, int) or n_slices <= 0:
        raise ValueError(f"{label}.n_slices must be a positive integer")
    data_range = _finite(metric.get("data_range"), f"{label}.data_range", minimum=0.0)
    if data_range <= 0.0:
        raise ValueError(f"{label}.data_range must be strictly positive")
    nmse = _finite(metric.get("nmse"), f"{label}.nmse", minimum=0.0)
    ssim = _finite(metric.get("ssim"), f"{label}.ssim")
    if not -1.0 <= ssim <= 1.0:
        raise ValueError(f"{label}.ssim must lie in [-1, 1]")
    _finite(metric.get("missing_k_nmse"), f"{label}.missing_k_nmse", minimum=0.0)
    role_hash = _hash(metric.get("slice_role_sha256"), f"{label}.slice_role_sha256")
    if role_hash != slice_role_sha256:
        raise ValueError(f"{label}.slice_role_sha256 disagrees with the outcome")
    nmse_zero = metric.get("nmse_is_zero")
    if not isinstance(nmse_zero, bool) or nmse_zero != (nmse == 0.0):
        raise ValueError(f"{label}.nmse_is_zero does not encode NMSE exactly")
    psnr_flag = metric.get("psnr_is_positive_infinity")
    if not isinstance(psnr_flag, bool):
        raise ValueError(f"{label}.psnr_is_positive_infinity must be boolean")
    psnr_value = metric.get("psnr_db")
    if psnr_flag:
        if psnr_value is not None or not nmse_zero:
            raise ValueError(
                f"{label} perfect PSNR requires psnr_db=null, infinity flag=true, and NMSE=0"
            )
    else:
        _finite(psnr_value, f"{label}.psnr_db")
        if nmse_zero:
            raise ValueError(f"{label} zero NMSE requires the explicit perfect-PSNR encoding")
    return dict(metric)


def validate_raw_outcome_record(record: Mapping[str, object]) -> None:
    """Validate one exact benchmark schema-v1 terminal record without coercion."""

    if not isinstance(record, Mapping):
        raise TypeError("raw outcome must be a mapping")
    canonical_config_bytes(dict(record))
    missing = sorted((_RAW_BASE_FIELDS | _RAW_TERMINAL_FIELDS) - set(record))
    extra = sorted(set(record) - _RAW_FIELDS)
    acquisition_present = bool(set(record) & _RAW_ACQUISITION_FIELDS)
    slice_present = bool(set(record) & _RAW_SLICE_FIELDS)
    if acquisition_present:
        missing.extend(sorted(_RAW_ACQUISITION_FIELDS - set(record)))
    if slice_present:
        missing.extend(sorted(_RAW_SLICE_FIELDS - set(record)))
    if missing or extra:
        raise ValueError(f"raw outcome schema drift: missing={missing}, unsupported={extra}")
    if record.get("schema_version") != 1:
        raise ValueError("raw outcome schema_version must equal 1")
    key = _design_key(record)
    if key[4] not in METHODS:
        raise ValueError(f"raw outcome method must be one of {list(METHODS)}")
    design_mapping = record.get("expected_design_key")
    if not isinstance(design_mapping, Mapping) or set(design_mapping) != set(DESIGN_KEYS):
        raise ValueError("expected_design_key must contain exactly the five design keys")
    if _design_key(design_mapping) != key:
        raise ValueError("expected_design_key disagrees with the raw outcome")
    expected_run_id = canonical_config_hash(dict(design_mapping))
    if record.get("run_id") != expected_run_id:
        raise ValueError("raw outcome run_id is not the canonical design-key hash")
    for field in (
        "config_sha256",
        "protocol_sha256",
        "implementation_sha256",
        "checkpoint_artifact_sha256",
        "checkpoint_state_sha256",
    ):
        _hash(record.get(field), field)
    estimator_id = _identifier(record.get("sensitivity_estimator_id"), "sensitivity_estimator_id")
    del estimator_id
    if record.get("target_access_phase") != "offline_evaluation_only":
        raise ValueError("target_access_phase must equal offline_evaluation_only")
    if record.get("adaptation_target_access") is not False:
        raise ValueError("adaptation_target_access must be false")
    if record.get("model_selection_target_access") is not False:
        raise ValueError("model_selection_target_access must be false")
    if record.get("memory_scope") != "end_to_end_method_peak_gpu_allocated_bytes":
        raise ValueError("raw outcome memory_scope is unsupported")
    scope = record.get("execution_scope")
    if scope not in {"engineering_fixture", "sealed_formal"}:
        raise ValueError("raw outcome execution_scope is unsupported")
    if scope == "sealed_formal":
        _hash(record.get("seal_sha256"), "seal_sha256")
        _hash(record.get("environment_snapshot_sha256"), "environment_snapshot_sha256")
        _hash(record.get("sensitivity_validation_sha256"), "sensitivity_validation_sha256")
        if record.get("sensitivity_formal_use_approved") is not True:
            raise ValueError("sealed_formal raw outcome requires formal sensitivity approval")
    else:
        if record.get("environment_snapshot_sha256") is not None:
            _hash(record.get("environment_snapshot_sha256"), "environment_snapshot_sha256")
        if record.get("seal_sha256") is not None:
            _hash(record.get("seal_sha256"), "seal_sha256")
        if record.get("sensitivity_validation_sha256") is not None:
            _hash(record.get("sensitivity_validation_sha256"), "sensitivity_validation_sha256")
        if not isinstance(record.get("sensitivity_formal_use_approved"), bool):
            raise ValueError("sensitivity_formal_use_approved must be boolean")
    if record.get("normalization_unit") != "slice_within_acquisition_volume":
        raise ValueError("raw outcome normalization_unit is unsupported")
    if record.get("residual_initialization") != "zero_per_volume":
        raise ValueError("raw outcome residual_initialization is unsupported")
    expected_residual = 0.0 if key[4] in ADAPTED_METHODS else None
    if record.get("residual_initial_norm") != expected_residual:
        raise ValueError("raw outcome residual_initial_norm violates the method contract")
    status = record.get("status")
    if status not in {"completed", "completed_with_fallback", "failed"}:
        raise ValueError("raw outcome has no supported terminal status")
    fallback = record.get("fallback_used")
    if not isinstance(fallback, bool) or fallback != (status == "completed_with_fallback"):
        raise ValueError("fallback_used must exactly encode completed_with_fallback")
    fallback_description = record.get("fallback_description")
    if fallback:
        if not isinstance(fallback_description, str) or not fallback_description.strip():
            raise ValueError("fallback outcome requires a non-empty fallback_description")
    elif fallback_description is not None:
        raise ValueError("non-fallback outcome requires fallback_description=null")
    if status == "failed":
        if (
            not isinstance(record.get("failure_reason"), str)
            or not str(record["failure_reason"]).strip()
        ):
            raise ValueError("failed raw outcome requires failure_reason")
        if record.get("metrics") is not None:
            raise ValueError("failed raw outcome cannot contain metrics")
        if (
            any(
                record.get(field) is not None
                for field in (
                    "adaptation_subset_metrics",
                    "non_adaptation_subset_metrics",
                    "final_inference_seconds",
                    "selected_latent_sha256",
                    "deployment_source_method",
                )
            )
            or record.get("n_reconstructed_slices") != 0
        ):
            raise ValueError("failed raw outcome contains a deployed reconstruction artifact")
        if record.get("full_measurement_final_pass") is not False:
            raise ValueError("failed raw outcome cannot assert a final full-measurement pass")
        _identifier(record.get("failure_code"), "failure_code")
        _identifier(record.get("failure_stage"), "failure_stage")
    else:
        if status == "completed" and record.get("failure_reason") is not None:
            raise ValueError("ordinary completed outcome cannot contain failure_reason")
        if status == "completed" and any(
            record.get(field) is not None for field in ("failure_code", "failure_stage")
        ):
            raise ValueError("ordinary completed outcome cannot contain failure audit fields")
        if status == "completed_with_fallback" and (
            not isinstance(record.get("failure_reason"), str)
            or not str(record["failure_reason"]).strip()
            or key[4] not in ADAPTED_METHODS
            or record.get("deployment_source_method") != FROZEN_PAIR[key[4]]
        ):
            raise ValueError("fallback outcome lacks a valid paired frozen deployment audit")
        if status == "completed_with_fallback":
            _identifier(record.get("failure_code"), "failure_code")
            _identifier(record.get("failure_stage"), "failure_stage")
        if record.get("full_measurement_final_pass") is not True:
            raise ValueError("completed outcome must assert its final full-measurement pass")
        if not acquisition_present or not slice_present:
            raise ValueError("completed outcome requires acquisition and slice-role records")
        if status == "completed" and record.get("deployment_source_method") != key[4]:
            raise ValueError("completed outcome must deploy its own method")
    for field in (
        "adaptation_seconds",
        "frozen_inference_seconds",
        "final_inference_seconds",
        "peak_memory_bytes",
        "peak_memory_numerator_bytes",
        "frozen_peak_memory_bytes_denominator",
        "peak_memory_ratio_vs_frozen",
    ):
        _optional_finite(record.get(field), field)
    for field in (
        "peak_memory_bytes",
        "peak_memory_numerator_bytes",
        "frozen_peak_memory_bytes_denominator",
    ):
        value = record.get(field)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError(f"{field} must be an integer byte count or null")
    for field in ("guard_rolled_back", "guard_selected_baseline"):
        value = record.get(field)
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"{field} must be boolean or null")
    if acquisition_present:
        _seed(record.get("realized_mask_seed"), "realized_mask_seed")
        _seed(record.get("split_seed"), "split_seed")
        _hash(record.get("acquisition_mask_sha256"), "acquisition_mask_sha256")
        _hash(record.get("partition_sha256"), "partition_sha256")
    if slice_present:
        role_hash = _hash(record.get("slice_role_sha256"), "slice_role_sha256")
        selector = _identifier(record.get("slice_selector_version"), "slice_selector_version")
        del selector
        primary = record.get("primary_evaluation_indices")
        adaptation = record.get("adaptation_indices")
        non_adaptation = record.get("non_adaptation_indices")
        if not all(isinstance(value, list) for value in (primary, adaptation, non_adaptation)):
            raise ValueError("slice-role index fields must be lists")
        joined = [*adaptation, *non_adaptation]  # type: ignore[misc]
        if any(isinstance(value, bool) or not isinstance(value, int) for value in joined):
            raise ValueError("slice-role indices must be integers")
        if (
            sorted(adaptation) != adaptation  # type: ignore[arg-type]
            or sorted(non_adaptation) != non_adaptation  # type: ignore[arg-type]
            or set(adaptation).intersection(non_adaptation)  # type: ignore[arg-type]
            or set(adaptation).union(non_adaptation) != set(primary)  # type: ignore[arg-type]
            or list(primary) != list(range(len(primary)))  # type: ignore[arg-type]
        ):
            raise ValueError("slice-role indices must be a sorted partition of the full volume")
        if record.get("adaptation_slice_count") != len(adaptation):  # type: ignore[arg-type]
            raise ValueError("adaptation_slice_count is inconsistent")
        if record.get("non_adaptation_slice_count") != len(non_adaptation):  # type: ignore[arg-type]
            raise ValueError("non_adaptation_slice_count is inconsistent")
        if not isinstance(record.get("short_volume_used_all_eligible"), bool):
            raise ValueError("short_volume_used_all_eligible must be boolean")
        if status != "failed":
            metrics = _validate_metric_mapping(
                record.get("metrics"),
                volume_id=key[0],
                slice_role_sha256=role_hash,
                label="metrics",
            )
            if metrics["n_slices"] != len(primary):  # type: ignore[arg-type]
                raise ValueError("full-volume metric n_slices disagrees with slice roles")
            if record.get("n_reconstructed_slices") != len(primary):  # type: ignore[arg-type]
                raise ValueError("n_reconstructed_slices is not full-volume scope")
            adaptation_metrics = _validate_metric_mapping(
                record.get("adaptation_subset_metrics"),
                volume_id=key[0],
                slice_role_sha256=role_hash,
                label="adaptation_subset_metrics",
            )
            if adaptation_metrics["n_slices"] != len(adaptation):  # type: ignore[arg-type]
                raise ValueError("adaptation subset metric scope disagrees with slice roles")
            secondary = record.get("non_adaptation_subset_metrics")
            if non_adaptation:
                secondary_metrics = _validate_metric_mapping(
                    secondary,
                    volume_id=key[0],
                    slice_role_sha256=role_hash,
                    label="non_adaptation_subset_metrics",
                )
                if secondary_metrics["n_slices"] != len(non_adaptation):  # type: ignore[arg-type]
                    raise ValueError("non-adaptation metric scope disagrees with slice roles")
            elif secondary is not None:
                raise ValueError("empty non-adaptation slice role requires null subset metrics")
    if status != "failed":
        _hash(record.get("selected_latent_sha256"), "selected_latent_sha256")


@dataclass(frozen=True, slots=True)
class ResultBindings:
    """Verified, path-free hashes and planned identities required for materialization."""

    design_id: str
    planned_design_sha256: str
    seal_manifest_sha256: str
    protocol_config_sha256: str
    protocol_document_sha256: str
    implementation_manifest_sha256: str
    environment_snapshot_sha256: str
    source_checkpoint_manifest_sha256: str
    slice_role_manifest_sha256: str
    sensitivity_validation_sha256: str
    inference_calibration_sha256: str
    planned_cells: tuple[dict[str, object], ...]
    slice_roles: dict[str, dict[str, object]]
    source_checkpoints: tuple[dict[str, object], ...]
    sensitivity_validation: dict[str, object]
    inference_calibration: dict[str, object]
    analysis_unit: str
    patient_disjointness: str
    patient_disjoint_limitation: bool
    execution_config: dict[str, object]
    execution_config_sha256: str
    verified_context_sha256: str

    def shared_hashes(self) -> dict[str, str]:
        _assert_bindings_integrity(self)
        return {
            "planned_design_sha256": self.planned_design_sha256,
            "seal_manifest_sha256": self.seal_manifest_sha256,
            "protocol_config_sha256": self.protocol_config_sha256,
            "protocol_document_sha256": self.protocol_document_sha256,
            "implementation_manifest_sha256": self.implementation_manifest_sha256,
            "environment_snapshot_sha256": self.environment_snapshot_sha256,
            "source_checkpoint_manifest_sha256": self.source_checkpoint_manifest_sha256,
            "slice_role_manifest_sha256": self.slice_role_manifest_sha256,
            "sensitivity_validation_sha256": self.sensitivity_validation_sha256,
            "inference_calibration_sha256": self.inference_calibration_sha256,
        }


@dataclass(frozen=True, slots=True)
class MaterializedResults:
    """In-memory formal artifacts before their exclusive atomic publication."""

    terminal_manifest: dict[str, object]
    ledger_records: tuple[dict[str, object], ...]
    metric_rows: tuple[dict[str, object], ...]
    resource_rows: tuple[dict[str, object], ...]


def _bindings_payload(bindings: ResultBindings) -> dict[str, object]:
    return {
        "design_id": bindings.design_id,
        "planned_design_sha256": bindings.planned_design_sha256,
        "seal_manifest_sha256": bindings.seal_manifest_sha256,
        "protocol_config_sha256": bindings.protocol_config_sha256,
        "protocol_document_sha256": bindings.protocol_document_sha256,
        "implementation_manifest_sha256": bindings.implementation_manifest_sha256,
        "environment_snapshot_sha256": bindings.environment_snapshot_sha256,
        "source_checkpoint_manifest_sha256": bindings.source_checkpoint_manifest_sha256,
        "slice_role_manifest_sha256": bindings.slice_role_manifest_sha256,
        "sensitivity_validation_sha256": bindings.sensitivity_validation_sha256,
        "inference_calibration_sha256": bindings.inference_calibration_sha256,
        "planned_cells": bindings.planned_cells,
        "slice_roles": bindings.slice_roles,
        "source_checkpoints": bindings.source_checkpoints,
        "sensitivity_validation": bindings.sensitivity_validation,
        "inference_calibration": bindings.inference_calibration,
        "analysis_unit": bindings.analysis_unit,
        "patient_disjointness": bindings.patient_disjointness,
        "patient_disjoint_limitation": bindings.patient_disjoint_limitation,
        "execution_config": bindings.execution_config,
        "execution_config_sha256": bindings.execution_config_sha256,
    }


def _assert_bindings_integrity(bindings: ResultBindings) -> None:
    if canonical_config_hash(_bindings_payload(bindings)) != bindings.verified_context_sha256:
        raise ValueError("verified result bindings were mutated after seal verification")


def _within_root(path: Path | str, root: Path, label: str) -> Path:
    candidate = Path(path)
    if candidate.is_symlink():
        raise ValueError(f"{label} must not be a symlink")
    resolved = candidate.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"{label} must be a regular file")
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} must be under project_root") from exc
    if not relative.parts:
        raise ValueError(f"{label} must be below project_root")
    return resolved


def _mapping_file(path: Path, label: str) -> Mapping[str, object]:
    parsed = load_config_file(path)
    if not isinstance(parsed, Mapping):
        raise ValueError(f"{label} root must be a mapping")
    return parsed


def _bound_roles(
    seal: Mapping[str, object], root: Path
) -> tuple[dict[str, dict[str, str]], dict[str, Path]]:
    raw = seal.get("bound_artifacts")
    if not isinstance(raw, list):
        raise ValueError("seal bound_artifacts must be a list")
    records: dict[str, dict[str, str]] = {}
    paths: dict[str, Path] = {}
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping) or set(item) != {
            "role",
            "relative_path",
            "artifact_sha256",
        }:
            raise ValueError(f"seal bound artifact {index} does not match its schema")
        role = _identifier(item.get("role"), f"bound_artifacts[{index}].role")
        if role in records:
            raise ValueError(f"seal contains duplicate bound role {role!r}")
        relative_value = item.get("relative_path")
        if not isinstance(relative_value, str) or not relative_value:
            raise ValueError("seal bound artifact relative_path must be non-empty")
        relative = Path(relative_value)
        if relative.is_absolute() or relative.as_posix() != relative_value:
            raise ValueError("seal bound artifact relative_path must be canonical POSIX-relative")
        path = _within_root(root / relative, root, f"bound role {role}")
        digest = _hash(item.get("artifact_sha256"), f"bound role {role} hash")
        if hash_artifact(path) != digest:
            raise ValueError(f"bound role {role} changed after protocol sealing")
        records[role] = {
            "role": role,
            "relative_path": relative_value,
            "artifact_sha256": digest,
        }
        paths[role] = path
    return records, paths


def _planned_grid(
    manifest: Mapping[str, object], *, artifact_sha256: str
) -> tuple[str, tuple[dict[str, object], ...]]:
    fields = {
        "schema_version",
        "design_id",
        "slice_role_manifest_sha256",
        "volume_ids",
        "condition_ids",
        "mask_seeds",
        "training_seeds",
        "method_ids",
        "cells",
    }
    _exact_fields(manifest, fields, "planned expected-design manifest")
    if manifest.get("schema_version") != 3:
        raise ValueError("planned expected-design schema_version must equal 3")
    design_id = _identifier(manifest.get("design_id"), "design_id")
    _hash(manifest.get("slice_role_manifest_sha256"), "slice_role_manifest_sha256")

    def identifiers(field: str) -> tuple[str, ...]:
        value = manifest.get(field)
        if not isinstance(value, list) or not value:
            raise ValueError(f"planned {field} must be a non-empty list")
        result = tuple(_identifier(item, field) for item in value)
        if len(result) != len(set(result)):
            raise ValueError(f"planned {field} must be unique")
        return result

    def seeds(field: str) -> tuple[int, ...]:
        value = manifest.get(field)
        if not isinstance(value, list) or not value:
            raise ValueError(f"planned {field} must be a non-empty list")
        result = tuple(_seed(item, field) for item in value)
        if len(result) != len(set(result)):
            raise ValueError(f"planned {field} must be unique")
        return result

    volumes = identifiers("volume_ids")
    conditions = identifiers("condition_ids")
    mask_seeds = seeds("mask_seeds")
    training_seeds = seeds("training_seeds")
    methods = identifiers("method_ids")
    if methods != METHODS:
        raise ValueError(f"planned method_ids must equal {list(METHODS)} in canonical order")
    raw_cells = manifest.get("cells")
    if not isinstance(raw_cells, list) or not raw_cells:
        raise ValueError("planned cells must be a non-empty list")
    expected_keys = {
        (volume, condition, mask_seed, training_seed, method)
        for volume in volumes
        for condition in conditions
        for mask_seed in mask_seeds
        for training_seed in training_seeds
        for method in methods
    }
    cells: list[dict[str, object]] = []
    actual: set[tuple[str, str, int, int, str]] = set()
    for index, raw in enumerate(raw_cells):
        if not isinstance(raw, Mapping):
            raise ValueError(f"planned cell {index} must be a mapping")
        _exact_fields(raw, {*DESIGN_KEYS, "slice_role_sha256"}, f"planned cell {index}")
        key = _design_key(raw)
        if key in actual:
            raise ValueError(f"planned grid contains duplicate cell {key}")
        actual.add(key)
        cells.append(
            {
                **{field: raw[field] for field in DESIGN_KEYS},
                "slice_role_sha256": _hash(raw.get("slice_role_sha256"), "slice_role_sha256"),
            }
        )
    if actual != expected_keys:
        raise ValueError(
            "planned cells do not equal the declared Cartesian grid; "
            f"missing={len(expected_keys - actual)}, unexpected={len(actual - expected_keys)}"
        )
    if artifact_sha256 != _hash(artifact_sha256, "planned_design_sha256"):
        raise AssertionError("unreachable hash normalization")
    return design_id, tuple(cells)


def _validate_slice_role_manifest(
    manifest: Mapping[str, object], planned_cells: Sequence[Mapping[str, object]]
) -> dict[str, dict[str, object]]:
    _exact_fields(
        manifest,
        {"schema_version", "selector_version", "selector_settings", "volumes", "manifest_sha256"},
        "slice-role manifest",
    )
    if manifest.get("schema_version") != 1:
        raise ValueError("slice-role manifest schema_version must equal 1")
    selector = _identifier(manifest.get("selector_version"), "slice-role selector_version")
    internal = _hash(manifest.get("manifest_sha256"), "slice-role manifest_sha256")
    payload = dict(manifest)
    payload.pop("manifest_sha256")
    if canonical_config_hash(payload) != internal:
        raise ValueError("slice-role manifest internal canonical digest is invalid")
    settings = manifest.get("selector_settings")
    if not isinstance(settings, Mapping) or set(settings) != {
        "requested",
        "edge_fraction",
        "short_volume_policy",
    }:
        raise ValueError("slice-role selector_settings schema drift")
    volumes = manifest.get("volumes")
    if not isinstance(volumes, list) or not volumes:
        raise ValueError("slice-role manifest volumes must be a non-empty list")
    expected_fields = {
        "volume_id",
        "selector_version",
        "n_slices",
        "adaptation_indices",
        "non_adaptation_indices",
        "primary_evaluation_indices",
        "slice_role_sha256",
    }
    by_volume: dict[str, dict[str, object]] = {}
    for index, raw in enumerate(volumes):
        if not isinstance(raw, Mapping):
            raise ValueError(f"slice-role volume {index} must be a mapping")
        _exact_fields(raw, expected_fields, f"slice-role volume {index}")
        volume = _identifier(raw.get("volume_id"), "slice-role volume_id")
        if volume in by_volume or raw.get("selector_version") != selector:
            raise ValueError("slice-role volume IDs must be unique and use one selector version")
        n_slices = raw.get("n_slices")
        if isinstance(n_slices, bool) or not isinstance(n_slices, int) or n_slices <= 0:
            raise ValueError("slice-role n_slices must be a positive integer")
        primary = raw.get("primary_evaluation_indices")
        adaptation = raw.get("adaptation_indices")
        non_adaptation = raw.get("non_adaptation_indices")
        if primary != list(range(n_slices)):
            raise ValueError("slice-role primary endpoint must contain every volume slice")
        if not isinstance(adaptation, list) or not isinstance(non_adaptation, list):
            raise ValueError("slice-role partitions must be lists")
        if (
            any(
                isinstance(item, bool) or not isinstance(item, int)
                for item in [*adaptation, *non_adaptation]
            )
            or adaptation != sorted(set(adaptation))
            or non_adaptation != sorted(set(non_adaptation))
            or set(adaptation).intersection(non_adaptation)
            or set(adaptation).union(non_adaptation) != set(primary)
        ):
            raise ValueError("slice-role partitions must be sorted, disjoint, and exhaustive")
        role_hash = _hash(raw.get("slice_role_sha256"), "slice_role_sha256")
        role_payload = {
            "schema_version": 1,
            "selector_version": selector,
            "number_of_slices": n_slices,
            "primary_evaluation_indices": primary,
            "adaptation_indices": adaptation,
            "non_adaptation_indices": non_adaptation,
        }
        if canonical_config_hash(role_payload) != role_hash:
            raise ValueError("slice-role per-volume canonical digest is invalid")
        by_volume[volume] = dict(raw)
    planned_hashes: dict[str, str] = {}
    for cell in planned_cells:
        volume = str(cell["volume_id"])
        role_hash = str(cell["slice_role_sha256"])
        previous = planned_hashes.setdefault(volume, role_hash)
        if previous != role_hash:
            raise ValueError("planned grid has inconsistent per-volume slice-role hashes")
    if set(planned_hashes) != set(by_volume) or any(
        planned_hashes[volume] != by_volume[volume]["slice_role_sha256"] for volume in by_volume
    ):
        raise ValueError("planned grid and slice-role manifest do not match exactly")
    return by_volume


def verify_result_bindings(
    *,
    project_root: Path | str,
    seal_manifest_path: Path | str,
    planned_design_path: Path | str,
) -> ResultBindings:
    """Verify sealed bytes and return the complete path-free result context."""

    root = Path(project_root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    seal_path = _within_root(seal_manifest_path, root, "seal_manifest")
    design_path = _within_root(planned_design_path, root, "planned_design")
    seal = _mapping_file(seal_path, "seal manifest")
    if seal.get("schema_version") != 1 or seal.get("sealed_test_locked") is not True:
        raise ValueError("seal manifest must be schema v1 with sealed_test_locked=true")
    if seal.get("hash_algorithm") != "sha256":
        raise ValueError("seal manifest hash_algorithm must be sha256")
    roles, role_paths = _bound_roles(seal, root)
    required_roles = {
        "data_governance_attestation",
        "data_split_manifest",
        "expected_design_manifest",
        "inference_calibration",
        "implementation_manifest",
        "environment_snapshot",
        "sensitivity_development_ledger",
        "sensitivity_validation",
        "slice_role_manifest",
        "source_checkpoint_manifest",
        "source_training_config",
    }
    missing_roles = sorted(required_roles - set(roles))
    if missing_roles:
        raise ValueError(f"seal is missing formal result roles: {missing_roles}")
    design_record = roles["expected_design_manifest"]
    if design_path != role_paths["expected_design_manifest"]:
        raise ValueError("planned_design_path is not the exact seal-bound artifact")
    planned_hash = hash_artifact(design_path)
    if planned_hash != design_record["artifact_sha256"]:
        raise ValueError("planned design bytes do not match the seal")

    config_record = seal.get("config")
    protocol_record = seal.get("protocol")
    if not isinstance(config_record, Mapping) or not isinstance(protocol_record, Mapping):
        raise ValueError("seal must contain protocol and config records")
    config_relative = config_record.get("relative_path")
    protocol_relative = protocol_record.get("relative_path")
    if not isinstance(config_relative, str) or not isinstance(protocol_relative, str):
        raise ValueError("seal protocol/config relative paths are invalid")
    config_path = _within_root(root / Path(config_relative), root, "protocol config")
    protocol_path = _within_root(root / Path(protocol_relative), root, "protocol document")
    config = _mapping_file(config_path, "protocol config")
    if config.get("status") != "sealed" or config.get("sealed_test_locked") is not True:
        raise ValueError(
            "live protocol config must have status='sealed' and sealed_test_locked=true"
        )
    seal_requirements = config.get("seal_requirements")
    if not isinstance(seal_requirements, Mapping):
        raise ValueError("live protocol config must define seal_requirements")
    for role in required_roles:
        if seal_requirements.get(role) != roles[role]["relative_path"]:
            raise ValueError(f"seal role {role} relative path differs from live seal_requirements")
    config_semantic_hash = canonical_config_hash(config)
    if (
        config_record.get("canonical_sha256") != config_semantic_hash
        or config_record.get("artifact_sha256") != hash_artifact(config_path)
        or protocol_record.get("artifact_sha256") != hash_artifact(protocol_path)
    ):
        raise ValueError("protocol/config bytes or semantics changed after sealing")

    from safetta_mri.environment import (
        load_environment_snapshot,
        recapture_and_compare_environment_snapshot,
    )
    from safetta_mri.implementation import (
        load_implementation_manifest,
        verify_implementation_manifest,
    )

    implementation_path = role_paths["implementation_manifest"]
    implementation_manifest = load_implementation_manifest(implementation_path)
    verify_implementation_manifest(implementation_manifest, project_root=root)
    environment_path = role_paths["environment_snapshot"]
    environment_snapshot = load_environment_snapshot(environment_path)
    environment_bindings = environment_snapshot["bindings"]
    if not isinstance(environment_bindings, Mapping):  # pragma: no cover - validator proves it
        raise AssertionError("validated environment bindings invariant failed")
    implementation_hash = roles["implementation_manifest"]["artifact_sha256"]
    if environment_bindings["implementation_manifest_artifact_sha256"] != implementation_hash:
        raise ValueError(
            "environment snapshot does not bind the sealed implementation manifest bytes"
        )
    if environment_bindings["protocol_config_canonical_sha256"] != config_semantic_hash:
        raise ValueError(
            "environment snapshot does not bind the sealed protocol configuration semantics"
        )
    uv_lock_path = root / "uv.lock"
    if uv_lock_path.is_symlink() or not uv_lock_path.is_file():
        raise ValueError("verified formal results require a regular project uv.lock")
    if environment_bindings["uv_lock_artifact_sha256"] != hash_artifact(uv_lock_path):
        raise ValueError("environment snapshot does not bind the live project uv.lock bytes")
    recapture_and_compare_environment_snapshot(
        environment_snapshot,
        uv_lock_path=uv_lock_path,
        implementation_manifest_path=implementation_path,
        protocol_config_path=config_path,
    )

    planned = _mapping_file(design_path, "planned design")
    design_id, planned_cells = _planned_grid(planned, artifact_sha256=planned_hash)
    calibration = validate_inference_calibration_manifest(
        _mapping_file(
            role_paths["inference_calibration"],
            "inference calibration manifest",
        ),
        protocol_config=config,
        protocol_config_sha256=config_semantic_hash,
        expected_design=planned,
        expected_design_sha256=planned_hash,
        implementation_manifest_sha256=implementation_hash,
    )
    data_config = config.get("data")
    identifiers_config = config.get("identifiers")
    analysis_config = config.get("confirmatory_analysis")
    if not isinstance(data_config, Mapping) or not isinstance(identifiers_config, Mapping):
        raise ValueError("protocol config must define data governance identifiers")
    dataset_id = data_config.get("primary_candidate")
    derivation = identifiers_config.get("volume_id_derivation")
    if not isinstance(dataset_id, str) or not isinstance(derivation, str):
        raise ValueError("protocol data identifiers must be explicit strings")
    if not isinstance(analysis_config, Mapping):
        raise ValueError("protocol config must define confirmatory_analysis")
    analysis_policy = {
        "analysis_unit": analysis_config.get("analysis_unit"),
        "patient_disjointness": analysis_config.get("patient_disjointness"),
        "patient_disjoint_limitation": True,
    }
    if (
        data_config.get("minimum_disjoint_unit") != "acquisition_volume"
        or data_config.get("patient_disjointness") != "unverified_without_authorized_grouping_key"
        or analysis_policy["analysis_unit"] != "acquisition_volume"
        or analysis_policy["patient_disjointness"] != "unverified_without_authorized_grouping_key"
    ):
        raise ValueError(
            "sealed config must retain acquisition-volume analysis and the unverified "
            "patient-disjointness limitation"
        )
    governance = validate_data_governance_attestation(
        _mapping_file(role_paths["data_governance_attestation"], "data governance attestation"),
        expected_dataset_id=dataset_id,
    )
    if any(governance[field] != analysis_policy[field] for field in analysis_policy):
        raise ValueError("data governance attestation conflicts with the analysis-unit policy")
    data_split = validate_data_split_manifest(
        _mapping_file(role_paths["data_split_manifest"], "data split manifest"),
        expected_dataset_id=dataset_id,
        expected_volume_id_derivation=derivation,
    )
    if any(data_split[field] != analysis_policy[field] for field in analysis_policy):
        raise ValueError("data split manifest conflicts with the analysis-unit policy")
    if tuple(planned.get("volume_ids", [])) != tuple(data_split["sealed_test_volume_ids"]):
        raise ValueError("planned volume_ids must exactly equal the sealed-test data split IDs")
    operators = config.get("test_operators")
    if not isinstance(operators, list) or not all(isinstance(item, Mapping) for item in operators):
        raise ValueError("protocol test_operators must be a list of mappings")
    condition_ids = [str(item.get("id")) for item in operators]
    if list(planned.get("condition_ids", [])) != condition_ids:
        raise ValueError("planned condition_ids must exactly equal protocol test_operators")
    randomness = config.get("randomness")
    if not isinstance(randomness, Mapping):
        raise ValueError("protocol config must define randomness")
    if list(planned.get("mask_seeds", [])) != randomness.get("evaluation_mask_seeds"):
        raise ValueError("planned mask_seeds must equal protocol evaluation_mask_seeds")
    if list(planned.get("training_seeds", [])) != randomness.get("training_seeds"):
        raise ValueError("planned training_seeds must equal protocol training_seeds")
    methods = config.get("factorial_methods")
    if not isinstance(methods, list) or not all(isinstance(item, Mapping) for item in methods):
        raise ValueError("protocol factorial_methods must be a list of mappings")
    expected_methods = [
        {"id": "B3", "operator_initializer": "fixed_descriptor_encoder", "tta": False},
        {"id": "B4", "operator_initializer": "fixed_descriptor_encoder", "tta": True},
        {"id": "B5", "operator_initializer": "spatial_encoder", "tta": False},
        {"id": "P", "operator_initializer": "spatial_encoder", "tta": True},
    ]
    if [dict(item) for item in methods] != expected_methods:
        raise ValueError("protocol factorial_methods do not match the implemented B3/B4/B5/P grid")
    if [str(item["id"]) for item in methods] != list(planned.get("method_ids", [])):
        raise ValueError("planned method_ids must exactly equal protocol factorial_methods")
    slice_hash = roles["slice_role_manifest"]["artifact_sha256"]
    if planned.get("slice_role_manifest_sha256") != slice_hash:
        raise ValueError("planned design does not bind the exact sealed slice-role artifact")
    slice_manifest = _mapping_file(role_paths["slice_role_manifest"], "slice-role manifest")
    slice_roles = _validate_slice_role_manifest(slice_manifest, planned_cells)
    adaptation_config = config.get("adaptation")
    if not isinstance(adaptation_config, Mapping):
        raise ValueError("protocol adaptation settings must be a mapping")
    expected_selector_settings = {
        "requested": adaptation_config.get("slices_per_volume"),
        "edge_fraction": adaptation_config.get("adaptation_edge_fraction"),
        "short_volume_policy": adaptation_config.get("short_volume_policy"),
    }
    if (
        slice_manifest.get("selector_version") != adaptation_config.get("slice_selector")
        or slice_manifest.get("selector_settings") != expected_selector_settings
    ):
        raise ValueError("slice-role selector/version/settings differ from the sealed protocol")
    from safetta_mri.slice_selection import select_adaptation_slices

    for role in slice_roles.values():
        selection = select_adaptation_slices(
            int(role["n_slices"]),
            requested=int(adaptation_config["slices_per_volume"]),
            edge_fraction=float(adaptation_config["adaptation_edge_fraction"]),
            short_volume_policy=str(adaptation_config["short_volume_policy"]),  # type: ignore[arg-type]
        )
        if role["adaptation_indices"] != list(selection.adaptation_indices) or role[
            "non_adaptation_indices"
        ] != list(selection.non_adaptation_indices):
            raise ValueError("slice-role manifest does not implement the sealed selector")

    model = config.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("protocol config must define model")
    sensitivity_manifest = _mapping_file(
        role_paths["sensitivity_validation"], "sensitivity validation manifest"
    )
    sensitivity_ledger = _mapping_file(
        role_paths["sensitivity_development_ledger"],
        "sensitivity development ledger",
    )
    sensitivity = validate_sensitivity_validation_manifest(
        sensitivity_manifest,
        protocol_config_sha256=config_semantic_hash,
        implementation_manifest_sha256=implementation_hash,
        data_split_manifest_sha256=roles["data_split_manifest"]["artifact_sha256"],
        data_split_manifest=_mapping_file(role_paths["data_split_manifest"], "data split manifest"),
        development_ledger_sha256=roles["sensitivity_development_ledger"]["artifact_sha256"],
        development_ledger=sensitivity_ledger,
        expected_estimator_id=str(model.get("sensitivity_estimator_candidate", "")),
    )
    source_training = config.get("source_training")
    if not isinstance(source_training, Mapping):
        raise ValueError("protocol config must define source_training")
    source_config_hash = _hash(
        source_training.get("isolated_config_semantic_sha256"),
        "source_training.isolated_config_semantic_sha256",
    )
    actual_source_hash = canonical_config_hash(
        _mapping_file(role_paths["source_training_config"], "source training config")
    )
    if actual_source_hash != source_config_hash:
        raise ValueError("source training config semantic hash does not match the protocol")
    if not isinstance(randomness.get("training_seeds"), list):
        raise ValueError("protocol config must lock an explicit training_seeds list")
    checkpoint_manifest = _mapping_file(
        role_paths["source_checkpoint_manifest"], "source checkpoint manifest"
    )
    data_split_hash = str(data_split["source_split_semantic_sha256"])
    sampling = config.get("retrospective_sampling")
    if not isinstance(sampling, Mapping):
        raise ValueError("protocol config must define retrospective_sampling")
    checkpoint_normalized = validate_source_checkpoint_manifest(
        checkpoint_manifest,
        expected_training_seeds=randomness["training_seeds"],  # type: ignore[arg-type]
        source_training_config_semantic_sha256=source_config_hash,
        expected_split_manifest_hash=data_split_hash,
        expected_model_architecture_id=str(model.get("backbone", "")),
        expected_training_objective_version=str(source_training.get("objective", "")),
        expected_mask_generator_version=str(sampling.get("generator_version", "")),
        expected_sensitivity_estimator_id=str(model.get("sensitivity_estimator_candidate", "")),
    )
    if model.get("sensitivity_estimator_candidate") != sensitivity["estimator_id"]:
        raise ValueError("sensitivity validation estimator does not match the protocol candidate")
    execution_config = {
        "test_operators": config.get("test_operators"),
        "measurement_split": config.get("measurement_split"),
        "adaptation": config.get("adaptation"),
        "preprocessing": config.get("preprocessing"),
        "retrospective_sampling": config.get("retrospective_sampling"),
    }
    context_values: dict[str, object] = {
        "design_id": design_id,
        "planned_design_sha256": planned_hash,
        "seal_manifest_sha256": hash_artifact(seal_path),
        "protocol_config_sha256": config_semantic_hash,
        "protocol_document_sha256": str(protocol_record["artifact_sha256"]),
        "implementation_manifest_sha256": implementation_hash,
        "environment_snapshot_sha256": roles["environment_snapshot"]["artifact_sha256"],
        "source_checkpoint_manifest_sha256": roles["source_checkpoint_manifest"]["artifact_sha256"],
        "slice_role_manifest_sha256": slice_hash,
        "sensitivity_validation_sha256": roles["sensitivity_validation"]["artifact_sha256"],
        "inference_calibration_sha256": roles["inference_calibration"]["artifact_sha256"],
        "planned_cells": planned_cells,
        "slice_roles": slice_roles,
        "source_checkpoints": tuple(checkpoint_normalized["checkpoints"]),
        "sensitivity_validation": dict(sensitivity),
        "inference_calibration": dict(calibration),
        **analysis_policy,
        "execution_config": execution_config,
        "execution_config_sha256": canonical_config_hash(execution_config),
    }
    return ResultBindings(
        **context_values,  # type: ignore[arg-type]
        verified_context_sha256=canonical_config_hash(context_values),
    )


def _formal_execution_sections(
    bindings: ResultBindings,
) -> tuple[list[Mapping[str, object]], Mapping[str, object], Mapping[str, object]]:
    _assert_bindings_integrity(bindings)
    config = bindings.execution_config
    if set(config) != {
        "test_operators",
        "measurement_split",
        "adaptation",
        "preprocessing",
        "retrospective_sampling",
    }:
        raise ValueError("verified execution config has unsupported sections")
    preprocessing = config.get("preprocessing")
    if not isinstance(preprocessing, Mapping) or dict(preprocessing) != {
        "normalization_measurements": "theta_only",
        "normalization_unit": "slice_within_acquisition_volume",
        "normalization_statistic": "complex_magnitude_rms",
    }:
        raise ValueError("formal preprocessing contract is not exactly locked")
    raw_operators = config.get("test_operators")
    if not isinstance(raw_operators, list) or len(raw_operators) != 4:
        raise ValueError("formal test_operators must contain exactly C0-C3")
    operators: list[Mapping[str, object]] = []
    operator_fields = {"id", "role", "family", "effective_acceleration", "acs_fraction"}
    for index, raw in enumerate(raw_operators):
        if not isinstance(raw, Mapping):
            raise ValueError(f"formal test operator {index} must be a mapping")
        _exact_fields(raw, operator_fields, f"formal test operator {index}")
        operators.append(raw)
    if [item["id"] for item in operators] != ["C0", "C1", "C2", "C3"]:
        raise ValueError("formal test operator IDs must be C0,C1,C2,C3 in order")
    sampling = config.get("retrospective_sampling")
    if not isinstance(sampling, Mapping) or set(sampling) != {"generator_version", "applies_to"}:
        raise ValueError("formal retrospective_sampling schema drift")
    if sampling.get("generator_version") != "retrospective-cartesian-v1" or sampling.get(
        "applies_to"
    ) != ["source", "development", "test"]:
        raise ValueError("formal retrospective sampling contract is not exactly locked")
    split = config.get("measurement_split")
    split_fields = {
        "outer_ratios",
        "stratify_by",
        "frequency_bands",
        "acs_destination",
        "minimum_lambda_lines",
        "minimum_gamma_lines",
        "seed_fields",
    }
    if not isinstance(split, Mapping):
        raise ValueError("formal measurement_split must be a mapping")
    _exact_fields(split, split_fields, "formal measurement_split")
    if (
        split.get("stratify_by") != "normalized_abs_ky"
        or split.get("acs_destination") != "theta"
        or split.get("seed_fields") != ["volume_id", "condition_id", "mask_seed"]
    ):
        raise ValueError("formal measurement_split leakage controls are not exactly locked")
    ratios = split.get("outer_ratios")
    if not isinstance(ratios, Mapping) or set(ratios) != {"theta", "lambda_opt", "gamma_guard"}:
        raise ValueError("formal outer_ratios must contain theta/lambda_opt/gamma_guard")
    adaptation = config.get("adaptation")
    adaptation_fields = {
        "slices_per_volume",
        "slice_selector",
        "adaptation_edge_fraction",
        "short_volume_policy",
        "optimizer",
        "learning_rate",
        "latent_l2",
        "max_steps",
        "gradient_clip_norm",
        "guard_check_every",
        "guard_patience_checks",
        "minimum_relative_guard_improvement",
        "checkpoints_include_unadapted",
        "checkpoint_rule",
        "patience_rule",
        "acceptance_rule",
        "rollback_if_guard_not_improved",
        "epsilon",
    }
    if not isinstance(adaptation, Mapping):
        raise ValueError("formal adaptation must be a mapping")
    _exact_fields(adaptation, adaptation_fields, "formal adaptation")
    selector_versions = {str(role["selector_version"]) for role in bindings.slice_roles.values()}
    if len(selector_versions) != 1 or adaptation.get("slice_selector") not in selector_versions:
        raise ValueError("formal adaptation selector differs from the sealed slice-role manifest")
    required_rules = {
        "optimizer": "adam",
        "checkpoints_include_unadapted": True,
        "checkpoint_rule": "strict_global_guard_minimum",
        "patience_rule": "consecutive_checks_without_new_global_minimum",
        "acceptance_rule": "best_adapted_vs_unadapted_baseline_margin",
        "rollback_if_guard_not_improved": True,
    }
    if any(adaptation.get(field) != value for field, value in required_rules.items()):
        raise ValueError("formal adaptation optimizer/guard rules are not exactly locked")
    return operators, split, adaptation


def benchmark_conditions_from_verified_seal(bindings: ResultBindings) -> tuple[object, ...]:
    """Construct the only formal C0-C3 condition objects from verified sealed bytes."""

    from safetta_mri.benchmark import BenchmarkCondition

    operators, _, _ = _formal_execution_sections(bindings)
    return tuple(
        BenchmarkCondition(
            condition_id=str(item["id"]),
            family=str(item["family"]),  # type: ignore[arg-type]
            effective_acceleration=float(item["effective_acceleration"]),
            acs_fraction=float(item["acs_fraction"]),
        )
        for item in operators
    )


def benchmark_protocol_from_verified_seal(bindings: ResultBindings) -> object:
    """Build a sealed-formal BenchmarkProtocol with no caller-overridable settings."""

    from safetta_mri.adaptation import GuardedAdaptationConfig
    from safetta_mri.benchmark import BenchmarkProtocol

    _, split, adaptation = _formal_execution_sections(bindings)
    ratios = split["outer_ratios"]
    if not isinstance(ratios, Mapping):  # pragma: no cover - checked above
        raise TypeError("outer ratios must be a mapping")
    guard = GuardedAdaptationConfig(
        max_steps=int(adaptation["max_steps"]),
        learning_rate=float(adaptation["learning_rate"]),
        latent_l2=float(adaptation["latent_l2"]),
        gradient_clip_norm=(
            None
            if adaptation["gradient_clip_norm"] is None
            else float(adaptation["gradient_clip_norm"])
        ),
        guard_check_every=int(adaptation["guard_check_every"]),
        guard_patience_checks=int(adaptation["guard_patience_checks"]),
        minimum_relative_guard_improvement=float(adaptation["minimum_relative_guard_improvement"]),
        rollback_if_guard_not_improved=bool(adaptation["rollback_if_guard_not_improved"]),
        epsilon=float(adaptation["epsilon"]),
    )
    return BenchmarkProtocol(
        config_sha256=bindings.protocol_config_sha256,
        protocol_sha256=bindings.protocol_document_sha256,
        implementation_sha256=bindings.implementation_manifest_sha256,
        execution_scope="sealed_formal",
        seal_sha256=bindings.seal_manifest_sha256,
        sensitivity_validation_sha256=bindings.sensitivity_validation_sha256,
        sensitivity_formal_use_approved=(
            bindings.sensitivity_validation["decision"] == "accepted"
            and bindings.sensitivity_validation["engineering_default_only"] is False
        ),
        adaptation=guard,
        requested_adaptation_slices=int(adaptation["slices_per_volume"]),
        adaptation_edge_fraction=float(adaptation["adaptation_edge_fraction"]),
        short_volume_policy=str(adaptation["short_volume_policy"]),  # type: ignore[arg-type]
        split_fractions=(
            float(ratios["theta"]),
            float(ratios["lambda_opt"]),
            float(ratios["gamma_guard"]),
        ),
        split_frequency_bands=int(split["frequency_bands"]),
        min_lambda_lines=int(split["minimum_lambda_lines"]),
        min_gamma_lines=int(split["minimum_gamma_lines"]),
    )


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _load_raw_outcomes_payload(payload: bytes) -> tuple[dict[str, object], ...]:
    if not payload:
        raise ValueError("raw outcome JSONL must not be empty")
    if not payload.endswith(b"\n"):
        raise ValueError("raw outcome JSONL is truncated: final line has no newline")
    records: list[dict[str, object]] = []
    run_ids: set[str] = set()
    keys: set[tuple[str, str, int, int, str]] = set()
    for line_number, raw_line in enumerate(payload.splitlines(), start=1):
        if not raw_line:
            raise ValueError(f"raw outcome JSONL contains a blank line at {line_number}")
        try:
            parsed = json.loads(
                raw_line,
                object_pairs_hook=_unique_object,
                parse_constant=_reject_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"raw outcome line {line_number} is invalid JSON") from exc
        if not isinstance(parsed, Mapping):
            raise ValueError(f"raw outcome line {line_number} must contain an object")
        validate_raw_outcome_record(parsed)
        run_id = str(parsed["run_id"])
        key = _design_key(parsed)
        if run_id in run_ids or key in keys:
            raise ValueError(f"raw outcomes contain a duplicate design cell at line {line_number}")
        run_ids.add(run_id)
        keys.add(key)
        records.append(dict(parsed))
    return tuple(records)


def load_raw_outcomes_jsonl(path: Path | str) -> tuple[dict[str, object], ...]:
    """Load complete JSON lines while rejecting blanks, truncation, duplicates, and NaN."""

    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError("raw outcome JSONL must be a non-symlink regular file")
    return _load_raw_outcomes_payload(source.read_bytes())


def _stable_acquisition_seed(base_seed: int, *identity: str) -> int:
    payload = json.dumps([base_seed, *identity], ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63)


def _tensor_sha256(tensor: object) -> str:
    import torch

    if not isinstance(tensor, torch.Tensor):
        raise TypeError("mask digest input must be a tensor")
    value = tensor.detach().resolve_conj().resolve_neg().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("ascii"))
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes(order="C"))
    return digest.hexdigest()


def _verify_acquisition_derivation(
    record: Mapping[str, object],
    *,
    operators: Sequence[Mapping[str, object]],
    split_config: Mapping[str, object],
) -> None:
    """Regenerate the sealed acquisition and partition from one outcome's design key."""

    if not any(field in record for field in _RAW_ACQUISITION_FIELDS):
        return
    from safetta_mri.masks import generate_cartesian_mask
    from safetta_mri.splits import split_cartesian_mask

    condition_id = str(record["condition_id"])
    matches = [item for item in operators if item["id"] == condition_id]
    if len(matches) != 1:
        raise ValueError("raw outcome condition_id is not a unique sealed test operator")
    condition = matches[0]
    metadata_record = record.get("mask_metadata")
    if not isinstance(metadata_record, Mapping):
        raise ValueError("raw outcome mask_metadata must be a mapping")
    width = metadata_record.get("width")
    if isinstance(width, bool) or not isinstance(width, int) or width < 2:
        raise ValueError("raw outcome mask_metadata.width must be an integer of at least two")
    mask_seed = int(record["mask_seed"])
    realized_seed = _stable_acquisition_seed(
        mask_seed,
        "formal-acquisition-mask-v1",
        str(record["volume_id"]),
        condition_id,
    )
    if record.get("realized_mask_seed") != realized_seed:
        raise ValueError("raw outcome realized_mask_seed is not protocol-derived")
    full_mask, metadata = generate_cartesian_mask(
        width,
        float(condition["effective_acceleration"]),
        float(condition["acs_fraction"]),
        realized_seed,
        family=str(condition["family"]),  # type: ignore[arg-type]
    )
    expected_metadata = metadata.as_dict()
    if dict(metadata_record) != expected_metadata:
        raise ValueError("raw outcome mask_metadata differs from the regenerated sealed mask")
    if record.get("acquisition_mask_sha256") != _tensor_sha256(full_mask):
        raise ValueError("raw outcome acquisition_mask_sha256 is not protocol-derived")
    ratios = split_config.get("outer_ratios")
    if not isinstance(ratios, Mapping):  # pragma: no cover - verified context proves this
        raise TypeError("sealed outer_ratios must be a mapping")
    split = split_cartesian_mask(
        full_mask.numpy(),
        volume_id=str(record["volume_id"]),
        condition_id=condition_id,
        mask_seed=mask_seed,
        acs_width=metadata.acs_count,
        fractions=(
            float(ratios["theta"]),
            float(ratios["lambda_opt"]),
            float(ratios["gamma_guard"]),
        ),
        n_frequency_bands=int(split_config["frequency_bands"]),
        min_lambda_lines=int(split_config["minimum_lambda_lines"]),
        min_gamma_lines=int(split_config["minimum_gamma_lines"]),
    )
    if record.get("split_seed") != split.seed:
        raise ValueError("raw outcome split_seed is not protocol-derived")
    split_counts = {
        "theta": int(split.theta.sum()),
        "lambda_opt": int(split.lambda_opt.sum()),
        "gamma_guard": int(split.gamma_guard.sum()),
    }
    if record.get("split_counts") != split_counts:
        raise ValueError("raw outcome split_counts differ from the regenerated partition")

    import torch

    theta = torch.from_numpy(split.theta.copy())
    lambda_mask = torch.from_numpy(split.lambda_opt.copy())
    gamma = torch.from_numpy(split.gamma_guard.copy())
    expected_partition_hash = canonical_config_hash(
        {
            "theta_sha256": _tensor_sha256(theta),
            "lambda_sha256": _tensor_sha256(lambda_mask),
            "gamma_sha256": _tensor_sha256(gamma),
            "split_seed": split.seed,
        }
    )
    if record.get("partition_sha256") != expected_partition_hash:
        raise ValueError("raw outcome partition_sha256 is not protocol-derived")


def _checkpoint_for(
    bindings: ResultBindings, *, training_seed: int, method: str
) -> Mapping[str, object]:
    matches = [
        item
        for item in bindings.source_checkpoints
        if item["seed"] == training_seed and method in item["methods"]  # type: ignore[operator]
    ]
    if len(matches) != 1:
        raise ValueError(
            f"no unique sealed source checkpoint for seed={training_seed}, method={method}"
        )
    return matches[0]


def _verify_outcome_binding(record: Mapping[str, object], bindings: ResultBindings) -> None:
    operators, split, adaptation_config = _formal_execution_sections(bindings)
    mirrors = {
        "config_sha256": bindings.protocol_config_sha256,
        "protocol_sha256": bindings.protocol_document_sha256,
        "implementation_sha256": bindings.implementation_manifest_sha256,
        "environment_snapshot_sha256": bindings.environment_snapshot_sha256,
    }
    for field, expected in mirrors.items():
        if record.get(field) != expected:
            raise ValueError(f"raw outcome {field} does not match the sealed result context")
    formal_mirrors = {
        "execution_scope": "sealed_formal",
        "seal_sha256": bindings.seal_manifest_sha256,
        "sensitivity_validation_sha256": bindings.sensitivity_validation_sha256,
        "sensitivity_formal_use_approved": True,
        "normalization_unit": "slice_within_acquisition_volume",
    }
    for field, expected in formal_mirrors.items():
        if record.get(field) != expected:
            raise ValueError(f"raw outcome {field} is not valid for sealed formal execution")
    _verify_acquisition_derivation(record, operators=operators, split_config=split)
    key = _design_key(record)
    checkpoint = _checkpoint_for(bindings, training_seed=key[3], method=key[4])
    for field in ("checkpoint_artifact_sha256", "checkpoint_state_sha256"):
        if record.get(field) != checkpoint[field]:
            raise ValueError(f"raw outcome {field} is not in the sealed checkpoint manifest")
    sensitivity = bindings.sensitivity_validation
    if record.get("sensitivity_estimator_id") != sensitivity["estimator_id"]:
        raise ValueError("raw outcome sensitivity estimator is not the sealed validated estimator")
    planned_role = bindings.slice_roles[key[0]]
    if "slice_role_sha256" in record:
        comparisons = {
            "slice_selector_version": "selector_version",
            "slice_role_sha256": "slice_role_sha256",
            "adaptation_indices": "adaptation_indices",
            "non_adaptation_indices": "non_adaptation_indices",
            "primary_evaluation_indices": "primary_evaluation_indices",
        }
        for outcome_field, planned_field in comparisons.items():
            if record.get(outcome_field) != planned_role[planned_field]:
                raise ValueError(f"raw outcome {outcome_field} differs from the sealed slice roles")
        from safetta_mri.slice_selection import select_adaptation_slices

        selection = select_adaptation_slices(
            int(planned_role["n_slices"]),
            requested=int(adaptation_config["slices_per_volume"]),
            edge_fraction=float(adaptation_config["adaptation_edge_fraction"]),
            short_volume_policy=str(adaptation_config["short_volume_policy"]),  # type: ignore[arg-type]
        )
        if (
            record.get("short_volume_used_all_eligible")
            is not selection.short_volume_used_all_eligible
        ):
            raise ValueError("raw outcome short-volume flag differs from the sealed selector")


def validate_raw_outcome_against_bindings(
    record: Mapping[str, object], bindings: ResultBindings
) -> None:
    """Prove one raw outcome is both schema-valid and an exact sealed design cell."""

    if not isinstance(bindings, ResultBindings):
        raise TypeError("bindings must be verified ResultBindings")
    _assert_bindings_integrity(bindings)
    validate_raw_outcome_record(record)
    key = _design_key(record)
    planned_keys = {_design_key(cell) for cell in bindings.planned_cells}
    if key not in planned_keys:
        raise ValueError("raw outcome is not a cell in the sealed planned grid")
    _verify_outcome_binding(record, bindings)


def _terminal_cell(
    record: Mapping[str, object], planned: Mapping[str, object], bindings: ResultBindings
) -> dict[str, object]:
    raw_status = str(record["status"])
    status = "completed" if raw_status in {"completed", "completed_with_fallback"} else "failed"
    fallback = raw_status == "completed_with_fallback"
    sensitivity = bindings.sensitivity_validation
    if status == "completed" and (
        sensitivity["decision"] != "accepted"
        or sensitivity["engineering_default_only"] is not False
    ):
        raise ValueError(
            "completed results cannot be formalized without an accepted exact sensitivity "
            "validation and engineering_default_only=false"
        )
    return {
        **{field: record[field] for field in DESIGN_KEYS},
        "slice_role_sha256": planned["slice_role_sha256"],
        "status": status,
        "failure_reason": record["failure_reason"] if status == "failed" else None,
        "fallback_used": fallback,
        "fallback_description": PLANNED_FALLBACK_DESCRIPTION if fallback else None,
        "estimator_id": record["sensitivity_estimator_id"],
        "sensitivity_validation_sha256": bindings.sensitivity_validation_sha256,
        "sensitivity_validation_decision": sensitivity["decision"],
        "engineering_default_only": sensitivity["engineering_default_only"],
    }


def _metric_row(record: Mapping[str, object]) -> dict[str, object]:
    metric = record["metrics"]
    if not isinstance(metric, Mapping):  # pragma: no cover - raw validator proves this
        raise TypeError("completed outcome metrics must be a mapping")
    nmse = float(metric["nmse"])
    if nmse <= 0.0:
        raise ValueError(
            "confirmatory NMSE must be strictly positive; perfect reconstruction is preserved "
            "as psnr_db=null plus its flag in the ledger but makes CSV analysis not evaluable"
        )
    return {
        **{field: record[field] for field in DESIGN_KEYS},
        "nmse": nmse,
        "psnr_db": metric["psnr_db"],
        "psnr_is_positive_infinity": metric["psnr_is_positive_infinity"],
        "ssim": metric["ssim"],
        "missing_k_nmse": metric["missing_k_nmse"],
        "data_range": metric["data_range"],
        "n_slices": metric["n_slices"],
        "nmse_is_zero": metric["nmse_is_zero"],
        "slice_role_sha256": metric["slice_role_sha256"],
        "endpoint_slice_scope": "full_volume_all_slices",
    }


def _positive_memory(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"{field} must be a positive GPU byte count; CPU/unavailable peak memory is "
            "fail-closed and cannot enter the formal resources CSV"
        )
    return value


def _resource_row(
    record: Mapping[str, object],
    by_key: Mapping[tuple[str, str, int, int, str], Mapping[str, object]],
) -> dict[str, object]:
    key = _design_key(record)
    method = key[4]
    peak = _positive_memory(record.get("peak_memory_bytes"), "peak_memory_bytes")
    if method not in ADAPTED_METHODS:
        adaptation_seconds = 0.0
        frozen_seconds = _finite(
            record.get("frozen_inference_seconds"), "frozen_inference_seconds", minimum=0.0
        )
        if record.get("final_inference_seconds") != record.get("frozen_inference_seconds"):
            raise ValueError("frozen final and frozen inference timings must be identical")
        frozen_peak = peak
        terminal = "frozen"
    else:
        adaptation_seconds = _finite(
            record.get("adaptation_seconds"), "adaptation_seconds", minimum=0.0
        )
        pair_key = (*key[:4], FROZEN_PAIR[method])
        frozen = by_key.get(pair_key)
        if frozen is None or frozen.get("status") != "completed":
            raise ValueError("adapted resource row requires its completed paired frozen outcome")
        frozen_seconds = _finite(
            frozen.get("frozen_inference_seconds"),
            "paired frozen_inference_seconds",
            minimum=0.0,
        )
        frozen_peak = _positive_memory(
            frozen.get("peak_memory_bytes"), "paired frozen peak_memory_bytes"
        )
        if record.get("frozen_peak_memory_bytes_denominator") != frozen_peak:
            raise ValueError("adapted memory denominator differs from the paired frozen outcome")
        if record["status"] == "completed_with_fallback":
            if record.get("metrics") != frozen.get("metrics"):
                raise ValueError("fallback metrics must be the exact paired frozen deployment")
            if record.get("frozen_inference_seconds") != frozen_seconds:
                raise ValueError("fallback frozen inference time differs from its deployed pair")
            terminal = "frozen_fallback"
        else:
            terminal = "adapted"
    return {
        **{field: record[field] for field in DESIGN_KEYS},
        "adaptation_seconds": adaptation_seconds,
        "frozen_inference_seconds": frozen_seconds,
        "peak_memory_bytes": peak,
        "frozen_peak_memory_bytes": frozen_peak,
        "terminal_status": terminal,
        "fallback_used": record["status"] == "completed_with_fallback",
    }


def _materialized_timestamp(value: datetime | None) -> str:
    timestamp = datetime.now(UTC) if value is None else value
    if not isinstance(timestamp, datetime) or timestamp.tzinfo is None:
        raise ValueError("materialized_at must be a timezone-aware datetime")
    if timestamp.utcoffset() != UTC.utcoffset(timestamp):
        raise ValueError("materialized_at must use UTC")
    return timestamp.astimezone(UTC).isoformat(timespec="microseconds")


def build_terminal_run_record(
    *,
    outcome: Mapping[str, object],
    terminal_cell: Mapping[str, object],
    bindings: ResultBindings,
    materialized_at_utc: str,
) -> dict[str, object]:
    """Wrap a raw outcome losslessly in append_run_record schema v2."""

    checkpoint = _checkpoint_for(
        bindings,
        training_seed=int(outcome["training_seed"]),
        method=str(outcome["method"]),
    )
    binding = {
        **bindings.shared_hashes(),
        "checkpoint_artifact_sha256": checkpoint["checkpoint_artifact_sha256"],
        "checkpoint_state_sha256": checkpoint["checkpoint_state_sha256"],
    }
    record = {
        "schema_version": 2,
        "record_type": "safetta_mri_terminal_run",
        "materialized_at_utc": materialized_at_utc,
        "run_id": outcome["run_id"],
        **{field: outcome[field] for field in DESIGN_KEYS},
        "slice_role_sha256": terminal_cell["slice_role_sha256"],
        "status": terminal_cell["status"],
        "failure_reason": terminal_cell["failure_reason"],
        "fallback_used": terminal_cell["fallback_used"],
        "fallback_description": terminal_cell["fallback_description"],
        "estimator_id": terminal_cell["estimator_id"],
        "sensitivity_validation_decision": terminal_cell["sensitivity_validation_decision"],
        "engineering_default_only": terminal_cell["engineering_default_only"],
        "binding": binding,
        "outcome": dict(outcome),
    }
    validate_run_record(record)
    return record


def materialize_results(
    outcomes: Sequence[Mapping[str, object]],
    *,
    bindings: ResultBindings,
    materialized_at: datetime | None = None,
) -> MaterializedResults:
    """Build terminal/ledger/CSV artifacts after proving exact planned-grid coverage."""

    if not isinstance(bindings, ResultBindings):
        raise TypeError("bindings must be a verified ResultBindings value")
    _assert_bindings_integrity(bindings)
    if not isinstance(outcomes, Sequence) or isinstance(outcomes, (str, bytes, bytearray)):
        raise TypeError("outcomes must be a sequence of raw mappings")
    planned_by_key = {_design_key(cell): cell for cell in bindings.planned_cells}
    by_key: dict[tuple[str, str, int, int, str], Mapping[str, object]] = {}
    run_ids: set[str] = set()
    for record in outcomes:
        validate_raw_outcome_record(record)
        key = _design_key(record)
        if key in by_key or str(record["run_id"]) in run_ids:
            raise ValueError(f"duplicate raw outcome for planned cell {key}")
        by_key[key] = record
        run_ids.add(str(record["run_id"]))
    if set(by_key) != set(planned_by_key):
        raise ValueError(
            "raw outcomes must exactly cover the sealed planned grid; "
            f"missing={len(set(planned_by_key) - set(by_key))}, "
            f"unexpected={len(set(by_key) - set(planned_by_key))}"
        )
    ordered_keys = [_design_key(cell) for cell in bindings.planned_cells]
    for key in ordered_keys:
        record = by_key[key]
        _verify_outcome_binding(record, bindings)
        planned = planned_by_key[key]
        if planned["slice_role_sha256"] != bindings.slice_roles[key[0]]["slice_role_sha256"]:
            raise ValueError("planned cell slice-role hash changed after binding verification")

    # Prove the paired methods reused one acquisition/partition whenever those values exist.
    shared_fields = (
        "realized_mask_seed",
        "split_seed",
        "acquisition_mask_sha256",
        "partition_sha256",
        "slice_role_sha256",
    )
    acquisition_groups: dict[tuple[str, str, int, int], list[Mapping[str, object]]] = {}
    for key, record in by_key.items():
        acquisition_groups.setdefault(key[:4], []).append(record)
    for group_key, records in acquisition_groups.items():
        for field in shared_fields:
            present = [record[field] for record in records if field in record]
            if present and (len(present) != len(records) or len(set(present)) != 1):
                raise ValueError(f"paired outcomes disagree on {field} for cell group {group_key}")

    timestamp = _materialized_timestamp(materialized_at)
    cells: list[dict[str, object]] = []
    ledger: list[dict[str, object]] = []
    metrics: list[dict[str, object]] = []
    resources: list[dict[str, object]] = []
    for key in ordered_keys:
        raw = by_key[key]
        cell = _terminal_cell(raw, planned_by_key[key], bindings)
        _exact_fields(cell, set(TERMINAL_CELL_FIELDS), "terminal cell")
        cells.append(cell)
        ledger.append(
            build_terminal_run_record(
                outcome=raw,
                terminal_cell=cell,
                bindings=bindings,
                materialized_at_utc=timestamp,
            )
        )
        if cell["status"] == "completed":
            metrics.append(_metric_row(raw))
            resources.append(_resource_row(raw, by_key))
    terminal_manifest = {
        "schema_version": 1,
        "design_id": bindings.design_id,
        **bindings.shared_hashes(),
        "analysis_unit": bindings.analysis_unit,
        "patient_disjointness": bindings.patient_disjointness,
        "patient_disjoint_limitation": bindings.patient_disjoint_limitation,
        "cells": cells,
    }
    canonical_config_bytes(terminal_manifest)
    return MaterializedResults(
        terminal_manifest=terminal_manifest,
        ledger_records=tuple(ledger),
        metric_rows=tuple(metrics),
        resource_rows=tuple(resources),
    )


def _csv_bytes(rows: Sequence[Mapping[str, object]], columns: Sequence[str]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output, fieldnames=list(columns), extrasaction="raise", lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        if set(row) != set(columns):
            raise ValueError("CSV row fields do not match the frozen column contract")
        encoded = {
            key: (
                "true"
                if value is True
                else "false"
                if value is False
                else ""
                if value is None
                else value
            )
            for key, value in row.items()
        }
        writer.writerow(encoded)
    return output.getvalue().encode("utf-8")


def _materialized_payloads(results: MaterializedResults) -> dict[str, bytes]:
    terminal = (
        json.dumps(results.terminal_manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    ledger_lines: list[bytes] = []
    for record in results.ledger_records:
        validate_run_record(record)
        ledger_lines.append(canonical_config_bytes(dict(record)) + b"\n")
    if not ledger_lines:
        raise ValueError("formal result ledger must contain at least one terminal record")
    return {
        "terminal_manifest": terminal,
        "ledger": b"".join(ledger_lines),
        "metrics": _csv_bytes(results.metric_rows, METRIC_COLUMNS),
        "resources": _csv_bytes(results.resource_rows, RESOURCE_COLUMNS),
    }


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _artifact_binding(payload: bytes) -> dict[str, object]:
    return {"sha256": _sha256_bytes(payload), "size_bytes": len(payload)}


def _ledger_materialized_at(results: MaterializedResults) -> tuple[str, datetime]:
    timestamps = {record.get("materialized_at_utc") for record in results.ledger_records}
    if len(timestamps) != 1:
        raise ValueError("all terminal ledger records must use one materialized_at_utc")
    timestamp = next(iter(timestamps))
    if not isinstance(timestamp, str):
        raise ValueError("terminal ledger materialized_at_utc must be a string")
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("terminal ledger materialized_at_utc must be valid ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError("terminal ledger materialized_at_utc must use UTC")
    if _materialized_timestamp(parsed) != timestamp:
        raise ValueError("terminal ledger materialized_at_utc is not canonically encoded")
    return timestamp, parsed


def _build_result_bundle_manifest(
    *,
    bindings: ResultBindings,
    raw_payload: bytes,
    result_payloads: Mapping[str, bytes],
    materialized_at_utc: str,
) -> dict[str, object]:
    _assert_bindings_integrity(bindings)
    if set(result_payloads) != set(RESULT_BUNDLE_ARTIFACT_ROLES) - {"raw_outcomes"}:
        raise ValueError(
            "materialized result payload roles do not match the frozen bundle contract"
        )
    payload: dict[str, object] = {
        "schema_version": 1,
        "design_id": bindings.design_id,
        **bindings.shared_hashes(),
        "execution_config_sha256": bindings.execution_config_sha256,
        "verified_context_sha256": bindings.verified_context_sha256,
        "materialized_at_utc": materialized_at_utc,
        "artifacts": {
            "raw_outcomes": _artifact_binding(raw_payload),
            **{
                role: _artifact_binding(result_payloads[role])
                for role in RESULT_BUNDLE_ARTIFACT_ROLES
                if role != "raw_outcomes"
            },
        },
    }
    payload["bundle_manifest_sha256"] = canonical_config_hash(payload)
    return payload


def validate_result_bundle_manifest(
    manifest: Mapping[str, object], bindings: ResultBindings
) -> dict[str, object]:
    """Validate one path-free result-bundle manifest against verified sealed context."""

    _assert_bindings_integrity(bindings)
    expected_fields = {
        "schema_version",
        "design_id",
        *bindings.shared_hashes(),
        "execution_config_sha256",
        "verified_context_sha256",
        "materialized_at_utc",
        "artifacts",
        "bundle_manifest_sha256",
    }
    _exact_fields(manifest, expected_fields, "result-bundle manifest")
    if manifest.get("schema_version") != 1:
        raise ValueError("result-bundle manifest schema_version must equal 1")
    if manifest.get("design_id") != bindings.design_id:
        raise ValueError("result-bundle design_id does not match the verified result context")
    context = {
        **bindings.shared_hashes(),
        "execution_config_sha256": bindings.execution_config_sha256,
        "verified_context_sha256": bindings.verified_context_sha256,
    }
    for field, expected in context.items():
        if manifest.get(field) != expected:
            raise ValueError(f"result-bundle {field} does not match the verified result context")
    timestamp = manifest.get("materialized_at_utc")
    if not isinstance(timestamp, str):
        raise ValueError("result-bundle materialized_at_utc must be a string")
    try:
        parsed_timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("result-bundle materialized_at_utc must be valid ISO-8601") from exc
    if (
        parsed_timestamp.tzinfo is None
        or parsed_timestamp.utcoffset() != UTC.utcoffset(parsed_timestamp)
        or _materialized_timestamp(parsed_timestamp) != timestamp
    ):
        raise ValueError("result-bundle materialized_at_utc must be canonical UTC")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise ValueError("result-bundle artifacts must be a mapping")
    _exact_fields(artifacts, set(RESULT_BUNDLE_ARTIFACT_ROLES), "result-bundle artifacts")
    normalized_artifacts: dict[str, dict[str, object]] = {}
    for role in RESULT_BUNDLE_ARTIFACT_ROLES:
        record = artifacts.get(role)
        if not isinstance(record, Mapping):
            raise ValueError(f"result-bundle artifact {role} must be a mapping")
        _exact_fields(record, {"sha256", "size_bytes"}, f"result-bundle artifact {role}")
        digest = _hash(record.get("sha256"), f"result-bundle artifact {role}.sha256")
        size = record.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"result-bundle artifact {role}.size_bytes must be positive")
        normalized_artifacts[role] = {"sha256": digest, "size_bytes": size}
    claimed_digest = _hash(
        manifest.get("bundle_manifest_sha256"), "result-bundle bundle_manifest_sha256"
    )
    digest_payload = dict(manifest)
    digest_payload.pop("bundle_manifest_sha256")
    if canonical_config_hash(digest_payload) != claimed_digest:
        raise ValueError("result-bundle internal canonical digest is invalid")
    return {
        **dict(manifest),
        "artifacts": normalized_artifacts,
        "materialized_at_utc": timestamp,
    }


def _strict_json_mapping_bytes(payload: bytes, *, label: str) -> dict[str, object]:
    if not payload or not payload.endswith(b"\n"):
        raise ValueError(f"{label} must be non-empty and end with one complete JSON line")
    try:
        parsed = json.loads(
            payload,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"{label} is invalid JSON") from exc
    if not isinstance(parsed, Mapping):
        raise ValueError(f"{label} must contain one mapping object")
    return dict(parsed)


def _new_path_within_root(path: Path | str, root: Path, label: str) -> Path:
    candidate = Path(path)
    if candidate.is_symlink():
        raise ValueError(f"{label} must not be a symlink")
    resolved = candidate.resolve(strict=False)
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} must be under project_root") from exc
    if not relative.parts:
        raise ValueError(f"{label} must be below project_root")
    return resolved


def _verify_artifact_record(payload: bytes, record: Mapping[str, object], *, role: str) -> None:
    if len(payload) != record["size_bytes"]:
        raise ValueError(f"result-bundle {role} byte count does not match the exact artifact")
    if _sha256_bytes(payload) != record["sha256"]:
        raise ValueError(f"result-bundle {role} SHA-256 does not match the exact artifact")


def verify_materialized_result_bundle(
    *,
    project_root: Path | str,
    bindings: ResultBindings,
    result_bundle_path: Path | str,
    raw_outcomes_path: Path | str,
    terminal_manifest_path: Path | str,
    ledger_path: Path | str,
    metrics_path: Path | str,
    resources_path: Path | str,
) -> dict[str, object]:
    """Verify and independently rematerialize every exact byte in a formal result bundle."""

    if not isinstance(bindings, ResultBindings):
        raise TypeError("bindings must be verified ResultBindings")
    _assert_bindings_integrity(bindings)
    root = Path(project_root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    paths = {
        "result_bundle": _within_root(result_bundle_path, root, "result_bundle"),
        "raw_outcomes": _within_root(raw_outcomes_path, root, "raw_outcomes"),
        "terminal_manifest": _within_root(terminal_manifest_path, root, "terminal_manifest"),
        "ledger": _within_root(ledger_path, root, "ledger"),
        "metrics": _within_root(metrics_path, root, "metrics"),
        "resources": _within_root(resources_path, root, "resources"),
    }
    if len(set(paths.values())) != len(paths):
        raise ValueError("result-bundle inputs must be distinct regular files")
    bundle_payload = paths["result_bundle"].read_bytes()
    bundle = validate_result_bundle_manifest(
        _strict_json_mapping_bytes(bundle_payload, label="result-bundle manifest"), bindings
    )
    artifacts = bundle["artifacts"]
    if not isinstance(artifacts, Mapping):  # pragma: no cover - normalized above
        raise TypeError("validated result-bundle artifacts must be a mapping")
    exact_payloads = {role: paths[role].read_bytes() for role in RESULT_BUNDLE_ARTIFACT_ROLES}
    for role, payload in exact_payloads.items():
        record = artifacts[role]
        if not isinstance(record, Mapping):  # pragma: no cover - normalized above
            raise TypeError("validated result-bundle artifact record must be a mapping")
        _verify_artifact_record(payload, record, role=role)

    raw_records = _load_raw_outcomes_payload(exact_payloads["raw_outcomes"])
    timestamp = str(bundle["materialized_at_utc"])
    parsed_timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    rematerialized = materialize_results(
        raw_records,
        bindings=bindings,
        materialized_at=parsed_timestamp,
    )
    expected_payloads = _materialized_payloads(rematerialized)
    for role, expected in expected_payloads.items():
        if exact_payloads[role] != expected:
            raise ValueError(
                f"result-bundle {role} bytes differ from independent raw-outcome rematerialization"
            )
    expected_bundle = _build_result_bundle_manifest(
        bindings=bindings,
        raw_payload=exact_payloads["raw_outcomes"],
        result_payloads=expected_payloads,
        materialized_at_utc=timestamp,
    )
    if bundle != expected_bundle:
        raise ValueError("result-bundle manifest differs from independent rematerialization")
    return bundle


def _write_temp(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("xb") as handle:
        written = handle.write(payload)
        if written != len(payload):
            raise OSError(f"short temporary write for {path.name}")
        handle.flush()
        os.fsync(handle.fileno())
    return temporary


def publish_materialized_results(
    results: MaterializedResults,
    *,
    project_root: Path | str,
    bindings: ResultBindings,
    raw_outcomes_path: Path | str,
    result_bundle_path: Path | str,
    terminal_manifest_path: Path | str,
    ledger_path: Path | str,
    metrics_path: Path | str,
    resources_path: Path | str,
) -> dict[str, object]:
    """Transactionally publish four derived artifacts and their immutable result bundle."""

    if not isinstance(results, MaterializedResults):
        raise TypeError("results must be MaterializedResults")
    if not isinstance(bindings, ResultBindings):
        raise TypeError("bindings must be verified ResultBindings")
    _assert_bindings_integrity(bindings)
    root = Path(project_root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    raw_path = _within_root(raw_outcomes_path, root, "raw_outcomes")
    targets = [
        _new_path_within_root(terminal_manifest_path, root, "terminal_manifest"),
        _new_path_within_root(ledger_path, root, "ledger"),
        _new_path_within_root(metrics_path, root, "metrics"),
        _new_path_within_root(resources_path, root, "resources"),
        _new_path_within_root(result_bundle_path, root, "result_bundle"),
    ]
    if len(set([raw_path, *targets])) != 6:
        raise ValueError("raw, terminal, ledger, metrics, resources, and bundle paths must differ")
    if any(path.exists() or path.is_symlink() for path in targets):
        raise FileExistsError("formal result outputs are immutable and must not already exist")
    raw_payload = raw_path.read_bytes()
    raw_records = _load_raw_outcomes_payload(raw_payload)
    timestamp, parsed_timestamp = _ledger_materialized_at(results)
    independently_materialized = materialize_results(
        raw_records,
        bindings=bindings,
        materialized_at=parsed_timestamp,
    )
    if independently_materialized != results:
        raise ValueError("in-memory results differ from independent raw-outcome rematerialization")
    result_payloads = _materialized_payloads(independently_materialized)
    bundle = _build_result_bundle_manifest(
        bindings=bindings,
        raw_payload=raw_payload,
        result_payloads=result_payloads,
        materialized_at_utc=timestamp,
    )
    bundle_payload = (
        json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    payloads = [
        result_payloads["terminal_manifest"],
        result_payloads["ledger"],
        result_payloads["metrics"],
        result_payloads["resources"],
        bundle_payload,
    ]
    temporary: list[Path] = []
    published: list[Path] = []
    try:
        for target, payload in zip(targets, payloads, strict=True):
            temporary.append(_write_temp(target, payload))
        for temp, target in zip(temporary, targets, strict=True):
            os.link(temp, target)
            published.append(target)
    except Exception:
        for path in published:
            path.unlink(missing_ok=True)
        raise
    finally:
        for temp in temporary:
            temp.unlink(missing_ok=True)
    return bundle
