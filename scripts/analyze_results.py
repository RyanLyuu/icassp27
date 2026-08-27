"""Run the protocol-locked SafeTTA-MRI confirmatory analysis.

The command requires a verified seal, the immutable planned grid, and a transactional
result-bundle manifest. It independently rematerializes terminal, ledger, metric, and
resource bytes from the bound raw outcomes before any confirmatory calculation.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from safetta_mri.provenance import (
    canonical_config_hash,
    validate_data_governance_attestation,
    validate_data_split_manifest,
    validate_sensitivity_validation_manifest,
)
from safetta_mri.results import verify_materialized_result_bundle, verify_result_bindings
from safetta_mri.slice_selection import SLICE_SELECTOR_VERSION
from safetta_mri.statistics import (
    ANALYSIS_VERSION,
    FIXED_SEED_BOOTSTRAP_SCHEME,
    FIXED_SEED_INFERENTIAL_POPULATION,
    FIXED_SEED_ROLE,
    evaluate_minimum_improvement_gate,
    evaluate_no_harm_gate,
    factorial_interaction_log_ratios,
    holm_adjust,
    paired_sign_flip_pvalue,
    paired_volume_log_ratios,
    studentized_wild_bootstrap_pvalue,
    summarize_factorial_interaction,
    summarize_paired_nmse,
    validate_metric_rows,
)

EXPECTED_DESIGN_SCHEMA_VERSION = 3
DESIGN_KEYS = ("volume_id", "condition_id", "mask_seed", "training_seed", "method")
PLANNED_CELL_FIELDS = (*DESIGN_KEYS, "slice_role_sha256")
TERMINAL_CELL_FIELDS = (
    *PLANNED_CELL_FIELDS,
    "status",
    "failure_reason",
    "fallback_used",
    "fallback_description",
    "estimator_id",
    "sensitivity_validation_sha256",
    "sensitivity_validation_decision",
    "engineering_default_only",
)
ALLOWED_STATUSES = frozenset({"completed", "failed", "pending"})
LOCKED_MULTIPLICITY_FAMILY = ("P_vs_B5", "P_vs_B4", "factorial_interaction")
LOCKED_ANALYSIS_UNIT = "acquisition_volume"
LOCKED_PATIENT_DISJOINTNESS = "unverified_without_authorized_grouping_key"
RESOURCE_COLUMNS = (
    *DESIGN_KEYS,
    "adaptation_seconds",
    "frozen_inference_seconds",
    "peak_memory_bytes",
    "frozen_peak_memory_bytes",
    "terminal_status",
    "fallback_used",
)
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_IDENTIFIER_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")


def _nonempty_unique_strings(values: object, *, field: str) -> tuple[str, ...]:
    if not isinstance(values, list) or not values:
        raise ValueError(f"expected-design {field} must be a non-empty list")
    normalized = tuple(str(value).strip() for value in values)
    if any(_IDENTIFIER_PATTERN.fullmatch(value) is None for value in normalized):
        raise ValueError(f"expected-design {field} must contain path-free identifiers")
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"expected-design {field} must contain unique identifiers")
    return normalized


def _unique_integer_list(values: object, *, field: str) -> tuple[int, ...]:
    if not isinstance(values, list) or not values:
        raise ValueError(f"expected-design {field} must be a non-empty list")
    if any(isinstance(value, bool) for value in values):
        raise ValueError(f"expected-design {field} must contain integers, not booleans")
    numeric = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(numeric)) or not np.all(np.equal(numeric, np.floor(numeric))):
        raise ValueError(f"expected-design {field} must contain finite integers")
    result = tuple(int(value) for value in numeric)
    if len(result) != len(set(result)):
        raise ValueError(f"expected-design {field} must contain unique values")
    return result


def build_expected_design(
    *,
    design_id: str,
    volume_ids: Sequence[str],
    condition_ids: Sequence[str],
    mask_seeds: Sequence[int],
    training_seeds: Sequence[int],
    method_ids: Sequence[str],
    slice_role_manifest_sha256: str,
    slice_role_sha256_by_volume: Mapping[str, str],
) -> dict[str, object]:
    """Build the immutable, pre-run Cartesian grid without terminal outcomes."""
    volumes = tuple(str(value) for value in volume_ids)
    conditions = tuple(str(value) for value in condition_ids)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in mask_seeds):
        raise ValueError("mask_seeds must contain integers")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in training_seeds):
        raise ValueError("training_seeds must contain integers")
    masks = tuple(mask_seeds)
    seeds = tuple(training_seeds)
    methods = tuple(str(value) for value in method_ids)
    if not all((design_id.strip(), volumes, conditions, masks, seeds, methods)):
        raise ValueError("all expected-design dimensions must be non-empty")
    if _IDENTIFIER_PATTERN.fullmatch(design_id.strip()) is None:
        raise ValueError("design_id must be a path-free identifier")
    for field, values in (
        ("volume_ids", volumes),
        ("condition_ids", conditions),
        ("method_ids", methods),
    ):
        if any(_IDENTIFIER_PATTERN.fullmatch(value) is None for value in values):
            raise ValueError(f"{field} must contain path-free identifiers")
    if _SHA256_PATTERN.fullmatch(slice_role_manifest_sha256) is None:
        raise ValueError("slice_role_manifest_sha256 must be a lowercase SHA-256 digest")
    normalized_slice_hashes = {
        str(volume): str(digest) for volume, digest in slice_role_sha256_by_volume.items()
    }
    if set(normalized_slice_hashes) != set(volumes):
        raise ValueError("slice_role_sha256_by_volume must exactly cover volume_ids")
    if any(_SHA256_PATTERN.fullmatch(value) is None for value in normalized_slice_hashes.values()):
        raise ValueError("every per-volume slice-role hash must be a lowercase SHA-256 digest")
    dimensions = (volumes, conditions, masks, seeds, methods)
    if any(len(values) != len(set(values)) for values in dimensions):
        raise ValueError("expected-design dimensions must contain unique values")

    cells = []
    for volume, condition, mask_seed, training_seed, method in product(*dimensions):
        cells.append(
            {
                "volume_id": volume,
                "condition_id": condition,
                "mask_seed": mask_seed,
                "training_seed": training_seed,
                "method": method,
                "slice_role_sha256": normalized_slice_hashes[volume],
            }
        )
    return {
        "schema_version": EXPECTED_DESIGN_SCHEMA_VERSION,
        "design_id": design_id,
        "slice_role_manifest_sha256": slice_role_manifest_sha256,
        "volume_ids": list(volumes),
        "condition_ids": list(conditions),
        "mask_seeds": list(masks),
        "training_seeds": list(seeds),
        "method_ids": list(methods),
        "cells": cells,
    }


def _protocol_design(protocol: Mapping[str, Any]) -> dict[str, object]:
    try:
        methods = tuple(str(item["id"]) for item in protocol["factorial_methods"])
        conditions = tuple(str(item["id"]) for item in protocol["test_operators"])
        confirmatory = protocol["confirmatory_analysis"]
        primary_conditions = tuple(str(value) for value in confirmatory["primary_conditions"])
        randomness = protocol.get("randomness", {})
        if not isinstance(randomness, Mapping):
            raise TypeError("randomness must be a mapping")
        training_seed_spec = randomness.get("training_seeds", confirmatory.get("training_seeds"))
        mask_seed_spec = randomness.get("evaluation_mask_seeds")
        comparisons = tuple(
            (str(item["method"]), str(item["reference"]))
            for item in confirmatory["comparisons"]
            if "method" in item and "reference" in item
        )
        secondary_comparisons = tuple(
            (str(item["method"]), str(item["reference"]))
            for item in confirmatory["secondary_comparisons"]
            if "method" in item and "reference" in item
        )
        interaction = confirmatory["interaction"]
        multiplicity_family = tuple(str(value) for value in confirmatory["multiplicity_family"])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"protocol is missing a required locked analysis field: {exc}") from exc
    _material_harm_policy(protocol)
    if len(methods) != len(set(methods)) or len(conditions) != len(set(conditions)):
        raise ValueError("protocol method and condition identifiers must be unique")
    required_factorial_methods = {"B3", "B4", "B5", "P"}
    if not required_factorial_methods.issubset(methods):
        raise ValueError(
            "protocol factorial methods must include B3, B4, B5, and P for the locked interaction"
        )
    if not set(primary_conditions).issubset(conditions):
        raise ValueError("protocol primary_conditions must be declared test operators")
    if confirmatory.get("analysis_unit") != LOCKED_ANALYSIS_UNIT:
        raise ValueError("protocol analysis_unit must be acquisition_volume")
    if confirmatory.get("patient_disjointness") != LOCKED_PATIENT_DISJOINTNESS:
        raise ValueError(
            "protocol patient_disjointness must preserve the unverified grouping limitation"
        )
    if any(method not in methods or reference not in methods for method, reference in comparisons):
        raise ValueError("protocol comparisons must use locked factorial methods")
    if comparisons != (("P", "B5"), ("P", "B4")):
        raise ValueError("protocol comparisons must exactly equal P-vs-B5 and P-vs-B4")
    if secondary_comparisons != (("B5", "B3"),):
        raise ValueError("protocol secondary_comparisons must exactly equal B5-vs-B3")
    if not isinstance(interaction, Mapping) or {
        "id": interaction.get("id"),
        "formula": interaction.get("formula"),
        "scale": interaction.get("scale"),
        "beneficial_direction": interaction.get("beneficial_direction"),
    } != {
        "id": "factorial_interaction",
        "formula": "(P-B5)-(B4-B3)",
        "scale": "log_nmse",
        "beneficial_direction": "negative",
    }:
        raise ValueError(
            "protocol interaction must lock factorial_interaction=(P-B5)-(B4-B3) "
            "on log_nmse with negative beneficial direction"
        )
    fixed_seed_contract = {
        "bootstrap": "fixed_seed_volume_only_after_seed_averaging",
        "training_seed_role": "fixed_prespecified_algorithmic_replicates",
        "pvalue_method": "studentized_wild_bootstrap",
        "pvalue_sidedness": "two_sided",
        "inferential_population": (
            "acquisition_volume_population_conditional_on_fixed_training_checkpoints"
        ),
        "sign_flip_role": "symmetry_dependent_sensitivity_only",
    }
    for field, expected in fixed_seed_contract.items():
        if confirmatory.get(field) != expected:
            raise ValueError(f"protocol {field} must equal {expected}")
    if confirmatory.get("multiplicity") != "holm":
        raise ValueError("protocol multiplicity must be holm")
    if multiplicity_family != LOCKED_MULTIPLICITY_FAMILY:
        raise ValueError(
            f"protocol multiplicity_family must exactly equal {list(LOCKED_MULTIPLICITY_FAMILY)}"
        )
    if confirmatory.get("missing_cell_policy") not in (None, "not_evaluable"):
        raise ValueError("protocol missing_cell_policy must be not_evaluable")
    analysis_seed = confirmatory.get("analysis_seed")
    pvalue_replicates = confirmatory.get("pvalue_replicates")
    sign_flip_sensitivity_replicates = confirmatory.get("sign_flip_sensitivity_replicates")
    family_wise_alpha = confirmatory.get("family_wise_alpha")
    confidence_level = confirmatory.get("confidence_level")
    if isinstance(analysis_seed, bool) or not isinstance(analysis_seed, int) or analysis_seed < 0:
        raise ValueError("protocol analysis_seed must be a nonnegative integer")
    for field, value in (
        ("pvalue_replicates", pvalue_replicates),
        ("sign_flip_sensitivity_replicates", sign_flip_sensitivity_replicates),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 100:
            raise ValueError(f"protocol {field} must be an integer of at least 100")
    if (
        isinstance(family_wise_alpha, bool)
        or not isinstance(family_wise_alpha, (int, float))
        or not 0.0 < float(family_wise_alpha) < 1.0
    ):
        raise ValueError("protocol family_wise_alpha must lie strictly between zero and one")
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float))
        or not np.isclose(
            float(confidence_level),
            1.0 - float(family_wise_alpha),
            rtol=0.0,
            atol=1e-12,
        )
    ):
        raise ValueError("protocol confidence_level must equal 1 - family_wise_alpha")
    return {
        "methods": methods,
        "conditions": conditions,
        "primary_conditions": primary_conditions,
        "training_seed_spec": training_seed_spec,
        "mask_seed_spec": mask_seed_spec,
        "comparisons": comparisons,
        "secondary_comparisons": secondary_comparisons,
        "interaction": dict(interaction),
        "multiplicity_family": multiplicity_family,
    }


def _material_harm_policy(protocol: Mapping[str, Any]) -> Mapping[str, object]:
    failures = protocol.get("failure_gates")
    if not isinstance(failures, Mapping):
        raise ValueError("protocol failure_gates must be a mapping")
    legacy_harm_fields = {
        "maximum_negative_adaptation_rate",
        "negative_adaptation_threshold",
        "negative_adaptation_unit",
        "negative_adaptation_scope",
        "negative_adaptation_gate_applies_separately_by_condition",
    }
    present_legacy = sorted(legacy_harm_fields.intersection(failures))
    if present_legacy:
        raise ValueError(f"protocol failure_gates uses legacy harm fields: {present_legacy}")
    material_harm_fields = {
        "maximum_material_harm_rate",
        "material_harm_relative_nmse_threshold",
        "material_harm_unit",
        "material_harm_scope",
        "material_harm_gate_applies_separately_by_condition",
        "material_harm_claim_rule",
    }
    missing_harm_fields = sorted(material_harm_fields - set(failures))
    if missing_harm_fields:
        raise ValueError(
            f"protocol failure_gates is missing material-harm fields: {missing_harm_fields}"
        )
    return failures


def validate_expected_design(
    manifest: Mapping[str, Any], protocol: Mapping[str, Any]
) -> dict[str, object]:
    """Validate dimensions, locked protocol values, cell grammar, and full Cartesian grid."""

    if manifest.get("schema_version") != EXPECTED_DESIGN_SCHEMA_VERSION:
        raise ValueError(f"expected-design schema_version must be {EXPECTED_DESIGN_SCHEMA_VERSION}")
    design_id = str(manifest.get("design_id", "")).strip()
    if _IDENTIFIER_PATTERN.fullmatch(design_id) is None:
        raise ValueError("expected-design design_id must be a path-free identifier")
    slice_role_manifest_sha256 = str(manifest.get("slice_role_manifest_sha256", ""))
    if _SHA256_PATTERN.fullmatch(slice_role_manifest_sha256) is None:
        raise ValueError(
            "expected-design slice_role_manifest_sha256 must be a lowercase SHA-256 digest"
        )
    volumes = _nonempty_unique_strings(manifest.get("volume_ids"), field="volume_ids")
    conditions = _nonempty_unique_strings(manifest.get("condition_ids"), field="condition_ids")
    masks = _unique_integer_list(manifest.get("mask_seeds"), field="mask_seeds")
    seeds = _unique_integer_list(manifest.get("training_seeds"), field="training_seeds")
    methods = _nonempty_unique_strings(manifest.get("method_ids"), field="method_ids")

    locked = _protocol_design(protocol)
    if set(methods) != set(locked["methods"]):
        raise ValueError(
            "expected-design method_ids do not exactly match protocol-locked factorial methods"
        )
    if set(conditions) != set(locked["conditions"]):
        raise ValueError(
            "expected-design condition_ids do not exactly match protocol-locked test conditions"
        )
    mask_seed_spec = locked["mask_seed_spec"]
    if mask_seed_spec is not None:
        locked_masks = _unique_integer_list(
            mask_seed_spec, field="protocol.randomness.evaluation_mask_seeds"
        )
        if set(masks) != set(locked_masks):
            raise ValueError(
                "expected-design mask_seeds do not exactly match protocol-locked values"
            )
    seed_spec = locked["training_seed_spec"]
    if isinstance(seed_spec, bool):
        raise ValueError("protocol training_seeds must be a count or an explicit list")
    if isinstance(seed_spec, int):
        if len(seeds) != seed_spec:
            raise ValueError(
                "expected-design training seed count does not match protocol-locked count"
            )
        seed_lock_mode = "count_only"
    elif isinstance(seed_spec, list):
        locked_seeds = _unique_integer_list(seed_spec, field="protocol.training_seeds")
        if set(seeds) != set(locked_seeds):
            raise ValueError(
                "expected-design training_seeds do not exactly match protocol-locked values"
            )
        seed_lock_mode = "explicit_values"
    else:
        raise ValueError("protocol training_seeds must be an integer count or explicit list")

    cells = manifest.get("cells")
    if not isinstance(cells, list):
        raise ValueError("expected-design cells must be a list")
    expected_keys = set(product(volumes, conditions, masks, seeds, methods))
    actual_keys: set[tuple[str, str, int, int, str]] = set()
    normalized_cells = []
    for index, raw in enumerate(cells):
        if not isinstance(raw, Mapping):
            raise ValueError(f"expected-design cell {index} must be an object")
        missing_fields = sorted(set(PLANNED_CELL_FIELDS) - set(raw))
        if missing_fields:
            raise ValueError(
                f"expected-design cell {index} is missing required fields: {missing_fields}"
            )
        extra_fields = sorted(set(raw) - set(PLANNED_CELL_FIELDS))
        if extra_fields:
            raise ValueError(f"expected-design cell {index} has unsupported fields: {extra_fields}")
        raw_mask_seed = raw["mask_seed"]
        raw_training_seed = raw["training_seed"]
        for value, field in (
            (raw_mask_seed, "mask_seed"),
            (raw_training_seed, "training_seed"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"expected-design cell {index} {field} must be an integer")
        key = (
            str(raw["volume_id"]),
            str(raw["condition_id"]),
            raw_mask_seed,
            raw_training_seed,
            str(raw["method"]),
        )
        slice_role_sha256 = str(raw["slice_role_sha256"])
        if _SHA256_PATTERN.fullmatch(slice_role_sha256) is None:
            raise ValueError(
                f"expected-design cell {index} slice_role_sha256 must be a lowercase SHA-256 digest"
            )
        if key in actual_keys:
            raise ValueError(f"duplicate expected-design cell: {key}")
        actual_keys.add(key)
        normalized_cells.append(
            {
                "volume_id": key[0],
                "condition_id": key[1],
                "mask_seed": key[2],
                "training_seed": key[3],
                "method": key[4],
                "slice_role_sha256": slice_role_sha256,
            }
        )

    missing = expected_keys - actual_keys
    unexpected = actual_keys - expected_keys
    if missing or unexpected:
        raise ValueError(
            "expected-design cells must be the complete declared Cartesian product; "
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )
    frame = pd.DataFrame(normalized_cells)
    per_volume_hash_counts = frame.groupby("volume_id", observed=True)[
        "slice_role_sha256"
    ].nunique()
    inconsistent_volumes = per_volume_hash_counts[per_volume_hash_counts != 1]
    if not inconsistent_volumes.empty:
        raise ValueError(
            "every volume must have one invariant slice_role_sha256 across all design cells"
        )
    reasons = []
    if seed_lock_mode == "count_only":
        reasons.append("protocol locks only the number of training seeds, not their exact values")
    if not bool(protocol.get("sealed_test_locked", False)):
        reasons.append("protocol sealed_test_locked is false")
    if len(volumes) < 2:
        reasons.append("fewer than two acquisition-volume analysis units are declared")
    if len(seeds) < 2:
        reasons.append("fewer than two training seeds are declared")
    return {
        "design_id": design_id,
        "slice_role_manifest_sha256": slice_role_manifest_sha256,
        "volume_ids": volumes,
        "condition_ids": conditions,
        "mask_seeds": masks,
        "training_seeds": seeds,
        "method_ids": methods,
        "training_seed_lock_mode": seed_lock_mode,
        "cells": frame,
        "evaluability_reasons": reasons,
    }


def validate_terminal_manifest(
    manifest: Mapping[str, Any],
    design: Mapping[str, object],
    protocol: Mapping[str, Any],
    *,
    planned_design_sha256: str,
    seal_binding: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Validate post-run outcomes without mutating the sealed planned grid."""

    if manifest.get("schema_version") != 1:
        raise ValueError("terminal manifest schema_version must equal 1")
    required_top_fields = {
        "schema_version",
        "design_id",
        "planned_design_sha256",
        "seal_manifest_sha256",
        "protocol_config_sha256",
        "protocol_document_sha256",
        "implementation_manifest_sha256",
        "environment_snapshot_sha256",
        "source_checkpoint_manifest_sha256",
        "slice_role_manifest_sha256",
        "sensitivity_validation_sha256",
        "inference_calibration_sha256",
        "analysis_unit",
        "patient_disjointness",
        "patient_disjoint_limitation",
        "cells",
    }
    missing_top = sorted(required_top_fields - set(manifest))
    if missing_top:
        raise ValueError(f"terminal manifest is missing required fields: {missing_top}")
    extra_top = sorted(set(manifest) - required_top_fields)
    if extra_top:
        raise ValueError(f"terminal manifest has unsupported fields: {extra_top}")
    if str(manifest["design_id"]) != design["design_id"]:
        raise ValueError("terminal manifest design_id does not match the planned grid")
    if _SHA256_PATTERN.fullmatch(planned_design_sha256) is None:
        raise ValueError("planned_design_sha256 must be a lowercase SHA-256 digest")
    if manifest["planned_design_sha256"] != planned_design_sha256:
        raise ValueError("terminal manifest planned_design_sha256 does not match sealed bytes")
    if manifest["analysis_unit"] != LOCKED_ANALYSIS_UNIT:
        raise ValueError("terminal manifest analysis_unit must be acquisition_volume")
    if manifest["patient_disjointness"] != LOCKED_PATIENT_DISJOINTNESS:
        raise ValueError("terminal manifest must preserve the patient-disjointness limitation")
    if manifest["patient_disjoint_limitation"] is not True:
        raise ValueError("terminal manifest patient_disjoint_limitation must be true")
    if (
        seal_binding is not None
        and seal_binding.get("status") == "pass"
        and planned_design_sha256 != seal_binding.get("expected_design_sha256")
    ):
        raise ValueError("terminal planned_design_sha256 does not match the verified seal")
    binding_fields = (
        "seal_manifest_sha256",
        "protocol_config_sha256",
        "protocol_document_sha256",
        "implementation_manifest_sha256",
        "environment_snapshot_sha256",
        "source_checkpoint_manifest_sha256",
        "slice_role_manifest_sha256",
        "sensitivity_validation_sha256",
        "inference_calibration_sha256",
    )
    for field in binding_fields:
        value = str(manifest[field])
        if _SHA256_PATTERN.fullmatch(value) is None:
            raise ValueError(f"terminal manifest {field} must be a lowercase SHA-256 digest")
        if (
            seal_binding is not None
            and seal_binding.get("status") == "pass"
            and value != seal_binding.get(field)
        ):
            raise ValueError(f"terminal manifest {field} does not match the verified seal")
    if manifest["slice_role_manifest_sha256"] != design["slice_role_manifest_sha256"]:
        raise ValueError("terminal slice_role_manifest_sha256 does not match the planned grid")
    if seal_binding is not None and seal_binding.get("status") == "pass":
        for field in (
            "analysis_unit",
            "patient_disjointness",
            "patient_disjoint_limitation",
        ):
            if manifest[field] != seal_binding.get(field):
                raise ValueError(f"terminal manifest {field} does not match the verified seal")

    failure_gates = protocol.get("failure_gates")
    if not isinstance(failure_gates, Mapping):
        raise ValueError("protocol failure_gates must be a mapping")
    planned_fallback_action = failure_gates.get("planned_adaptation_failure_action")
    if planned_fallback_action != "deploy_matching_frozen_reconstruction":
        raise ValueError(
            "protocol planned_adaptation_failure_action must be "
            "deploy_matching_frozen_reconstruction"
        )
    if failure_gates.get("completed_fallback_analysis") != (
        "intention_to_deploy_include_and_report"
    ):
        raise ValueError(
            "protocol completed_fallback_analysis must be intention_to_deploy_include_and_report"
        )
    if failure_gates.get("missing_deployed_output_policy") != "not_evaluable":
        raise ValueError("protocol missing_deployed_output_policy must be not_evaluable")
    tta_by_method = {str(item["id"]): bool(item["tta"]) for item in protocol["factorial_methods"]}
    planned_cells = design["cells"]
    if not isinstance(planned_cells, pd.DataFrame):  # pragma: no cover - internal contract
        raise TypeError("validated planned cells must be a DataFrame")
    planned_index = pd.MultiIndex.from_frame(planned_cells[list(DESIGN_KEYS)])
    planned_hashes = planned_cells.set_index(list(DESIGN_KEYS))["slice_role_sha256"]
    raw_cells = manifest["cells"]
    if not isinstance(raw_cells, list):
        raise ValueError("terminal manifest cells must be a list")
    normalized_cells = []
    actual_keys: set[tuple[str, str, int, int, str]] = set()
    for index, raw in enumerate(raw_cells):
        if not isinstance(raw, Mapping):
            raise ValueError(f"terminal cell {index} must be an object")
        missing_fields = sorted(set(TERMINAL_CELL_FIELDS) - set(raw))
        extra_fields = sorted(set(raw) - set(TERMINAL_CELL_FIELDS))
        if missing_fields or extra_fields:
            raise ValueError(
                f"terminal cell {index} field mismatch: missing={missing_fields}, "
                f"unsupported={extra_fields}"
            )
        raw_mask_seed = raw["mask_seed"]
        raw_training_seed = raw["training_seed"]
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (raw_mask_seed, raw_training_seed)
        ):
            raise ValueError(f"terminal cell {index} seeds must be integers")
        key = (
            str(raw["volume_id"]),
            str(raw["condition_id"]),
            raw_mask_seed,
            raw_training_seed,
            str(raw["method"]),
        )
        if key in actual_keys:
            raise ValueError(f"duplicate terminal cell: {key}")
        actual_keys.add(key)
        role_hash = str(raw["slice_role_sha256"])
        if _SHA256_PATTERN.fullmatch(role_hash) is None:
            raise ValueError(f"terminal cell {index} has invalid slice_role_sha256")
        status = str(raw["status"])
        if status not in ALLOWED_STATUSES:
            raise ValueError(
                f"terminal cell {index} status must be one of {sorted(ALLOWED_STATUSES)}"
            )
        failure_text = "" if raw["failure_reason"] is None else str(raw["failure_reason"]).strip()
        fallback_used = raw["fallback_used"]
        fallback_text = (
            "" if raw["fallback_description"] is None else str(raw["fallback_description"]).strip()
        )
        if not isinstance(fallback_used, bool):
            raise ValueError(f"terminal cell {index} fallback_used must be boolean")
        if status == "failed" and not failure_text:
            raise ValueError(f"failed terminal cell {index} requires failure_reason")
        if status != "failed" and failure_text:
            raise ValueError(f"non-failed terminal cell {index} must not have failure_reason")
        if fallback_used and (
            status != "completed"
            or not tta_by_method.get(key[4], False)
            or fallback_text != planned_fallback_action
        ):
            raise ValueError(
                f"terminal cell {index} fallback is not a completed protocol-planned TTA fallback"
            )
        if not fallback_used and fallback_text:
            raise ValueError(f"terminal cell {index} without fallback must not describe one")
        estimator_id = str(raw["estimator_id"]).strip()
        validation_hash = str(raw["sensitivity_validation_sha256"])
        validation_decision = str(raw["sensitivity_validation_decision"])
        engineering_only = raw["engineering_default_only"]
        if _IDENTIFIER_PATTERN.fullmatch(estimator_id) is None:
            raise ValueError(f"terminal cell {index} estimator_id must be a path-free identifier")
        if validation_hash != manifest["sensitivity_validation_sha256"]:
            raise ValueError(
                f"terminal cell {index} sensitivity validation hash differs from the manifest"
            )
        if validation_decision not in {"accepted", "rejected", "pending"}:
            raise ValueError(f"terminal cell {index} has invalid sensitivity validation decision")
        if not isinstance(engineering_only, bool):
            raise ValueError(f"terminal cell {index} engineering_default_only must be boolean")
        normalized_cells.append(
            {
                "volume_id": key[0],
                "condition_id": key[1],
                "mask_seed": key[2],
                "training_seed": key[3],
                "method": key[4],
                "slice_role_sha256": role_hash,
                "status": status,
                "failure_reason": failure_text or None,
                "fallback_used": fallback_used,
                "fallback_description": fallback_text or None,
                "estimator_id": estimator_id,
                "sensitivity_validation_sha256": validation_hash,
                "sensitivity_validation_decision": validation_decision,
                "engineering_default_only": engineering_only,
            }
        )
    terminal_frame = pd.DataFrame(normalized_cells)
    terminal_index = pd.MultiIndex.from_frame(terminal_frame[list(DESIGN_KEYS)])
    missing = planned_index.difference(terminal_index)
    unexpected = terminal_index.difference(planned_index)
    if len(missing) or len(unexpected):
        raise ValueError(
            "terminal cells must exactly cover the immutable planned grid; "
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )
    terminal_hashes = terminal_frame.set_index(list(DESIGN_KEYS))["slice_role_sha256"]
    if not np.array_equal(
        terminal_hashes.reindex(planned_index).to_numpy(dtype=str),
        planned_hashes.reindex(planned_index).to_numpy(dtype=str),
    ):
        raise ValueError("terminal slice_role_sha256 values differ from the planned grid")
    if terminal_frame["estimator_id"].nunique() != 1:
        raise ValueError("terminal cells must use one sealed sensitivity estimator_id")
    estimator_id = str(terminal_frame["estimator_id"].iloc[0])
    if (
        seal_binding is not None
        and seal_binding.get("status") == "pass"
        and estimator_id != seal_binding.get("sensitivity_validation_estimator_id")
    ):
        raise ValueError("terminal estimator_id does not match sealed sensitivity validation")

    status_counts = {
        str(key): int(value) for key, value in terminal_frame["status"].value_counts().items()
    }
    completed = terminal_frame[terminal_frame["status"] == "completed"]
    fallback_count = int(completed["fallback_used"].sum())
    fallback_rate = float(fallback_count / len(completed)) if len(completed) else 0.0
    reasons = []
    if status_counts.get("pending", 0):
        reasons.append(f"{status_counts['pending']} terminal cells are pending")
    if status_counts.get("failed", 0):
        reasons.append(f"{status_counts['failed']} terminal cells failed")
    if (terminal_frame["sensitivity_validation_decision"] != "accepted").any():
        reasons.append("one or more cells lack an accepted sensitivity validation decision")
    if terminal_frame["engineering_default_only"].any():
        reasons.append("one or more cells use an engineering-default-only sensitivity estimator")
    return {
        "design_id": design["design_id"],
        "planned_design_sha256": planned_design_sha256,
        "cells": terminal_frame,
        "status_counts": status_counts,
        "fallback_count": fallback_count,
        "fallback_rate": fallback_rate,
        "sensitivity_validation_sha256": manifest["sensitivity_validation_sha256"],
        "inference_calibration_sha256": manifest["inference_calibration_sha256"],
        "environment_snapshot_sha256": manifest["environment_snapshot_sha256"],
        "sensitivity_estimator_id": estimator_id,
        "analysis_unit": manifest["analysis_unit"],
        "patient_disjointness": manifest["patient_disjointness"],
        "patient_disjoint_limitation": manifest["patient_disjoint_limitation"],
        "evaluability_reasons": reasons,
    }


def validate_metrics_against_design(
    metrics: pd.DataFrame,
    design: Mapping[str, object],
    terminal: Mapping[str, object],
) -> None:
    """Require exactly one metric for each completed cell and none for other cells."""

    cells = terminal["cells"]
    if not isinstance(cells, pd.DataFrame):  # pragma: no cover - internal contract
        raise TypeError("validated terminal cells must be a DataFrame")
    completed = cells[cells["status"] == "completed"]
    expected = pd.MultiIndex.from_frame(completed[list(DESIGN_KEYS)])
    if metrics.empty and len(expected) == 0:
        return
    required_endpoint_columns = {"slice_role_sha256", "endpoint_slice_scope"}
    missing_endpoint_columns = sorted(required_endpoint_columns - set(metrics.columns))
    if missing_endpoint_columns:
        raise ValueError(
            f"metrics is missing slice-role endpoint columns: {missing_endpoint_columns}"
        )
    validate_metric_rows(metrics)
    normalized = metrics.assign(
        volume_id=metrics["volume_id"].astype(str),
        condition_id=metrics["condition_id"].astype(str),
        mask_seed=pd.to_numeric(metrics["mask_seed"]).astype(int),
        training_seed=pd.to_numeric(metrics["training_seed"]).astype(int),
        method=metrics["method"].astype(str),
    )
    actual = pd.MultiIndex.from_frame(normalized[list(DESIGN_KEYS)])
    missing = expected.difference(actual)
    unexpected = actual.difference(expected)
    if len(missing) or len(unexpected):
        raise ValueError(
            "metric rows must exactly match completed expected-design cells; "
            f"missing_completed={len(missing)}, unexpected_or_noncompleted={len(unexpected)}"
        )
    scopes = normalized["endpoint_slice_scope"].astype(str)
    if not (scopes == "full_volume_all_slices").all():
        raise ValueError("primary metric rows must use endpoint_slice_scope=full_volume_all_slices")
    metric_hashes = normalized["slice_role_sha256"].astype(str)
    if metric_hashes.map(lambda value: _SHA256_PATTERN.fullmatch(value) is None).any():
        raise ValueError("metrics slice_role_sha256 must contain lowercase SHA-256 digests")
    planned_cells = design["cells"]
    if not isinstance(planned_cells, pd.DataFrame):  # pragma: no cover
        raise TypeError("validated planned cells must be a DataFrame")
    expected_hashes = planned_cells.set_index(list(DESIGN_KEYS))["slice_role_sha256"]
    actual_hashes = normalized.set_index(list(DESIGN_KEYS))["slice_role_sha256"]
    expected_for_actual = expected_hashes.reindex(actual_hashes.index)
    if not np.array_equal(
        actual_hashes.to_numpy(dtype=str), expected_for_actual.to_numpy(dtype=str)
    ):
        raise ValueError("metrics slice_role_sha256 does not match the locked expected-design cell")


def _fallback_summary(terminal: Mapping[str, object]) -> dict[str, object]:
    """Summarize protocol-planned, intention-to-deploy frozen fallbacks."""

    cells = terminal["cells"]
    if not isinstance(cells, pd.DataFrame):  # pragma: no cover - internal contract
        raise TypeError("validated design cells must be a DataFrame")
    completed = cells[cells["status"] == "completed"]

    def summarize_group(frame: pd.DataFrame) -> dict[str, float | int]:
        count = len(frame)
        fallback_count = int(frame["fallback_used"].sum())
        return {
            "completed_cells": count,
            "fallback_count": fallback_count,
            "fallback_rate": float(fallback_count / count) if count else 0.0,
        }

    by_method = {
        str(method): summarize_group(frame)
        for method, frame in completed.groupby("method", observed=True, sort=True)
    }
    by_condition = {
        str(condition): summarize_group(frame)
        for condition, frame in completed.groupby("condition_id", observed=True, sort=True)
    }
    return {
        **summarize_group(completed),
        "analysis_policy": "intention_to_deploy_include_and_report",
        "deployed_fallback": "deploy_matching_frozen_reconstruction",
        "by_method": by_method,
        "by_condition": by_condition,
    }


def _coerce_fallback_flags(values: pd.Series) -> pd.Series:
    parsed = []
    for index, value in values.items():
        if isinstance(value, (bool, np.bool_)):
            parsed.append(bool(value))
        elif isinstance(value, str) and value.strip().lower() in {"true", "false"}:
            parsed.append(value.strip().lower() == "true")
        else:
            raise ValueError(f"resources fallback_used at row {index} must be boolean")
    return pd.Series(parsed, index=values.index, dtype=bool)


def validate_resources_against_design(
    resources: pd.DataFrame,
    design: Mapping[str, object],
    terminal: Mapping[str, object],
    protocol: Mapping[str, Any],
) -> pd.DataFrame:
    """Validate a separate resource ledger against every completed metric cell."""

    if not isinstance(resources, pd.DataFrame):
        raise TypeError("resources must be a pandas.DataFrame")
    missing_columns = sorted(set(RESOURCE_COLUMNS) - set(resources.columns))
    if missing_columns:
        raise ValueError(f"resources is missing required columns: {missing_columns}")
    cells = terminal["cells"]
    if not isinstance(cells, pd.DataFrame):  # pragma: no cover - internal contract
        raise TypeError("validated design cells must be a DataFrame")
    completed = cells[cells["status"] == "completed"].copy()
    expected = pd.MultiIndex.from_frame(completed[list(DESIGN_KEYS)])
    normalized = resources.copy()
    if normalized.duplicated(list(DESIGN_KEYS), keep=False).any():
        raise ValueError("resources contains duplicate completed-design keys")
    normalized = normalized.assign(
        volume_id=normalized["volume_id"].astype(str),
        condition_id=normalized["condition_id"].astype(str),
        mask_seed=pd.to_numeric(normalized["mask_seed"], errors="coerce"),
        training_seed=pd.to_numeric(normalized["training_seed"], errors="coerce"),
        method=normalized["method"].astype(str),
    )
    for field in ("mask_seed", "training_seed"):
        numeric = normalized[field].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(numeric)) or not np.all(np.equal(numeric, np.floor(numeric))):
            raise ValueError(f"resources {field} must contain finite integers")
        normalized[field] = numeric.astype(np.int64)
    actual = pd.MultiIndex.from_frame(normalized[list(DESIGN_KEYS)])
    missing = expected.difference(actual)
    unexpected = actual.difference(expected)
    if len(missing) or len(unexpected):
        raise ValueError(
            "resource rows must exactly match completed expected-design cells; "
            f"missing_completed={len(missing)}, unexpected_or_noncompleted={len(unexpected)}"
        )

    second_fields = ("adaptation_seconds", "frozen_inference_seconds")
    memory_fields = ("peak_memory_bytes", "frozen_peak_memory_bytes")
    for field in (*second_fields, *memory_fields):
        numeric = pd.to_numeric(normalized[field], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(numeric)) or np.any(numeric < 0.0):
            raise ValueError(f"resources {field} must be finite and nonnegative")
        if field in memory_fields and not np.all(np.equal(numeric, np.floor(numeric))):
            raise ValueError(f"resources {field} must contain byte counts as integers")
        normalized[field] = numeric.astype(np.int64) if field in memory_fields else numeric
    if np.any(normalized["frozen_peak_memory_bytes"].to_numpy(dtype=np.float64) <= 0.0):
        raise ValueError(
            "resources frozen_peak_memory_bytes must be positive to define the memory multiplier"
        )

    normalized["fallback_used"] = _coerce_fallback_flags(normalized["fallback_used"])
    terminal = normalized["terminal_status"].astype(str).str.strip()
    normalized["terminal_status"] = terminal
    manifest_flags = completed.set_index(list(DESIGN_KEYS))["fallback_used"]
    resource_flags = normalized.set_index(list(DESIGN_KEYS))["fallback_used"].reindex(expected)
    if not np.array_equal(resource_flags.to_numpy(dtype=bool), manifest_flags.to_numpy(dtype=bool)):
        raise ValueError("resources fallback_used must exactly match the expected-design manifest")

    tta_by_method = {str(item["id"]): bool(item["tta"]) for item in protocol["factorial_methods"]}
    expected_terminal = []
    for row in normalized.itertuples(index=False):
        if row.fallback_used:
            expected_terminal.append("frozen_fallback")
        elif tta_by_method.get(row.method, False):
            expected_terminal.append("adapted")
        else:
            expected_terminal.append("frozen")
    if terminal.tolist() != expected_terminal:
        raise ValueError(
            "resources terminal_status must map to frozen, adapted, or frozen_fallback "
            "according to method and manifest fallback_used"
        )
    return normalized.sort_values(list(DESIGN_KEYS), kind="stable").reset_index(drop=True)


def _resource_distribution(values: pd.Series) -> dict[str, float]:
    numeric = values.to_numpy(dtype=np.float64)
    return {
        "mean": float(np.mean(numeric)),
        "median": float(np.median(numeric)),
        "p90": float(np.quantile(numeric, 0.90)),
        "maximum": float(np.max(numeric)),
    }


def summarize_efficiency(
    resources: pd.DataFrame | None,
    protocol: Mapping[str, Any],
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    """Return resource evidence plus the locked time and memory gates."""

    if resources is None:
        reason = "a separate completed-cell resource ledger was not supplied"
        return (
            {"status": "not_evaluable", "reason": reason, "per_cell": None},
            {"status": "not_evaluable", "reason": reason},
            {"status": "not_evaluable", "reason": reason},
        )
    selected = resources[resources["method"].isin(("P", "B4"))].copy()
    if selected.empty:  # pragma: no cover - rejected by complete design in normal use
        raise ValueError("resources must include P and B4 completed cells")
    selected["peak_memory_multiplier"] = (
        selected["peak_memory_bytes"] / selected["frozen_peak_memory_bytes"]
    )
    failures = protocol["failure_gates"]
    maximum_seconds = float(failures["maximum_adaptation_seconds_per_volume"])
    maximum_memory = float(failures["maximum_peak_memory_multiplier"])
    time_pass = bool((selected["adaptation_seconds"] <= maximum_seconds).all())
    memory_pass = bool((selected["peak_memory_multiplier"] <= maximum_memory).all())

    def method_summary(frame: pd.DataFrame) -> dict[str, object]:
        return {
            "n_cells": len(frame),
            "adaptation_seconds": _resource_distribution(frame["adaptation_seconds"]),
            "frozen_inference_seconds": _resource_distribution(frame["frozen_inference_seconds"]),
            "peak_memory_multiplier": _resource_distribution(frame["peak_memory_multiplier"]),
            "fallback_count": int(frame["fallback_used"].sum()),
            "fallback_rate": float(frame["fallback_used"].mean()),
        }

    per_cell_columns = [
        *DESIGN_KEYS,
        "adaptation_seconds",
        "frozen_inference_seconds",
        "peak_memory_bytes",
        "frozen_peak_memory_bytes",
        "peak_memory_multiplier",
        "terminal_status",
        "fallback_used",
    ]
    per_cell = selected[per_cell_columns].to_dict(orient="records")
    evidence = {
        "status": "pass" if time_pass and memory_pass else "fail",
        "scope": "all completed P and B4 test-condition cells",
        "summary": method_summary(selected),
        "by_method": {
            str(method): method_summary(frame)
            for method, frame in selected.groupby("method", observed=True, sort=True)
        },
        "per_cell": per_cell,
    }
    time_gate = {
        "maximum_adaptation_seconds_per_volume": maximum_seconds,
        "observed_maximum_seconds": float(selected["adaptation_seconds"].max()),
        "n_exceeding": int((selected["adaptation_seconds"] > maximum_seconds).sum()),
        "decision_rule": "every completed P/B4 cell <= maximum seconds",
        "status": "pass" if time_pass else "fail",
    }
    memory_gate = {
        "maximum_peak_memory_multiplier": maximum_memory,
        "observed_maximum_multiplier": float(selected["peak_memory_multiplier"].max()),
        "n_exceeding": int((selected["peak_memory_multiplier"] > maximum_memory).sum()),
        "decision_rule": "every completed P/B4 cell <= maximum memory multiplier",
        "status": "pass" if memory_pass else "fail",
    }
    return evidence, time_gate, memory_gate


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _derived_seed(base_seed: int, label: str) -> int:
    payload = f"safetta-statistics-v2|{base_seed}|{label}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _load_mapping(path: Path, *, label: str) -> Mapping[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, Mapping):
        raise ValueError(f"{label} must contain one mapping object")
    return loaded


def _relative_project_file(path: Path, root: Path, *, label: str) -> tuple[Path, str]:
    if path.is_symlink():
        raise ValueError(f"{label} must not be a symlink")
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"{label} must be a non-symlink regular file")
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} must be below project_root") from exc
    return resolved, relative.as_posix()


def validate_seal_binding(
    seal_manifest: Mapping[str, Any],
    *,
    seal_manifest_path: Path,
    project_root: Path,
    protocol_config_path: Path,
    protocol_document_path: Path,
    expected_design_path: Path,
) -> dict[str, object]:
    """Verify exact sealed bytes and project-relative paths for analysis inputs."""

    root = project_root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("project_root must be a directory")
    seal_file, seal_relative = _relative_project_file(
        seal_manifest_path, root, label="seal_manifest"
    )
    config_file, config_relative = _relative_project_file(
        protocol_config_path, root, label="protocol_config"
    )
    document_file, document_relative = _relative_project_file(
        protocol_document_path, root, label="protocol_document"
    )
    design_file, design_relative = _relative_project_file(
        expected_design_path, root, label="expected_design"
    )
    if seal_manifest.get("schema_version") != 1:
        raise ValueError("seal manifest schema_version must equal 1")
    if seal_manifest.get("sealed_test_locked") is not True:
        raise ValueError("seal manifest must assert sealed_test_locked=true")
    if seal_manifest.get("hash_algorithm") != "sha256":
        raise ValueError("seal manifest hash_algorithm must be sha256")

    protocol_record = seal_manifest.get("protocol")
    config_record = seal_manifest.get("config")
    if not isinstance(protocol_record, Mapping) or not isinstance(config_record, Mapping):
        raise ValueError("seal manifest must contain protocol and config records")
    if protocol_record.get("relative_path") != document_relative:
        raise ValueError("protocol document relative path does not match the seal manifest")
    if protocol_record.get("artifact_sha256") != _hash_file(document_file):
        raise ValueError("protocol document hash does not match the seal manifest")
    if config_record.get("relative_path") != config_relative:
        raise ValueError("protocol config relative path does not match the seal manifest")
    if config_record.get("artifact_sha256") != _hash_file(config_file):
        raise ValueError("protocol config artifact hash does not match the seal manifest")
    parsed_config = _load_mapping(config_file, label="protocol config")
    if (
        parsed_config.get("status") != "sealed"
        or parsed_config.get("sealed_test_locked") is not True
    ):
        raise ValueError("protocol config must be sealed and assert sealed_test_locked=true")
    if config_record.get("canonical_sha256") != canonical_config_hash(parsed_config):
        raise ValueError("protocol config canonical hash does not match the seal manifest")
    requirements = parsed_config.get("seal_requirements")
    if (
        not isinstance(requirements, Mapping)
        or requirements.get("expected_design_manifest") != design_relative
    ):
        raise ValueError(
            "protocol config seal_requirements.expected_design_manifest does not match input"
        )
    design_manifest = _load_mapping(design_file, label="expected design")
    slice_role_manifest_sha256 = str(design_manifest.get("slice_role_manifest_sha256", ""))
    if _SHA256_PATTERN.fullmatch(slice_role_manifest_sha256) is None:
        raise ValueError("expected design has no valid slice_role_manifest_sha256")

    bound = seal_manifest.get("bound_artifacts")
    if not isinstance(bound, list):
        raise ValueError("seal manifest bound_artifacts must be a list")
    expected_records = [
        record
        for record in bound
        if isinstance(record, Mapping) and record.get("role") == "expected_design_manifest"
    ]
    if len(expected_records) != 1:
        raise ValueError("seal manifest must bind exactly one expected_design_manifest")
    expected_record = expected_records[0]
    if expected_record.get("relative_path") != design_relative:
        raise ValueError("expected-design relative path does not match the seal manifest")
    if expected_record.get("artifact_sha256") != _hash_file(design_file):
        raise ValueError("expected-design hash does not match the seal manifest")
    slice_records = [
        record
        for record in bound
        if isinstance(record, Mapping) and record.get("role") == "slice_role_manifest"
    ]
    if len(slice_records) != 1:
        raise ValueError("seal manifest must bind exactly one slice_role_manifest")
    slice_record = slice_records[0]
    slice_relative = str(slice_record.get("relative_path", ""))
    if (
        not isinstance(requirements, Mapping)
        or requirements.get("slice_role_manifest") != slice_relative
    ):
        raise ValueError(
            "protocol config seal_requirements.slice_role_manifest does not match the seal"
        )
    slice_file, verified_slice_relative = _relative_project_file(
        root / Path(slice_relative), root, label="slice_role_manifest"
    )
    if verified_slice_relative != slice_relative:
        raise ValueError("slice-role manifest relative path is not canonical")
    actual_slice_hash = _hash_file(slice_file)
    if slice_record.get("artifact_sha256") != actual_slice_hash:
        raise ValueError("slice-role manifest hash does not match the seal manifest")
    if actual_slice_hash != slice_role_manifest_sha256:
        raise ValueError(
            "expected-design slice_role_manifest_sha256 does not match the bound artifact"
        )
    slice_manifest = _load_mapping(slice_file, label="slice-role manifest")
    adaptation_config = parsed_config.get("adaptation")
    if not isinstance(adaptation_config, Mapping):
        raise ValueError("protocol adaptation config must be a mapping")
    expected_selector_settings = {
        "requested": adaptation_config.get("slices_per_volume"),
        "edge_fraction": adaptation_config.get("adaptation_edge_fraction"),
        "short_volume_policy": adaptation_config.get("short_volume_policy"),
    }
    if adaptation_config.get("slice_selector") != SLICE_SELECTOR_VERSION:
        raise ValueError("protocol slice_selector does not match the implementation constant")
    if slice_manifest.get("selector_version") != SLICE_SELECTOR_VERSION:
        raise ValueError("slice-role manifest selector_version does not match the protocol")
    if slice_manifest.get("selector_settings") != expected_selector_settings:
        raise ValueError("slice-role selector settings do not match the protocol")
    expected_slice_top_fields = {
        "schema_version",
        "selector_version",
        "selector_settings",
        "volumes",
        "manifest_sha256",
    }
    if set(slice_manifest) != expected_slice_top_fields:
        raise ValueError("slice-role manifest top-level fields do not match schema v1")
    if slice_manifest.get("schema_version") != 1:
        raise ValueError("slice-role manifest schema_version must equal 1")
    internal_digest = str(slice_manifest.get("manifest_sha256", ""))
    slice_payload = dict(slice_manifest)
    slice_payload.pop("manifest_sha256", None)
    computed_internal_digest = hashlib.sha256(
        json.dumps(
            slice_payload,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    if internal_digest != computed_internal_digest:
        raise ValueError("slice-role manifest internal canonical digest is invalid")
    raw_slice_volumes = slice_manifest.get("volumes")
    if not isinstance(raw_slice_volumes, list):
        raise ValueError("slice-role manifest volumes must be a list")
    slice_hash_by_volume: dict[str, str] = {}
    expected_slice_volume_fields = {
        "volume_id",
        "selector_version",
        "n_slices",
        "adaptation_indices",
        "non_adaptation_indices",
        "primary_evaluation_indices",
        "slice_role_sha256",
    }
    for index, raw_volume in enumerate(raw_slice_volumes):
        if not isinstance(raw_volume, Mapping):
            raise ValueError(f"slice-role volume {index} must be an object")
        if set(raw_volume) != expected_slice_volume_fields:
            raise ValueError(f"slice-role volume {index} fields do not match schema v1")
        volume_id = str(raw_volume.get("volume_id", ""))
        if _IDENTIFIER_PATTERN.fullmatch(volume_id) is None or volume_id in slice_hash_by_volume:
            raise ValueError("slice-role manifest volume IDs must be unique and non-empty")
        if raw_volume.get("selector_version") != SLICE_SELECTOR_VERSION:
            raise ValueError("slice-role volume selector_version does not match the protocol")
        n_slices = raw_volume.get("n_slices")
        if isinstance(n_slices, bool) or not isinstance(n_slices, int) or n_slices <= 0:
            raise ValueError("slice-role n_slices must be a positive integer")
        primary = raw_volume.get("primary_evaluation_indices")
        adaptation = raw_volume.get("adaptation_indices")
        non_adaptation = raw_volume.get("non_adaptation_indices")
        if primary != list(range(n_slices)):
            raise ValueError("slice-role primary endpoint must contain every volume slice")
        if not isinstance(adaptation, list) or not isinstance(non_adaptation, list):
            raise ValueError("slice-role adaptation partitions must be lists")
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in [*adaptation, *non_adaptation]
        ):
            raise ValueError("slice-role indices must be integers")
        if (
            sorted(adaptation) != adaptation
            or sorted(non_adaptation) != non_adaptation
            or len(adaptation) != len(set(adaptation))
            or len(non_adaptation) != len(set(non_adaptation))
            or set(adaptation).intersection(non_adaptation)
            or set(adaptation).union(non_adaptation) != set(primary)
        ):
            raise ValueError(
                "slice-role adaptation and non-adaptation indices must partition all slices"
            )
        role_digest = str(raw_volume.get("slice_role_sha256", ""))
        if _SHA256_PATTERN.fullmatch(role_digest) is None:
            raise ValueError("slice-role volume digest must be a lowercase SHA-256 value")
        role_payload = {
            "schema_version": 1,
            "selector_version": SLICE_SELECTOR_VERSION,
            "number_of_slices": n_slices,
            "primary_evaluation_indices": primary,
            "adaptation_indices": adaptation,
            "non_adaptation_indices": non_adaptation,
        }
        if canonical_config_hash(role_payload) != role_digest:
            raise ValueError("slice-role per-volume canonical digest is invalid")
        slice_hash_by_volume[volume_id] = role_digest
    raw_design_cells = design_manifest.get("cells")
    if not isinstance(raw_design_cells, list):
        raise ValueError("expected-design cells must be a list")
    design_hash_by_volume: dict[str, str] = {}
    for raw_cell in raw_design_cells:
        if not isinstance(raw_cell, Mapping):
            raise ValueError("expected-design cells must be objects")
        volume_id = str(raw_cell.get("volume_id", ""))
        role_digest = str(raw_cell.get("slice_role_sha256", ""))
        previous = design_hash_by_volume.setdefault(volume_id, role_digest)
        if previous != role_digest:
            raise ValueError("expected-design has inconsistent per-volume slice-role hashes")
    if design_hash_by_volume != slice_hash_by_volume:
        raise ValueError(
            "expected-design per-volume slice-role hashes do not match the bound manifest"
        )

    def verify_bound_role(role: str) -> tuple[Path, str, str]:
        records = [
            record for record in bound if isinstance(record, Mapping) and record.get("role") == role
        ]
        if len(records) != 1:
            raise ValueError(f"seal manifest must bind exactly one {role}")
        record = records[0]
        relative = str(record.get("relative_path", ""))
        if not isinstance(requirements, Mapping) or requirements.get(role) != relative:
            raise ValueError(f"protocol seal_requirements.{role} does not match the seal")
        artifact, canonical_relative = _relative_project_file(
            root / Path(relative), root, label=role
        )
        if canonical_relative != relative:
            raise ValueError(f"{role} relative path is not canonical")
        artifact_hash = _hash_file(artifact)
        if record.get("artifact_sha256") != artifact_hash:
            raise ValueError(f"{role} hash does not match the seal manifest")
        return artifact, relative, artifact_hash

    governance_file, _, governance_hash = verify_bound_role("data_governance_attestation")
    data_config = parsed_config.get("data")
    confirmatory_config = parsed_config.get("confirmatory_analysis")
    if (
        not isinstance(data_config, Mapping)
        or data_config.get("minimum_disjoint_unit") != LOCKED_ANALYSIS_UNIT
        or data_config.get("patient_disjointness") != LOCKED_PATIENT_DISJOINTNESS
        or not isinstance(confirmatory_config, Mapping)
        or confirmatory_config.get("analysis_unit") != LOCKED_ANALYSIS_UNIT
        or confirmatory_config.get("patient_disjointness") != LOCKED_PATIENT_DISJOINTNESS
    ):
        raise ValueError("protocol does not lock the acquisition-volume grouping limitation")
    identifiers = parsed_config.get("identifiers")
    if not isinstance(identifiers, Mapping):
        raise ValueError("protocol identifiers must be a mapping")
    governance = validate_data_governance_attestation(
        _load_mapping(governance_file, label="data governance attestation"),
        expected_dataset_id=str(data_config["primary_candidate"]),
    )
    split_file, split_relative, split_hash = verify_bound_role("data_split_manifest")
    raw_split_manifest = _load_mapping(split_file, label="data split manifest")
    split_manifest = validate_data_split_manifest(
        raw_split_manifest,
        expected_dataset_id=str(data_config["primary_candidate"]),
        expected_volume_id_derivation=str(identifiers["volume_id_derivation"]),
    )
    for normalized in (governance, split_manifest):
        if (
            normalized["analysis_unit"] != LOCKED_ANALYSIS_UNIT
            or normalized["patient_disjointness"] != LOCKED_PATIENT_DISJOINTNESS
            or normalized["patient_disjoint_limitation"] is not True
        ):
            raise ValueError("sealed data governance dropped the patient-grouping limitation")
    sealed_test_ids = split_manifest["sealed_test_volume_ids"]
    if len(sealed_test_ids) != len(set(sealed_test_ids)) or set(map(str, sealed_test_ids)) != set(
        design_hash_by_volume
    ):
        raise ValueError("data split sealed_test_volume_ids must exactly match the planned grid")

    _, _, implementation_hash = verify_bound_role("implementation_manifest")
    _, environment_relative, environment_hash = verify_bound_role("environment_snapshot")
    _, _, checkpoint_hash = verify_bound_role("source_checkpoint_manifest")
    sensitivity_file, sensitivity_relative, sensitivity_hash = verify_bound_role(
        "sensitivity_validation"
    )
    sensitivity_ledger_file, _, sensitivity_ledger_hash = verify_bound_role(
        "sensitivity_development_ledger"
    )
    protocol_config_sha256 = canonical_config_hash(parsed_config)
    sensitivity_validation = validate_sensitivity_validation_manifest(
        _load_mapping(sensitivity_file, label="sensitivity validation"),
        protocol_config_sha256=protocol_config_sha256,
        implementation_manifest_sha256=implementation_hash,
        data_split_manifest_sha256=split_hash,
        data_split_manifest=raw_split_manifest,
        development_ledger_sha256=sensitivity_ledger_hash,
        development_ledger=_load_mapping(
            sensitivity_ledger_file, label="sensitivity development ledger"
        ),
        expected_estimator_id=str(
            parsed_config.get("model", {}).get("sensitivity_estimator_candidate", "")
        ),
    )
    sensitivity_estimator_id = str(sensitivity_validation["estimator_id"])
    if sensitivity_validation["decision"] != "accepted":
        raise ValueError("sensitivity validation decision must be accepted")
    if sensitivity_validation["engineering_default_only"] is not False:
        raise ValueError("sensitivity validation must reject engineering-default-only use")
    model = parsed_config.get("model")
    if (
        not isinstance(model, Mapping)
        or model.get("sensitivity_estimator_candidate") != sensitivity_estimator_id
    ):
        raise ValueError("sensitivity validation estimator does not match the protocol candidate")
    result_bindings = verify_result_bindings(
        project_root=root,
        seal_manifest_path=seal_file,
        planned_design_path=design_file,
    )
    calibration_relative = str(requirements.get("inference_calibration", ""))
    calibration_file, verified_calibration_relative = _relative_project_file(
        root / Path(calibration_relative), root, label="inference calibration"
    )
    if verified_calibration_relative != calibration_relative:
        raise ValueError("inference calibration relative path is not canonical")
    calibration_hash = _hash_file(calibration_file)
    binding_cross_checks = {
        "planned design": (result_bindings.planned_design_sha256, _hash_file(design_file)),
        "seal manifest": (result_bindings.seal_manifest_sha256, _hash_file(seal_file)),
        "protocol config": (result_bindings.protocol_config_sha256, protocol_config_sha256),
        "protocol document": (
            result_bindings.protocol_document_sha256,
            _hash_file(document_file),
        ),
        "implementation manifest": (
            result_bindings.implementation_manifest_sha256,
            implementation_hash,
        ),
        "environment snapshot": (
            result_bindings.environment_snapshot_sha256,
            environment_hash,
        ),
        "source checkpoint manifest": (
            result_bindings.source_checkpoint_manifest_sha256,
            checkpoint_hash,
        ),
        "slice-role manifest": (
            result_bindings.slice_role_manifest_sha256,
            actual_slice_hash,
        ),
        "sensitivity validation": (
            result_bindings.sensitivity_validation_sha256,
            sensitivity_hash,
        ),
        "inference calibration": (
            result_bindings.inference_calibration_sha256,
            calibration_hash,
        ),
    }
    for label, (verified, local) in binding_cross_checks.items():
        if verified != local:
            raise ValueError(f"{label} disagrees with the verified result bindings")
    if (
        result_bindings.analysis_unit != LOCKED_ANALYSIS_UNIT
        or result_bindings.patient_disjointness != LOCKED_PATIENT_DISJOINTNESS
        or result_bindings.patient_disjoint_limitation is not True
    ):
        raise ValueError("verified result bindings dropped the patient-grouping limitation")
    return {
        "status": "pass",
        "seal_manifest_relative_path": seal_relative,
        "seal_manifest_sha256": _hash_file(seal_file),
        "protocol_document_relative_path": document_relative,
        "protocol_document_sha256": _hash_file(document_file),
        "protocol_config_relative_path": config_relative,
        "protocol_config_sha256": protocol_config_sha256,
        "protocol_config_artifact_sha256": _hash_file(config_file),
        "expected_design_relative_path": design_relative,
        "expected_design_sha256": _hash_file(design_file),
        "data_governance_attestation_sha256": governance_hash,
        "data_split_manifest_relative_path": split_relative,
        "data_split_manifest_sha256": split_hash,
        "analysis_unit": LOCKED_ANALYSIS_UNIT,
        "patient_disjointness": LOCKED_PATIENT_DISJOINTNESS,
        "patient_disjoint_limitation": True,
        "slice_role_manifest_relative_path": slice_relative,
        "slice_role_manifest_sha256": actual_slice_hash,
        "implementation_manifest_sha256": implementation_hash,
        "environment_snapshot_relative_path": environment_relative,
        "environment_snapshot_sha256": environment_hash,
        "source_checkpoint_manifest_sha256": checkpoint_hash,
        "sensitivity_validation_relative_path": sensitivity_relative,
        "sensitivity_validation_sha256": sensitivity_hash,
        "sensitivity_validation_estimator_id": sensitivity_estimator_id,
        "sensitivity_validation_decision": sensitivity_validation["decision"],
        "inference_calibration_relative_path": calibration_relative,
        "inference_calibration_sha256": calibration_hash,
        "inference_calibration_decision": result_bindings.inference_calibration["decision"],
    }


def _not_evaluable_output(
    *,
    protocol: Mapping[str, Any],
    design: Mapping[str, object],
    terminal: Mapping[str, object],
    provenance: Mapping[str, object],
    seal_binding: Mapping[str, object] | None,
) -> dict[str, object]:
    confirmatory = protocol["confirmatory_analysis"]
    seal_record = (
        dict(seal_binding)
        if seal_binding is not None and seal_binding.get("status") == "pass"
        else {"status": "not_evaluable", "reason": "no verified seal binding supplied"}
    )
    return {
        "analysis_id": "safetta_mri_v3_confirmatory",
        "analysis_version": ANALYSIS_VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "protocol_study_id": protocol.get("study_id"),
        "protocol_schema_version": protocol.get("schema_version"),
        "analysis_status": "not_evaluable",
        "evaluability_reasons": [
            *list(design["evaluability_reasons"]),
            *list(terminal["evaluability_reasons"]),
        ],
        "expected_design": {
            "design_id": design["design_id"],
            "slice_role_manifest_sha256": design["slice_role_manifest_sha256"],
            "training_seed_lock_mode": design["training_seed_lock_mode"],
        },
        "terminal_manifest": {
            "environment_snapshot_sha256": terminal["environment_snapshot_sha256"],
            "inference_calibration_sha256": terminal["inference_calibration_sha256"],
            "status_counts": terminal["status_counts"],
            "fallback_count": terminal["fallback_count"],
            "fallback_rate": terminal["fallback_rate"],
            "sensitivity_estimator_id": terminal["sensitivity_estimator_id"],
            "analysis_unit": terminal["analysis_unit"],
            "patient_disjointness": terminal["patient_disjointness"],
            "patient_disjoint_limitation": terminal["patient_disjoint_limitation"],
        },
        "independence": {
            "analysis_unit": terminal["analysis_unit"],
            "patient_disjointness": terminal["patient_disjointness"],
            "patient_disjoint_limitation": terminal["patient_disjoint_limitation"],
            "patient_level_claim_permitted": False,
            "bootstrap_clusters": ["acquisition_volume"],
            "limitation": (
                "No authorized volume-to-patient grouping key is available; inference is "
                "clustered by acquisition volume and cannot support a patient-level claim."
            ),
        },
        "analysis_parameters": {
            "analysis_unit": LOCKED_ANALYSIS_UNIT,
            "patient_disjointness": LOCKED_PATIENT_DISJOINTNESS,
            "bootstrap_replicates": int(confirmatory["bootstrap_replicates"]),
            "confidence_level": float(confirmatory["confidence_level"]),
            "family_wise_alpha": float(confirmatory["family_wise_alpha"]),
            "bootstrap_scheme": FIXED_SEED_BOOTSTRAP_SCHEME,
            "training_seed_role": FIXED_SEED_ROLE,
            "inferential_population": FIXED_SEED_INFERENTIAL_POPULATION,
            "analysis_seed": int(confirmatory["analysis_seed"]),
            "pvalue_replicates": int(confirmatory["pvalue_replicates"]),
            "sign_flip_sensitivity_replicates": int(
                confirmatory["sign_flip_sensitivity_replicates"]
            ),
            "multiplicity": "holm",
            "multiplicity_family": list(LOCKED_MULTIPLICITY_FAMILY),
        },
        "inputs": provenance,
        "seal_binding": seal_record,
        "results": {"fallbacks": _fallback_summary(terminal), "efficiency": None},
        "gates": {
            "seal_binding": seal_record,
            "minimum_improvement_vs_B5": {"status": "not_evaluable"},
            "benefit_vs_B4": {"status": "not_evaluable"},
            "factorial_interaction": {"status": "not_evaluable"},
            "C0_no_harm_vs_B5": {"status": "not_evaluable"},
            "degradation_fraction": {"status": "not_evaluable"},
            "adaptation_time": {"status": "not_evaluable"},
            "peak_memory": {"status": "not_evaluable"},
        },
    }


def run_analysis(
    metrics: pd.DataFrame,
    protocol: Mapping[str, Any],
    design: Mapping[str, object],
    terminal: Mapping[str, object],
    *,
    resources: pd.DataFrame | None = None,
    seal_binding: Mapping[str, object] | None = None,
    analysis_seed: int | None = None,
    pvalue_replicates: int | None = None,
    provenance: Mapping[str, object],
) -> dict[str, object]:
    """Run all locked comparisons, per-condition summaries, interaction, and gates."""

    validate_metrics_against_design(metrics, design, terminal)
    locked = _protocol_design(protocol)
    confirmatory = protocol["confirmatory_analysis"]
    confidence_level = float(confirmatory["confidence_level"])
    family_wise_alpha = float(confirmatory["family_wise_alpha"])
    locked_pvalue_replicates = int(confirmatory["pvalue_replicates"])
    locked_sign_flip_replicates = int(confirmatory["sign_flip_sensitivity_replicates"])
    locked_analysis_seed = int(confirmatory["analysis_seed"])
    if pvalue_replicates is not None and pvalue_replicates != locked_pvalue_replicates:
        raise ValueError("pvalue_replicates assertion must exactly equal the protocol-locked value")
    if analysis_seed is not None and analysis_seed != locked_analysis_seed:
        raise ValueError("analysis_seed override must exactly equal the protocol-locked value")
    pvalue_replicates = locked_pvalue_replicates
    analysis_seed = locked_analysis_seed
    if not 0.0 < family_wise_alpha < 1.0:
        raise ValueError("protocol family_wise_alpha must lie strictly between zero and one")
    if not 0.0 < confidence_level < 1.0 or not np.isclose(
        confidence_level, 1.0 - family_wise_alpha, rtol=0.0, atol=1e-12
    ):
        raise ValueError("protocol confidence_level must equal 1 - family_wise_alpha")
    if locked_pvalue_replicates < 100 or locked_sign_flip_replicates < 100:
        raise ValueError("protocol p-value replicate counts must each be at least 100")
    if design["evaluability_reasons"] or terminal["evaluability_reasons"]:
        return _not_evaluable_output(
            protocol=protocol,
            design=design,
            terminal=terminal,
            provenance=provenance,
            seal_binding=seal_binding,
        )
    if resources is not None:
        resources = validate_resources_against_design(resources, design, terminal, protocol)
    if seal_binding is None:
        seal_gate: dict[str, object] = {
            "status": "not_evaluable",
            "reason": "no verified seal manifest binding was supplied",
        }
    elif seal_binding.get("status") == "pass":
        seal_gate = dict(seal_binding)
    else:
        raise ValueError("seal_binding must be absent or a verified pass record")
    failures = _material_harm_policy(protocol)
    primary_conditions = tuple(locked["primary_conditions"])
    comparisons = tuple(locked["comparisons"])
    masks = tuple(design["mask_seeds"])
    seeds = tuple(design["training_seeds"])
    volumes = tuple(design["volume_ids"])
    bootstrap_replicates = int(confirmatory["bootstrap_replicates"])
    degradation_threshold = float(failures["material_harm_relative_nmse_threshold"])

    comparison_results: dict[str, object] = {}
    raw_p_values = {}
    sensitivity_sign_flip_p_values = {}
    composite_objects = {}
    condition_objects: dict[str, dict[str, object]] = {}
    for method, reference in comparisons:
        name = f"{method}_vs_{reference}"
        by_condition = {}
        condition_objects[name] = {}
        for condition in primary_conditions:
            summary = summarize_paired_nmse(
                metrics,
                method=method,
                reference=reference,
                conditions=(condition,),
                bootstrap_replicates=bootstrap_replicates,
                confidence_level=confidence_level,
                negative_adaptation_threshold=degradation_threshold,
                seed=_derived_seed(analysis_seed, f"{name}:{condition}"),
                expected_mask_seeds=masks,
                expected_training_seeds=seeds,
                expected_volume_ids=volumes,
            )
            condition_objects[name][condition] = summary
            by_condition[condition] = summary.to_dict()
        composite = summarize_paired_nmse(
            metrics,
            method=method,
            reference=reference,
            conditions=primary_conditions,
            bootstrap_replicates=bootstrap_replicates,
            confidence_level=confidence_level,
            negative_adaptation_threshold=degradation_threshold,
            seed=_derived_seed(analysis_seed, f"{name}:composite"),
            expected_mask_seeds=masks,
            expected_training_seeds=seeds,
            expected_volume_ids=volumes,
        )
        composite_objects[name] = composite
        volume_ratios = paired_volume_log_ratios(
            metrics,
            method=method,
            reference=reference,
            conditions=primary_conditions,
            expected_mask_seeds=masks,
            expected_training_seeds=seeds,
            expected_volume_ids=volumes,
        )
        raw_p_values[name] = studentized_wild_bootstrap_pvalue(
            volume_ratios,
            permutations=pvalue_replicates,
            seed=_derived_seed(analysis_seed, f"{name}:studentized-wild-bootstrap"),
        )
        sensitivity_sign_flip_p_values[name] = paired_sign_flip_pvalue(
            volume_ratios,
            permutations=locked_sign_flip_replicates,
            seed=_derived_seed(analysis_seed, f"{name}:signflip-sensitivity"),
        )
        comparison_results[name] = {"composite": composite.to_dict(), "by_condition": by_condition}

    secondary_comparison_results: dict[str, object] = {}
    for method, reference in tuple(locked["secondary_comparisons"]):
        name = f"{method}_vs_{reference}"
        by_condition = {}
        for condition in primary_conditions:
            by_condition[condition] = summarize_paired_nmse(
                metrics,
                method=method,
                reference=reference,
                conditions=(condition,),
                bootstrap_replicates=bootstrap_replicates,
                confidence_level=confidence_level,
                negative_adaptation_threshold=degradation_threshold,
                seed=_derived_seed(analysis_seed, f"secondary:{name}:{condition}"),
                expected_mask_seeds=masks,
                expected_training_seeds=seeds,
                expected_volume_ids=volumes,
            ).to_dict()
        composite = summarize_paired_nmse(
            metrics,
            method=method,
            reference=reference,
            conditions=primary_conditions,
            bootstrap_replicates=bootstrap_replicates,
            confidence_level=confidence_level,
            negative_adaptation_threshold=degradation_threshold,
            seed=_derived_seed(analysis_seed, f"secondary:{name}:composite"),
            expected_mask_seeds=masks,
            expected_training_seeds=seeds,
            expected_volume_ids=volumes,
        )
        secondary_comparison_results[name] = {
            "role": "prespecified_secondary",
            "protocol_explicit": True,
            "multiplicity_family_member": False,
            "claim_gate": False,
            "composite": composite.to_dict(),
            "by_condition": by_condition,
        }

    interactions = {"by_condition": {}}
    for condition in primary_conditions:
        interactions["by_condition"][condition] = summarize_factorial_interaction(
            metrics,
            conditions=(condition,),
            bootstrap_replicates=bootstrap_replicates,
            confidence_level=confidence_level,
            seed=_derived_seed(analysis_seed, f"interaction:{condition}"),
            expected_mask_seeds=masks,
            expected_training_seeds=seeds,
            expected_volume_ids=volumes,
        ).to_dict()
    interaction_composite = summarize_factorial_interaction(
        metrics,
        conditions=primary_conditions,
        bootstrap_replicates=bootstrap_replicates,
        confidence_level=confidence_level,
        seed=_derived_seed(analysis_seed, "interaction:composite"),
        expected_mask_seeds=masks,
        expected_training_seeds=seeds,
        expected_volume_ids=volumes,
    )
    interaction_by_volume_seed = factorial_interaction_log_ratios(
        metrics,
        conditions=primary_conditions,
        expected_mask_seeds=masks,
        expected_training_seeds=seeds,
        expected_volume_ids=volumes,
    )
    interaction_per_volume = interaction_by_volume_seed.groupby(
        "volume_id", observed=True, sort=True
    ).mean()
    raw_p_values["factorial_interaction"] = studentized_wild_bootstrap_pvalue(
        interaction_per_volume,
        permutations=pvalue_replicates,
        seed=_derived_seed(analysis_seed, "factorial_interaction:studentized-wild-bootstrap"),
    )
    sensitivity_sign_flip_p_values["factorial_interaction"] = paired_sign_flip_pvalue(
        interaction_per_volume,
        permutations=locked_sign_flip_replicates,
        seed=_derived_seed(analysis_seed, "factorial_interaction:signflip-sensitivity"),
    )
    if tuple(raw_p_values) != tuple(locked["multiplicity_family"]):
        raise RuntimeError("computed estimands do not match the protocol-locked Holm family")
    adjusted = holm_adjust(raw_p_values)
    for name, record in comparison_results.items():
        record["composite"]["volume_studentized_wild_bootstrap_p_value_after_seed_averaging"] = (
            raw_p_values[name]
        )
        record["composite"]["sensitivity_volume_sign_flip_p_value_after_seed_averaging"] = (
            sensitivity_sign_flip_p_values[name]
        )
        record["composite"]["holm_adjusted_p_value"] = adjusted[name]
        record["composite"]["confirmatory_p_value_method"] = (
            "studentized_wild_bootstrap_on_seed_averaged_volume_contrasts"
        )
        record["composite"]["p_value_limitation"] = (
            "The studentized wild bootstrap is asymptotic and targets the acquisition-volume "
            "mean conditional on the fixed prespecified training checkpoints; the sign-flip "
            "value is retained only as a symmetry-sensitive diagnostic."
        )
    interactions["composite"] = interaction_composite.to_dict()
    interactions["composite"]["volume_studentized_wild_bootstrap_p_value_after_seed_averaging"] = (
        raw_p_values["factorial_interaction"]
    )
    interactions["composite"]["sensitivity_volume_sign_flip_p_value_after_seed_averaging"] = (
        sensitivity_sign_flip_p_values["factorial_interaction"]
    )
    interactions["composite"]["holm_adjusted_p_value"] = adjusted["factorial_interaction"]
    interactions["composite"]["confirmatory_p_value_method"] = (
        "studentized_wild_bootstrap_on_seed_averaged_volume_contrasts"
    )
    interactions["composite"]["p_value_limitation"] = (
        "The studentized wild bootstrap is asymptotic and targets the acquisition-volume "
        "mean conditional on the fixed prespecified training checkpoints; the sign-flip "
        "value is retained only as a symmetry-sensitive diagnostic."
    )

    c0 = summarize_paired_nmse(
        metrics,
        method="P",
        reference="B5",
        conditions=("C0",),
        bootstrap_replicates=bootstrap_replicates,
        confidence_level=confidence_level,
        negative_adaptation_threshold=degradation_threshold,
        seed=_derived_seed(analysis_seed, "P_vs_B5:C0"),
        expected_mask_seeds=masks,
        expected_training_seeds=seeds,
        expected_volume_ids=volumes,
    )
    p_vs_b5 = composite_objects["P_vs_B5"]
    minimum_gate = evaluate_minimum_improvement_gate(
        p_vs_b5,
        minimum_improvement=float(failures["minimum_relative_nmse_improvement_vs_b5"]),
    )
    minimum_effect_status = minimum_gate["protocol_default_status"]
    minimum_gate["effect_size_and_ci_status"] = minimum_effect_status
    minimum_gate["holm_adjusted_p_value"] = adjusted["P_vs_B5"]
    minimum_gate["family_wise_alpha"] = family_wise_alpha
    minimum_gate["protocol_default_rule"] = (
        "point_at_least_minimum_and_ci_excludes_zero_and_holm_adjusted_p_below_alpha"
    )
    minimum_gate["protocol_default_status"] = (
        "pass"
        if minimum_effect_status == "pass" and adjusted["P_vs_B5"] < family_wise_alpha
        else "fail"
    )
    no_harm_gate = evaluate_no_harm_gate(
        c0,
        maximum_nmse_ratio=1.0 + float(failures["maximum_id_degradation_vs_b5"]),
    )
    maximum_harm_fraction = float(failures["maximum_material_harm_rate"])
    if failures.get("material_harm_unit") != "volume_training_seed_cell":
        raise ValueError("protocol material_harm_unit must be volume_training_seed_cell")
    if failures.get("material_harm_scope") != [
        *primary_conditions,
        "primary_composite",
    ]:
        raise ValueError(
            "protocol material_harm_scope must list each primary condition and composite"
        )
    if failures.get("material_harm_gate_applies_separately_by_condition") is not True:
        raise ValueError("protocol must apply the material-harm gate separately")
    if failures.get("material_harm_claim_rule") != "upper_confidence_bound_fraction_le_maximum":
        raise ValueError("protocol material_harm_claim_rule must use the upper confidence bound")

    def harm_record(result: object) -> dict[str, object]:
        observed = result.fraction_volume_seed_cells_degradation_above_threshold
        upper = result.fraction_degradation_ci_high
        point_status = "pass" if observed <= maximum_harm_fraction else "fail"
        conservative_status = "pass" if upper <= maximum_harm_fraction else "fail"
        return {
            "maximum_fraction": maximum_harm_fraction,
            "relative_nmse_degradation_threshold": degradation_threshold,
            "observed_fraction": observed,
            "upper_confidence_bound_fraction": upper,
            "observed_point_rule_status": point_status,
            "conservative_ci_rule_status": conservative_status,
            "protocol_default_rule": ("upper_confidence_bound_fraction <= maximum_fraction"),
            "protocol_default_status": conservative_status,
        }

    harm_by_condition = {
        condition: harm_record(condition_objects["P_vs_B5"][condition])
        for condition in primary_conditions
    }
    harm_composite = harm_record(p_vs_b5)
    harm_statuses = [
        *(record["protocol_default_status"] for record in harm_by_condition.values()),
        harm_composite["protocol_default_status"],
    ]
    harm_gate = {
        "by_condition": harm_by_condition,
        "primary_composite": harm_composite,
        "protocol_default_status": (
            "pass" if all(status == "pass" for status in harm_statuses) else "fail"
        ),
    }
    p_vs_b4 = composite_objects["P_vs_B4"]
    benefit_vs_b4_passed = (
        p_vs_b4.nmse_ratio < 1.0
        and p_vs_b4.ratio_ci_high < 1.0
        and adjusted["P_vs_B4"] < family_wise_alpha
    )
    benefit_vs_b4_gate = {
        "observed_nmse_ratio": p_vs_b4.nmse_ratio,
        "upper_confidence_bound_nmse_ratio": p_vs_b4.ratio_ci_high,
        "holm_adjusted_p_value": adjusted["P_vs_B4"],
        "family_wise_alpha": family_wise_alpha,
        "decision_rule": (
            "point NMSE ratio < 1, upper confidence bound < 1, and Holm-adjusted p < alpha"
        ),
        "status": "pass" if benefit_vs_b4_passed else "fail",
    }
    interaction_passed = (
        interaction_composite.mean_log_nmse_interaction < 0.0
        and interaction_composite.log_interaction_ci_high < 0.0
        and adjusted["factorial_interaction"] < family_wise_alpha
    )
    interaction_gate = {
        "observed_log_nmse_interaction": interaction_composite.mean_log_nmse_interaction,
        "upper_confidence_bound_log_interaction": (interaction_composite.log_interaction_ci_high),
        "holm_adjusted_p_value": adjusted["factorial_interaction"],
        "family_wise_alpha": family_wise_alpha,
        "beneficial_direction": "negative",
        "decision_rule": (
            "point log interaction < 0, upper confidence bound < 0, and Holm-adjusted p < alpha"
        ),
        "status": "pass" if interaction_passed else "fail",
    }
    efficiency, time_gate, memory_gate = summarize_efficiency(resources, protocol)
    primary_statuses = [
        seal_gate["status"],
        minimum_gate["protocol_default_status"],
        benefit_vs_b4_gate["status"],
        interaction_gate["status"],
        no_harm_gate["status"],
        harm_gate["protocol_default_status"],
        time_gate["status"],
        memory_gate["status"],
    ]
    if "not_evaluable" in primary_statuses:
        claim_status = "not_evaluable"
    else:
        claim_status = "pass" if all(status == "pass" for status in primary_statuses) else "fail"
    return {
        "analysis_id": "safetta_mri_v3_confirmatory",
        "analysis_version": ANALYSIS_VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "protocol_study_id": protocol.get("study_id"),
        "protocol_schema_version": protocol.get("schema_version"),
        "analysis_status": claim_status,
        "status_interpretation": (
            "pass/fail evaluates prespecified claim gates; it is not a clinical-safety claim"
        ),
        "expected_design": {
            "design_id": design["design_id"],
            "slice_role_manifest_sha256": design["slice_role_manifest_sha256"],
            "training_seed_lock_mode": design["training_seed_lock_mode"],
            "n_volumes": len(volumes),
            "n_training_seeds": len(seeds),
            "n_mask_repetitions": len(masks),
        },
        "terminal_manifest": {
            "planned_design_sha256": terminal["planned_design_sha256"],
            "environment_snapshot_sha256": terminal["environment_snapshot_sha256"],
            "inference_calibration_sha256": terminal["inference_calibration_sha256"],
            "status_counts": terminal["status_counts"],
            "fallback_count": terminal["fallback_count"],
            "fallback_rate": terminal["fallback_rate"],
            "sensitivity_estimator_id": terminal["sensitivity_estimator_id"],
            "sensitivity_validation_sha256": terminal["sensitivity_validation_sha256"],
            "analysis_unit": terminal["analysis_unit"],
            "patient_disjointness": terminal["patient_disjointness"],
            "patient_disjoint_limitation": terminal["patient_disjoint_limitation"],
        },
        "independence": {
            "analysis_unit": terminal["analysis_unit"],
            "patient_disjointness": terminal["patient_disjointness"],
            "patient_disjoint_limitation": terminal["patient_disjoint_limitation"],
            "patient_level_claim_permitted": False,
            "bootstrap_clusters": ["acquisition_volume"],
            "limitation": (
                "No authorized volume-to-patient grouping key is available; inference is "
                "clustered by acquisition volume and cannot support a patient-level claim."
            ),
        },
        "analysis_parameters": {
            "primary_conditions": list(primary_conditions),
            "analysis_unit": LOCKED_ANALYSIS_UNIT,
            "patient_disjointness": LOCKED_PATIENT_DISJOINTNESS,
            "bootstrap_replicates": bootstrap_replicates,
            "confidence_level": confidence_level,
            "family_wise_alpha": family_wise_alpha,
            "bootstrap_scheme": FIXED_SEED_BOOTSTRAP_SCHEME,
            "training_seed_role": FIXED_SEED_ROLE,
            "inferential_population": FIXED_SEED_INFERENTIAL_POPULATION,
            "analysis_seed": analysis_seed,
            "pvalue_replicates": pvalue_replicates,
            "sign_flip_sensitivity_replicates": locked_sign_flip_replicates,
            "multiplicity": "holm",
            "multiplicity_family": list(locked["multiplicity_family"]),
            "secondary_comparisons": [
                {"method": method, "reference": reference}
                for method, reference in tuple(locked["secondary_comparisons"])
            ],
        },
        "inputs": provenance,
        "seal_binding": seal_gate,
        "results": {
            "comparisons": comparison_results,
            "secondary_comparisons": secondary_comparison_results,
            "factorial_log_nmse_interaction": interactions,
            "C0_P_vs_B5": c0.to_dict(),
            "fallbacks": _fallback_summary(terminal),
            "efficiency": efficiency,
        },
        "gates": {
            "seal_binding": seal_gate,
            "minimum_improvement_vs_B5": minimum_gate,
            "benefit_vs_B4": benefit_vs_b4_gate,
            "factorial_interaction": interaction_gate,
            "C0_no_harm_vs_B5": no_harm_gate,
            "degradation_fraction": harm_gate,
            "adaptation_time": time_gate,
            "peak_memory": memory_gate,
        },
    }


def _provenance_entry(path: Path) -> dict[str, str]:
    return {"filename": path.name, "sha256": _hash_file(path)}


def _read_bundle_artifact(path: Path, bundle: Mapping[str, object], *, role: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"result-bundle {role} must remain a non-symlink regular file")
    artifacts = bundle.get("artifacts")
    if not isinstance(artifacts, Mapping) or not isinstance(artifacts.get(role), Mapping):
        raise ValueError(f"verified result-bundle has no {role} artifact record")
    record = artifacts[role]
    payload = path.read_bytes()
    if len(payload) != record.get("size_bytes") or hashlib.sha256(
        payload
    ).hexdigest() != record.get("sha256"):
        raise ValueError(f"result-bundle {role} changed after bundle verification")
    return payload


def _publish_analysis_output(output_path: Path, payload: bytes, *, project_root: Path) -> None:
    """Publish one immutable analysis artifact via an exclusive same-directory hard link."""

    if output_path.is_symlink():
        raise ValueError("analysis output must not be a symlink")
    target = output_path.resolve(strict=False)
    try:
        relative = target.relative_to(project_root)
    except ValueError as exc:
        raise ValueError("analysis output must be below project_root") from exc
    if not relative.parts:
        raise ValueError("analysis output must be below project_root")
    if target.exists() or target.is_symlink():
        raise FileExistsError("formal analysis output is immutable and must not already exist")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    published = False
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY
        descriptor = os.open(temporary, flags, 0o600)
        try:
            written = os.write(descriptor, payload)
            if written != len(payload):
                raise OSError("short temporary analysis-output write")
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.link(temporary, target)
        published = True
    except Exception:
        if published:
            target.unlink(missing_ok=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--expected-design", required=True, type=Path)
    parser.add_argument("--terminal-manifest", required=True, type=Path)
    parser.add_argument("--raw-outcomes", required=True, type=Path)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--resources", required=True, type=Path)
    parser.add_argument("--result-bundle", required=True, type=Path)
    parser.add_argument("--seal-manifest", required=True, type=Path)
    parser.add_argument("--protocol-document", required=True, type=Path)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--pvalue-replicates",
        type=int,
        help="Optional assertion; must equal protocol pvalue_replicates",
    )
    parser.add_argument(
        "--analysis-seed",
        type=int,
        help="Optional assertion; must equal protocol analysis_seed",
    )
    args = parser.parse_args()
    if args.pvalue_replicates is not None and args.pvalue_replicates < 100:
        parser.error("--pvalue-replicates must be at least 100")
    root_path = args.project_root.resolve(strict=True)
    if not root_path.is_dir():
        parser.error("--project-root must be a directory")
    metrics_path = args.metrics.resolve()
    protocol_path = args.protocol.resolve()
    design_path = args.expected_design.resolve()
    terminal_path = args.terminal_manifest.resolve()
    raw_path = args.raw_outcomes.resolve()
    ledger_path = args.ledger.resolve()
    resources_path = args.resources.resolve()
    result_bundle_path = args.result_bundle.resolve()
    seal_path = args.seal_manifest.resolve()
    document_path = args.protocol_document.resolve()
    bindings = verify_result_bindings(
        project_root=root_path,
        seal_manifest_path=seal_path,
        planned_design_path=design_path,
    )
    result_bundle = verify_materialized_result_bundle(
        project_root=root_path,
        bindings=bindings,
        result_bundle_path=result_bundle_path,
        raw_outcomes_path=raw_path,
        terminal_manifest_path=terminal_path,
        ledger_path=ledger_path,
        metrics_path=metrics_path,
        resources_path=resources_path,
    )
    metrics_payload = _read_bundle_artifact(metrics_path, result_bundle, role="metrics")
    resources_payload = _read_bundle_artifact(resources_path, result_bundle, role="resources")
    terminal_payload = _read_bundle_artifact(terminal_path, result_bundle, role="terminal_manifest")
    metrics = pd.read_csv(io.BytesIO(metrics_payload))
    protocol = _load_mapping(protocol_path, label="protocol")
    manifest = _load_mapping(design_path, label="expected-design")
    design = validate_expected_design(manifest, protocol)
    seal_manifest = _load_mapping(seal_path, label="seal manifest")
    seal_binding = validate_seal_binding(
        seal_manifest,
        seal_manifest_path=seal_path,
        project_root=root_path,
        protocol_config_path=protocol_path,
        protocol_document_path=document_path,
        expected_design_path=design_path,
    )
    terminal_manifest = yaml.safe_load(terminal_payload.decode("utf-8"))
    if not isinstance(terminal_manifest, Mapping):
        raise ValueError("terminal manifest must contain one mapping object")
    terminal = validate_terminal_manifest(
        terminal_manifest,
        design,
        protocol,
        planned_design_sha256=_hash_file(design_path),
        seal_binding=seal_binding,
    )
    validate_metrics_against_design(metrics, design, terminal)
    resources = pd.read_csv(io.BytesIO(resources_payload))
    resources = validate_resources_against_design(resources, design, terminal, protocol)
    provenance = {
        "result_bundle": _provenance_entry(result_bundle_path),
        "raw_outcomes": {
            "filename": raw_path.name,
            "sha256": result_bundle["artifacts"]["raw_outcomes"]["sha256"],
        },
        "metrics": {
            "filename": metrics_path.name,
            "sha256": result_bundle["artifacts"]["metrics"]["sha256"],
        },
        "ledger": {
            "filename": ledger_path.name,
            "sha256": result_bundle["artifacts"]["ledger"]["sha256"],
        },
        "resources": {
            "filename": resources_path.name,
            "sha256": result_bundle["artifacts"]["resources"]["sha256"],
        },
        "protocol": _provenance_entry(protocol_path),
        "expected_design": _provenance_entry(design_path),
        "terminal_manifest": {
            "filename": terminal_path.name,
            "sha256": result_bundle["artifacts"]["terminal_manifest"]["sha256"],
        },
        "seal_manifest": _provenance_entry(seal_path),
        "protocol_document": _provenance_entry(document_path),
        "environment_snapshot": {
            "filename": Path(str(seal_binding["environment_snapshot_relative_path"])).name,
            "sha256": seal_binding["environment_snapshot_sha256"],
        },
    }
    output = run_analysis(
        metrics,
        protocol,
        design,
        terminal,
        resources=resources,
        seal_binding=seal_binding,
        analysis_seed=args.analysis_seed,
        pvalue_replicates=args.pvalue_replicates,
        provenance=provenance,
    )
    output_path = args.output.resolve()
    serialized = (json.dumps(output, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _publish_analysis_output(output_path, serialized, project_root=root_path)
    print(output_path.name)


if __name__ == "__main__":
    main()
