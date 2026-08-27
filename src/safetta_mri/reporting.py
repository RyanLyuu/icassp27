"""Fail-closed rendering of sealed analysis results into manuscript-ready evidence.

This module is deliberately a renderer, not a second statistical analysis.  It verifies
the exact analysis/result-bundle byte chain, rematerializes every descriptive number that
it publishes from the bound metrics and resources, and records that inferential quantities
remain the responsibility of the sealed analysis artifact.  It never exports MRI images.
"""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import math
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from safetta_mri.provenance import canonical_config_bytes, canonical_config_hash
from safetta_mri.results import DESIGN_KEYS, METRIC_COLUMNS, RESOURCE_COLUMNS

REPORT_SCHEMA_VERSION = 1
REPORT_RENDERER_VERSION = "1.0.0"
REPORT_OUTPUT_FILENAMES = {
    "main_results_csv": "main-results.csv",
    "condition_results_csv": "condition-results.csv",
    "reliability_csv": "reliability.csv",
    "efficiency_csv": "efficiency.csv",
    "figure_data_json": "figure-data.json",
    "image_selection_manifest_json": "image-selection-manifest.json",
    "latex_results_fragment": "results-fragment.tex",
}
REPORT_BUNDLE_FILENAME = "result-report-bundle.json"

_SHA256 = re.compile(r"[0-9a-f]{64}")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_FORBIDDEN_OUTPUT_KEY = re.compile(
    r"(?:patient(?:_?id|_?name)?|subject(?:_?id)?|raw_?path|source_?path|file_?path)", re.I
)


@dataclass(frozen=True, slots=True)
class ResultReportArtifacts:
    """Complete immutable payload set prepared before transactional publication."""

    output_payloads: Mapping[str, bytes]
    bundle_payload: bytes
    bundle: Mapping[str, object]


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _strict_json(payload: bytes, *, label: str) -> dict[str, object]:
    if not payload:
        raise ValueError(f"{label} must not be empty")
    try:
        parsed = json.loads(
            payload,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"{label} is invalid strict JSON") from exc
    if not isinstance(parsed, Mapping):
        raise ValueError(f"{label} must contain one object")
    _assert_finite_json(parsed, location=label)
    return dict(parsed)


def _assert_finite_json(value: object, *, location: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite number at {location}")
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_finite_json(item, location=f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite_json(item, location=f"{location}[{index}]")


def _mapping(value: object, *, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _sequence(value: object, *, label: str) -> Sequence[object]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    return value


def _finite(value: object, *, label: str, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0):
        qualifier = "finite and strictly positive" if positive else "finite"
        raise ValueError(f"{label} must be {qualifier}")
    return result


def _integer(value: object, *, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _identifier(value: object, *, label: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"{label} must be a path-free identifier")
    return value


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _artifact(payload: bytes, *, filename: str | None = None) -> dict[str, object]:
    result: dict[str, object] = {"sha256": _sha256(payload), "size_bytes": len(payload)}
    if filename is not None:
        result["filename"] = filename
    return result


def _canonical_utc_timestamp(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value.endswith("+00:00"):
        raise ValueError(f"{label} must be a canonical UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{label} must be valid ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError(f"{label} must use UTC")
    if parsed.astimezone(UTC).isoformat(timespec="microseconds") != value:
        raise ValueError(f"{label} must use canonical microsecond precision")
    return value


def _canonical_json_bytes(value: Mapping[str, object]) -> bytes:
    return canonical_config_bytes(dict(value)) + b"\n"


def _validate_result_bundle(bundle: Mapping[str, object]) -> Mapping[str, object]:
    required = {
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
        "execution_config_sha256",
        "verified_context_sha256",
        "materialized_at_utc",
        "artifacts",
        "bundle_manifest_sha256",
    }
    if set(bundle) != required or bundle.get("schema_version") != 1:
        raise ValueError("result bundle schema drift or unsupported schema_version")
    _identifier(bundle.get("design_id"), label="result bundle design_id")
    for field in required - {
        "schema_version",
        "design_id",
        "materialized_at_utc",
        "artifacts",
        "bundle_manifest_sha256",
    }:
        value = bundle.get(field)
        if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
            raise ValueError(f"result bundle {field} must be a lowercase SHA-256")
    _canonical_utc_timestamp(bundle.get("materialized_at_utc"), label="result bundle timestamp")
    claimed = bundle.get("bundle_manifest_sha256")
    if not isinstance(claimed, str) or _SHA256.fullmatch(claimed) is None:
        raise ValueError("result bundle has an invalid canonical digest")
    digest_payload = dict(bundle)
    digest_payload.pop("bundle_manifest_sha256")
    if canonical_config_hash(digest_payload) != claimed:
        raise ValueError("result bundle internal canonical digest is invalid")
    artifacts = _mapping(bundle.get("artifacts"), label="result bundle artifacts")
    if set(artifacts) != {"raw_outcomes", "terminal_manifest", "ledger", "metrics", "resources"}:
        raise ValueError("result bundle artifact roles drifted")
    for role, value in artifacts.items():
        record = _mapping(value, label=f"result bundle artifact {role}")
        if set(record) != {"sha256", "size_bytes"}:
            raise ValueError(f"result bundle artifact {role} schema drift")
        digest = record.get("sha256")
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ValueError(f"result bundle artifact {role} has an invalid SHA-256")
        _integer(record.get("size_bytes"), label=f"result bundle artifact {role} size", minimum=1)
    return artifacts


def _verify_bound_artifact(payload: bytes, artifacts: Mapping[str, object], *, role: str) -> None:
    record = _mapping(artifacts.get(role), label=f"result bundle artifact {role}")
    if record.get("sha256") != _sha256(payload) or record.get("size_bytes") != len(payload):
        raise ValueError(f"{role} exact bytes drifted from the result bundle")


def _verify_analysis_binding(
    analysis: Mapping[str, object],
    *,
    analysis_paths: Mapping[str, str],
    input_payloads: Mapping[str, bytes],
) -> None:
    inputs = _mapping(analysis.get("inputs"), label="analysis inputs")
    for role in ("result_bundle", "raw_outcomes", "metrics", "resources"):
        record = _mapping(inputs.get(role), label=f"analysis input {role}")
        if record.get("sha256") != _sha256(input_payloads[role]):
            raise ValueError(f"analysis input {role} hash does not match supplied exact bytes")
        if record.get("filename") != analysis_paths[role]:
            raise ValueError(f"analysis input {role} filename binding does not match")


def _verify_analysis_context(
    analysis: Mapping[str, object], result_bundle: Mapping[str, object]
) -> None:
    """Require the analysis seal summary to identify the same verified result context."""

    seal = _mapping(analysis.get("seal_binding"), label="analysis seal_binding")
    field_map = {
        "expected_design_sha256": "planned_design_sha256",
        "seal_manifest_sha256": "seal_manifest_sha256",
        "protocol_config_sha256": "protocol_config_sha256",
        "protocol_document_sha256": "protocol_document_sha256",
        "implementation_manifest_sha256": "implementation_manifest_sha256",
        "environment_snapshot_sha256": "environment_snapshot_sha256",
        "source_checkpoint_manifest_sha256": "source_checkpoint_manifest_sha256",
        "slice_role_manifest_sha256": "slice_role_manifest_sha256",
        "sensitivity_validation_sha256": "sensitivity_validation_sha256",
        "inference_calibration_sha256": "inference_calibration_sha256",
    }
    for analysis_field, bundle_field in field_map.items():
        if seal.get(analysis_field) != result_bundle.get(bundle_field):
            raise ValueError(
                f"analysis seal {analysis_field} does not match the result-bundle context"
            )
    if seal.get("sensitivity_validation_decision") != "accepted":
        raise ValueError("analysis seal lacks accepted sensitivity validation")
    if seal.get("inference_calibration_decision") != "accepted":
        raise ValueError("analysis seal lacks accepted inference calibration")
    terminal = _mapping(analysis.get("terminal_manifest"), label="terminal manifest summary")
    for field in (
        "planned_design_sha256",
        "environment_snapshot_sha256",
        "sensitivity_validation_sha256",
        "inference_calibration_sha256",
    ):
        if terminal.get(field) != result_bundle.get(field):
            raise ValueError(f"analysis terminal {field} does not match the result bundle")
    expected = _mapping(analysis.get("expected_design"), label="analysis expected_design")
    if expected.get("slice_role_manifest_sha256") != result_bundle.get(
        "slice_role_manifest_sha256"
    ):
        raise ValueError(
            "analysis expected-design slice-role hash does not match the result bundle"
        )


def _parse_bool(text: str, *, label: str) -> bool:
    if text == "True":
        return True
    if text == "False":
        return False
    raise ValueError(f"{label} must be True or False")


def _parse_csv(payload: bytes, *, columns: Sequence[str], label: str) -> list[dict[str, str]]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} must be UTF-8") from exc
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if reader.fieldnames != list(columns) or len(set(reader.fieldnames or [])) != len(columns):
        raise ValueError(f"{label} header does not exactly match the formal schema")
    rows: list[dict[str, str]] = []
    for index, raw in enumerate(reader, start=2):
        if None in raw or any(value is None for value in raw.values()):
            raise ValueError(f"{label} row {index} has a malformed or missing cell")
        rows.append({str(key): str(value) for key, value in raw.items()})
    if not rows:
        raise ValueError(f"{label} must contain at least one row")
    return rows


def _design_key_from_mapping(
    record: Mapping[str, object], *, label: str
) -> tuple[str, str, int, int, str]:
    return (
        _identifier(record.get("volume_id"), label=f"{label}.volume_id"),
        _identifier(record.get("condition_id"), label=f"{label}.condition_id"),
        _integer(record.get("mask_seed"), label=f"{label}.mask_seed"),
        _integer(record.get("training_seed"), label=f"{label}.training_seed"),
        _identifier(record.get("method"), label=f"{label}.method"),
    )


def _design_key_from_csv(row: Mapping[str, str], *, label: str) -> tuple[str, str, int, int, str]:
    try:
        mask_seed = int(row["mask_seed"])
        training_seed = int(row["training_seed"])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{label} seeds must be canonical integers") from exc
    if str(mask_seed) != row["mask_seed"] or str(training_seed) != row["training_seed"]:
        raise ValueError(f"{label} seeds must use canonical integer text")
    return (
        _identifier(row.get("volume_id"), label=f"{label}.volume_id"),
        _identifier(row.get("condition_id"), label=f"{label}.condition_id"),
        _integer(mask_seed, label=f"{label}.mask_seed"),
        _integer(training_seed, label=f"{label}.training_seed"),
        _identifier(row.get("method"), label=f"{label}.method"),
    )


def _load_raw_records(payload: bytes) -> dict[tuple[str, str, int, int, str], dict[str, object]]:
    if not payload or not payload.endswith(b"\n"):
        raise ValueError("raw outcomes must be non-empty complete JSONL")
    records: dict[tuple[str, str, int, int, str], dict[str, object]] = {}
    run_ids: set[str] = set()
    for index, line in enumerate(payload.splitlines(), start=1):
        if not line:
            raise ValueError(f"raw outcomes contain a blank line at {index}")
        record = _strict_json(line, label=f"raw outcome line {index}")
        key = _design_key_from_mapping(record, label=f"raw outcome line {index}")
        if key in records:
            raise ValueError("raw outcomes contain a duplicate design cell")
        run_id = _identifier(record.get("run_id"), label=f"raw outcome line {index}.run_id")
        if run_id in run_ids:
            raise ValueError("raw outcomes contain a duplicate run_id")
        status = record.get("status")
        if status not in {"completed", "completed_with_fallback"}:
            raise ValueError("an evaluable report requires a deployed result for every raw cell")
        metric = _mapping(record.get("metrics"), label=f"raw outcome line {index}.metrics")
        _finite(metric.get("nmse"), label=f"raw outcome line {index}.metrics.nmse", positive=True)
        for field in ("adaptation_seconds", "frozen_inference_seconds", "peak_memory_bytes"):
            value = record.get(field)
            if value is not None:
                _finite(value, label=f"raw outcome line {index}.{field}")
        records[key] = record
        run_ids.add(run_id)
    return records


def _normalized_metric_rows(
    payload: bytes,
) -> dict[tuple[str, str, int, int, str], dict[str, object]]:
    rows = _parse_csv(payload, columns=METRIC_COLUMNS, label="metrics CSV")
    normalized: dict[tuple[str, str, int, int, str], dict[str, object]] = {}
    numeric_fields = ("nmse", "ssim", "missing_k_nmse", "data_range")
    for index, row in enumerate(rows, start=2):
        key = _design_key_from_csv(row, label=f"metrics row {index}")
        if key in normalized:
            raise ValueError("metrics CSV contains a duplicate design cell")
        item: dict[str, object] = {
            field: value for field, value in zip(DESIGN_KEYS, key, strict=True)
        }
        for field in numeric_fields:
            try:
                item[field] = _finite(float(row[field]), label=f"metrics row {index}.{field}")
            except ValueError as exc:
                raise ValueError(f"metrics row {index}.{field} is not finite numeric text") from exc
        if float(item["nmse"]) <= 0.0 or float(item["data_range"]) <= 0.0:
            raise ValueError("metrics NMSE and data_range must be strictly positive")
        psnr_flag = _parse_bool(
            row["psnr_is_positive_infinity"], label=f"metrics row {index}.psnr flag"
        )
        item["psnr_is_positive_infinity"] = psnr_flag
        if row["psnr_db"] == "":
            item["psnr_db"] = None
        else:
            try:
                item["psnr_db"] = _finite(
                    float(row["psnr_db"]), label=f"metrics row {index}.psnr_db"
                )
            except ValueError as exc:
                raise ValueError(f"metrics row {index}.psnr_db is invalid") from exc
        try:
            n_slices = int(row["n_slices"])
        except ValueError as exc:
            raise ValueError(f"metrics row {index}.n_slices is invalid") from exc
        if str(n_slices) != row["n_slices"]:
            raise ValueError(f"metrics row {index}.n_slices is not canonical")
        item["n_slices"] = _integer(n_slices, label="n_slices", minimum=1)
        item["nmse_is_zero"] = _parse_bool(
            row["nmse_is_zero"], label=f"metrics row {index}.nmse_is_zero"
        )
        digest = row["slice_role_sha256"]
        if _SHA256.fullmatch(digest) is None:
            raise ValueError(f"metrics row {index}.slice_role_sha256 is invalid")
        item["slice_role_sha256"] = digest
        if row["endpoint_slice_scope"] != "full_volume_all_slices":
            raise ValueError("metrics must retain the full-volume endpoint scope")
        item["endpoint_slice_scope"] = row["endpoint_slice_scope"]
        normalized[key] = item
    return normalized


def _normalized_resource_rows(
    payload: bytes,
) -> dict[tuple[str, str, int, int, str], dict[str, object]]:
    rows = _parse_csv(payload, columns=RESOURCE_COLUMNS, label="resources CSV")
    normalized: dict[tuple[str, str, int, int, str], dict[str, object]] = {}
    for index, row in enumerate(rows, start=2):
        key = _design_key_from_csv(row, label=f"resources row {index}")
        if key in normalized:
            raise ValueError("resources CSV contains a duplicate design cell")
        item: dict[str, object] = {
            field: value for field, value in zip(DESIGN_KEYS, key, strict=True)
        }
        for field in ("adaptation_seconds", "frozen_inference_seconds"):
            try:
                value = float(row[field])
            except ValueError as exc:
                raise ValueError(f"resources row {index}.{field} is invalid") from exc
            item[field] = _finite(value, label=f"resources row {index}.{field}")
            if value < 0.0:
                raise ValueError(f"resources row {index}.{field} must be nonnegative")
        for field in ("peak_memory_bytes", "frozen_peak_memory_bytes"):
            try:
                value = int(row[field])
            except ValueError as exc:
                raise ValueError(f"resources row {index}.{field} is invalid") from exc
            if str(value) != row[field]:
                raise ValueError(f"resources row {index}.{field} is not canonical")
            item[field] = _integer(value, label=f"resources row {index}.{field}", minimum=1)
        if row["terminal_status"] not in {"frozen", "adapted", "frozen_fallback"}:
            raise ValueError(f"resources row {index}.terminal_status is invalid")
        item["terminal_status"] = row["terminal_status"]
        item["fallback_used"] = _parse_bool(
            row["fallback_used"], label=f"resources row {index}.fallback_used"
        )
        normalized[key] = item
    return normalized


def _assert_close(observed: object, expected: object, *, label: str) -> None:
    if expected is None:
        if observed is not None:
            raise ValueError(f"{label} drifted from the raw outcome")
        return
    left = _finite(observed, label=label)
    right = _finite(expected, label=f"raw {label}")
    if not math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError(f"{label} drifted from the raw outcome")


def _verify_rows_against_raw(
    raw: Mapping[tuple[str, str, int, int, str], Mapping[str, object]],
    metrics: Mapping[tuple[str, str, int, int, str], Mapping[str, object]],
    resources: Mapping[tuple[str, str, int, int, str], Mapping[str, object]],
) -> None:
    if set(raw) != set(metrics) or set(raw) != set(resources):
        raise ValueError("raw outcomes, metrics, and resources do not exactly cover the same grid")
    dimensions = [sorted({key[index] for key in raw}) for index in range(5)]
    if set(itertools.product(*dimensions)) != set(raw):
        raise ValueError("formal reporting inputs have a missing Cartesian design cell")
    if set(dimensions[4]) != {"B3", "B4", "B5", "P"}:
        raise ValueError("formal reporting grid must contain exactly B3/B4/B5/P")
    for key, record in raw.items():
        metric = _mapping(record.get("metrics"), label=f"raw metrics {key}")
        csv_metric = metrics[key]
        for field in (
            "nmse",
            "psnr_db",
            "ssim",
            "missing_k_nmse",
            "data_range",
            "n_slices",
        ):
            _assert_close(csv_metric[field], metric.get(field), label=f"metrics {key}.{field}")
        for field in ("psnr_is_positive_infinity", "nmse_is_zero", "slice_role_sha256"):
            if csv_metric[field] != metric.get(field):
                raise ValueError(f"metrics {key}.{field} drifted from the raw outcome")

        csv_resource = resources[key]
        method = key[4]
        adapted = method in {"B4", "P"}
        expected_adaptation = record.get("adaptation_seconds") if adapted else 0.0
        _assert_close(
            csv_resource["adaptation_seconds"],
            expected_adaptation,
            label=f"resources {key}.adaptation_seconds",
        )
        if adapted:
            pair_method = "B3" if method == "B4" else "B5"
            pair = raw[(*key[:4], pair_method)]
            expected_frozen_seconds = pair.get("frozen_inference_seconds")
            expected_frozen_peak = pair.get("peak_memory_bytes")
            expected_terminal = (
                "frozen_fallback"
                if record.get("status") == "completed_with_fallback"
                else "adapted"
            )
        else:
            expected_frozen_seconds = record.get("frozen_inference_seconds")
            expected_frozen_peak = record.get("peak_memory_bytes")
            expected_terminal = "frozen"
        _assert_close(
            csv_resource["frozen_inference_seconds"],
            expected_frozen_seconds,
            label=f"resources {key}.frozen_inference_seconds",
        )
        _assert_close(
            csv_resource["peak_memory_bytes"],
            record.get("peak_memory_bytes"),
            label=f"resources {key}.peak_memory_bytes",
        )
        _assert_close(
            csv_resource["frozen_peak_memory_bytes"],
            expected_frozen_peak,
            label=f"resources {key}.frozen_peak_memory_bytes",
        )
        if csv_resource["terminal_status"] != expected_terminal:
            raise ValueError(f"resources {key}.terminal_status drifted from raw outcomes")
        if csv_resource["fallback_used"] != (record.get("status") == "completed_with_fallback"):
            raise ValueError(f"resources {key}.fallback_used drifted from raw outcomes")


def _mask_averaged_nmse(
    metrics: Mapping[tuple[str, str, int, int, str], Mapping[str, object]],
) -> dict[tuple[str, str, int, str], float]:
    grouped: dict[tuple[str, str, int, str], list[float]] = {}
    for key, record in metrics.items():
        grouped.setdefault((key[0], key[1], key[3], key[4]), []).append(float(record["nmse"]))
    return {key: math.fsum(values) / len(values) for key, values in grouped.items()}


def _comparison_values(
    mask_averaged: Mapping[tuple[str, str, int, str], float],
    *,
    method: str,
    reference: str,
    conditions: Sequence[str],
) -> tuple[float, dict[str, float]]:
    volumes = sorted({key[0] for key in mask_averaged})
    seeds = sorted({key[2] for key in mask_averaged})
    by_volume: dict[str, float] = {}
    all_values: list[float] = []
    for volume in volumes:
        per_seed: list[float] = []
        for seed in seeds:
            per_condition = [
                math.log(mask_averaged[(volume, condition, seed, method)])
                - math.log(mask_averaged[(volume, condition, seed, reference)])
                for condition in conditions
            ]
            per_seed.append(math.fsum(per_condition) / len(per_condition))
        by_volume[volume] = math.fsum(per_seed) / len(per_seed)
        all_values.extend(per_seed)
    return math.fsum(all_values) / len(all_values), by_volume


def _interaction_value(
    mask_averaged: Mapping[tuple[str, str, int, str], float], conditions: Sequence[str]
) -> float:
    volumes = sorted({key[0] for key in mask_averaged})
    seeds = sorted({key[2] for key in mask_averaged})
    values: list[float] = []
    for volume in volumes:
        for seed in seeds:
            condition_values = []
            for condition in conditions:
                value = (
                    math.log(mask_averaged[(volume, condition, seed, "P")])
                    - math.log(mask_averaged[(volume, condition, seed, "B5")])
                    - math.log(mask_averaged[(volume, condition, seed, "B4")])
                    + math.log(mask_averaged[(volume, condition, seed, "B3")])
                )
                condition_values.append(value)
            values.append(math.fsum(condition_values) / len(condition_values))
    return math.fsum(values) / len(values)


def _validate_analysis_and_points(
    analysis: Mapping[str, object],
    metrics: Mapping[tuple[str, str, int, int, str], Mapping[str, object]],
) -> tuple[tuple[str, ...], dict[str, float]]:
    if analysis.get("analysis_version") != "3.0.0":
        raise ValueError("renderer supports only formal analysis_version=3.0.0")
    status = analysis.get("analysis_status")
    if status == "not_evaluable":
        raise ValueError("analysis_status=not_evaluable cannot be rendered as paper results")
    if status not in {"pass", "fail"}:
        raise ValueError("analysis_status must be pass or fail")
    seal = _mapping(analysis.get("seal_binding"), label="analysis seal_binding")
    seal_gate = _mapping(
        _mapping(analysis.get("gates"), label="analysis gates").get("seal_binding"),
        label="analysis gate seal_binding",
    )
    if seal.get("status") != "pass" or seal_gate.get("status") != "pass":
        raise ValueError("analysis must have a verified passing seal binding")
    independence = _mapping(analysis.get("independence"), label="analysis independence")
    if (
        independence.get("patient_disjoint_limitation") is not True
        or independence.get("patient_level_claim_permitted") is not False
    ):
        raise ValueError("analysis dropped the patient-grouping limitation")
    parameters = _mapping(analysis.get("analysis_parameters"), label="analysis parameters")
    raw_conditions = _sequence(parameters.get("primary_conditions"), label="primary_conditions")
    conditions = tuple(_identifier(value, label="primary condition") for value in raw_conditions)
    if not conditions or "C0" in conditions:
        raise ValueError("primary_conditions must be non-empty and exclude the C0 safety condition")

    expected = _mapping(analysis.get("expected_design"), label="analysis expected_design")
    volumes = {key[0] for key in metrics}
    seeds = {key[3] for key in metrics}
    masks = {key[2] for key in metrics}
    if (
        expected.get("n_volumes") != len(volumes)
        or expected.get("n_training_seeds") != len(seeds)
        or expected.get("n_mask_repetitions") != len(masks)
    ):
        raise ValueError("analysis design counts do not match bound metrics")
    conditions_in_metrics = {key[1] for key in metrics}
    if conditions_in_metrics != {"C0", *conditions}:
        raise ValueError("analysis conditions do not exactly match the complete metric grid")

    mask_averaged = _mask_averaged_nmse(metrics)
    results = _mapping(analysis.get("results"), label="analysis results")
    comparisons = _mapping(results.get("comparisons"), label="analysis comparisons")
    secondary = _mapping(results.get("secondary_comparisons"), label="secondary comparisons")
    point_values: dict[str, float] = {}
    for name, method, reference, container in (
        ("P_vs_B5", "P", "B5", comparisons),
        ("P_vs_B4", "P", "B4", comparisons),
        ("B5_vs_B3", "B5", "B3", secondary),
    ):
        record = _mapping(container.get(name), label=f"analysis comparison {name}")
        composite = _mapping(record.get("composite"), label=f"analysis {name} composite")
        point, _ = _comparison_values(
            mask_averaged, method=method, reference=reference, conditions=conditions
        )
        _assert_close(
            composite.get("mean_log_ratio"), point, label=f"analysis {name}.mean_log_ratio"
        )
        _assert_close(
            composite.get("nmse_ratio"), math.exp(point), label=f"analysis {name}.nmse_ratio"
        )
        _assert_close(
            composite.get("relative_nmse_change"),
            math.expm1(point),
            label=f"analysis {name}.relative_nmse_change",
        )
        point_values[name] = point
        by_condition = _mapping(record.get("by_condition"), label=f"analysis {name}.by_condition")
        if set(by_condition) != set(conditions):
            raise ValueError(f"analysis {name} does not exactly cover primary conditions")
        for condition in conditions:
            condition_record = _mapping(
                by_condition[condition], label=f"analysis {name}.{condition}"
            )
            value, _ = _comparison_values(
                mask_averaged,
                method=method,
                reference=reference,
                conditions=(condition,),
            )
            _assert_close(
                condition_record.get("mean_log_ratio"),
                value,
                label=f"analysis {name}.{condition}.mean_log_ratio",
            )

    c0 = _mapping(results.get("C0_P_vs_B5"), label="analysis C0_P_vs_B5")
    c0_value, _ = _comparison_values(mask_averaged, method="P", reference="B5", conditions=("C0",))
    _assert_close(c0.get("mean_log_ratio"), c0_value, label="analysis C0 mean_log_ratio")
    point_values["C0_P_vs_B5"] = c0_value

    interaction = _mapping(
        results.get("factorial_log_nmse_interaction"), label="factorial interaction"
    )
    interaction_composite = _mapping(
        interaction.get("composite"), label="factorial interaction composite"
    )
    interaction_point = _interaction_value(mask_averaged, conditions)
    _assert_close(
        interaction_composite.get("mean_log_nmse_interaction"),
        interaction_point,
        label="analysis factorial interaction point",
    )
    interaction_conditions = _mapping(
        interaction.get("by_condition"), label="factorial interaction by_condition"
    )
    if set(interaction_conditions) != set(conditions):
        raise ValueError("factorial interaction does not exactly cover primary conditions")
    for condition in conditions:
        condition_point = _interaction_value(mask_averaged, (condition,))
        condition_record = _mapping(
            interaction_conditions[condition], label=f"factorial interaction {condition}"
        )
        _assert_close(
            condition_record.get("mean_log_nmse_interaction"),
            condition_point,
            label=f"factorial interaction {condition} point",
        )
    point_values["factorial_interaction"] = interaction_point
    return conditions, point_values


def _raw_number(value: object) -> str:
    if value is None:
        return ""
    _finite(value, label="reported number")
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _display(value: object, *, kind: str) -> str:
    if value is None:
        return ""
    number = _finite(value, label="display number")
    if kind == "percent":
        return f"{100.0 * number:.2f}%"
    if kind == "pvalue":
        return "<0.0001" if 0.0 <= number < 0.0001 else f"{number:.4f}"
    return f"{number:.4f}"


def _csv_payload(rows: Sequence[Mapping[str, object]], columns: Sequence[str]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        if set(row) != set(columns):
            raise ValueError("internal report row schema drift")
        writer.writerow(row)
    return output.getvalue().encode("utf-8")


def _main_rows(analysis: Mapping[str, object]) -> list[dict[str, object]]:
    results = _mapping(analysis["results"], label="analysis results")
    gates = _mapping(analysis["gates"], label="analysis gates")
    comparisons = _mapping(results["comparisons"], label="comparisons")
    secondary = _mapping(results["secondary_comparisons"], label="secondary comparisons")
    interaction = _mapping(results["factorial_log_nmse_interaction"], label="interaction")
    specifications = [
        (
            "P_vs_B5",
            _mapping(
                _mapping(comparisons["P_vs_B5"], label="P_vs_B5")["composite"],
                label="P_vs_B5 composite",
            ),
            "relative_nmse_change",
            "ci_low",
            "ci_high",
            "percent",
            _mapping(gates["minimum_improvement_vs_B5"], label="P_vs_B5 gate").get(
                "protocol_default_status"
            ),
            True,
        ),
        (
            "P_vs_B4",
            _mapping(
                _mapping(comparisons["P_vs_B4"], label="P_vs_B4")["composite"],
                label="P_vs_B4 composite",
            ),
            "relative_nmse_change",
            "ci_low",
            "ci_high",
            "percent",
            _mapping(gates["benefit_vs_B4"], label="P_vs_B4 gate").get("status"),
            True,
        ),
        (
            "factorial_interaction",
            _mapping(interaction["composite"], label="interaction composite"),
            "mean_log_nmse_interaction",
            "log_interaction_ci_low",
            "log_interaction_ci_high",
            "number",
            _mapping(gates["factorial_interaction"], label="interaction gate").get("status"),
            True,
        ),
        (
            "B5_vs_B3",
            _mapping(
                _mapping(secondary["B5_vs_B3"], label="B5_vs_B3")["composite"],
                label="B5_vs_B3 composite",
            ),
            "relative_nmse_change",
            "ci_low",
            "ci_high",
            "percent",
            "descriptive_only",
            False,
        ),
        (
            "C0_P_vs_B5",
            _mapping(results["C0_P_vs_B5"], label="C0_P_vs_B5"),
            "relative_nmse_change",
            "ci_low",
            "ci_high",
            "percent",
            _mapping(gates["C0_no_harm_vs_B5"], label="C0 gate").get("status"),
            True,
        ),
    ]
    rows = []
    for (
        name,
        record,
        estimate_field,
        low_field,
        high_field,
        kind,
        gate_status,
        claim_gate,
    ) in specifications:
        pvalue = record.get("holm_adjusted_p_value")
        rows.append(
            {
                "comparison": name,
                "scope": "C0" if name.startswith("C0_") else "primary_composite",
                "estimate_field": estimate_field,
                "estimate_raw": _raw_number(record.get(estimate_field)),
                "estimate_display": _display(record.get(estimate_field), kind=kind),
                "ci_low_raw": _raw_number(record.get(low_field)),
                "ci_low_display": _display(record.get(low_field), kind=kind),
                "ci_high_raw": _raw_number(record.get(high_field)),
                "ci_high_display": _display(record.get(high_field), kind=kind),
                "holm_adjusted_p_raw": _raw_number(pvalue),
                "holm_adjusted_p_display": _display(pvalue, kind="pvalue"),
                "gate_status": str(gate_status),
                "claim_gate": str(claim_gate).lower(),
            }
        )
    return rows


def _condition_rows(
    analysis: Mapping[str, object], conditions: Sequence[str]
) -> list[dict[str, object]]:
    results = _mapping(analysis["results"], label="analysis results")
    comparisons = _mapping(results["comparisons"], label="comparisons")
    secondary = _mapping(results["secondary_comparisons"], label="secondary")
    interaction = _mapping(results["factorial_log_nmse_interaction"], label="interaction")
    rows: list[dict[str, object]] = []
    for name, container in (
        ("P_vs_B5", comparisons),
        ("P_vs_B4", comparisons),
        ("B5_vs_B3", secondary),
    ):
        by_condition = _mapping(
            _mapping(container[name], label=name)["by_condition"], label=f"{name}.by_condition"
        )
        for condition in conditions:
            record = _mapping(by_condition[condition], label=f"{name}.{condition}")
            rows.append(
                {
                    "comparison": name,
                    "condition_id": condition,
                    "estimate_field": "relative_nmse_change",
                    "estimate_raw": _raw_number(record["relative_nmse_change"]),
                    "estimate_display": _display(record["relative_nmse_change"], kind="percent"),
                    "ci_low_raw": _raw_number(record["ci_low"]),
                    "ci_low_display": _display(record["ci_low"], kind="percent"),
                    "ci_high_raw": _raw_number(record["ci_high"]),
                    "ci_high_display": _display(record["ci_high"], kind="percent"),
                    "inferential_role": "condition_descriptive_no_separate_multiplicity_claim",
                }
            )
    by_condition = _mapping(interaction["by_condition"], label="interaction.by_condition")
    for condition in conditions:
        record = _mapping(by_condition[condition], label=f"interaction.{condition}")
        rows.append(
            {
                "comparison": "factorial_interaction",
                "condition_id": condition,
                "estimate_field": "mean_log_nmse_interaction",
                "estimate_raw": _raw_number(record["mean_log_nmse_interaction"]),
                "estimate_display": _display(record["mean_log_nmse_interaction"], kind="number"),
                "ci_low_raw": _raw_number(record["log_interaction_ci_low"]),
                "ci_low_display": _display(record["log_interaction_ci_low"], kind="number"),
                "ci_high_raw": _raw_number(record["log_interaction_ci_high"]),
                "ci_high_display": _display(record["log_interaction_ci_high"], kind="number"),
                "inferential_role": "condition_descriptive_no_separate_multiplicity_claim",
            }
        )
    return rows


def _reliability_rows(
    analysis: Mapping[str, object], conditions: Sequence[str]
) -> list[dict[str, object]]:
    gates = _mapping(analysis["gates"], label="analysis gates")
    rows: list[dict[str, object]] = []

    def append(name: str, scope: str, record: Mapping[str, object], status_field: str) -> None:
        status = record.get(status_field)
        if status not in {"pass", "fail"}:
            raise ValueError(f"gate {name} has no evaluable pass/fail status")
        numeric = {
            key: value
            for key, value in record.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        _assert_finite_json(numeric, location=f"gate {name}")
        rows.append(
            {
                "gate": name,
                "scope": scope,
                "status": status,
                "claim_gate": "true",
                "numeric_evidence_raw_json": json.dumps(
                    numeric, sort_keys=True, separators=(",", ":"), allow_nan=False
                ),
                "decision_rule": str(
                    record.get("decision_rule", record.get("protocol_default_rule", ""))
                ),
            }
        )

    append(
        "minimum_improvement_vs_B5",
        "primary_composite",
        _mapping(gates["minimum_improvement_vs_B5"], label="minimum gate"),
        "protocol_default_status",
    )
    append(
        "benefit_vs_B4",
        "primary_composite",
        _mapping(gates["benefit_vs_B4"], label="B4 gate"),
        "status",
    )
    append(
        "factorial_interaction",
        "primary_composite",
        _mapping(gates["factorial_interaction"], label="interaction gate"),
        "status",
    )
    append("C0_no_harm_vs_B5", "C0", _mapping(gates["C0_no_harm_vs_B5"], label="C0 gate"), "status")
    harm = _mapping(gates["degradation_fraction"], label="degradation gate")
    by_condition = _mapping(harm["by_condition"], label="degradation by_condition")
    if set(by_condition) != set(conditions):
        raise ValueError("degradation gate conditions drifted")
    for condition in conditions:
        append(
            "degradation_fraction",
            condition,
            _mapping(by_condition[condition], label=f"degradation {condition}"),
            "protocol_default_status",
        )
    append(
        "degradation_fraction",
        "primary_composite",
        _mapping(harm["primary_composite"], label="degradation composite"),
        "protocol_default_status",
    )
    append(
        "adaptation_time",
        "all_adapted_cells",
        _mapping(gates["adaptation_time"], label="time gate"),
        "status",
    )
    append(
        "peak_memory",
        "all_adapted_cells",
        _mapping(gates["peak_memory"], label="memory gate"),
        "status",
    )
    return rows


def _validate_claim_gate_coherence(analysis: Mapping[str, object]) -> None:
    """Recompute the top-level pass/fail solely from the published primary gates."""

    gates = _mapping(analysis.get("gates"), label="analysis gates")
    statuses = (
        _mapping(gates.get("seal_binding"), label="seal gate").get("status"),
        _mapping(gates.get("minimum_improvement_vs_B5"), label="minimum gate").get(
            "protocol_default_status"
        ),
        _mapping(gates.get("benefit_vs_B4"), label="B4 gate").get("status"),
        _mapping(gates.get("factorial_interaction"), label="interaction gate").get("status"),
        _mapping(gates.get("C0_no_harm_vs_B5"), label="C0 gate").get("status"),
        _mapping(gates.get("degradation_fraction"), label="degradation gate").get(
            "protocol_default_status"
        ),
        _mapping(gates.get("adaptation_time"), label="time gate").get("status"),
        _mapping(gates.get("peak_memory"), label="memory gate").get("status"),
    )
    if any(status not in {"pass", "fail"} for status in statuses):
        raise ValueError("all primary claim gates must have an evaluable pass/fail status")
    expected = "pass" if all(status == "pass" for status in statuses) else "fail"
    if analysis.get("analysis_status") != expected:
        raise ValueError("analysis_status is inconsistent with the primary claim gates")


def _distribution(values: Sequence[float]) -> dict[str, float]:
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        raise ValueError("resource distribution is empty")
    middle = n // 2
    median = ordered[middle] if n % 2 else (ordered[middle - 1] + ordered[middle]) / 2.0
    return {
        "mean": math.fsum(ordered) / n,
        "median": median,
        "maximum": ordered[-1],
    }


def _efficiency_rows(
    analysis: Mapping[str, object],
    resources: Mapping[tuple[str, str, int, int, str], Mapping[str, object]],
) -> list[dict[str, object]]:
    efficiency = _mapping(
        _mapping(analysis["results"], label="results")["efficiency"], label="efficiency"
    )
    if efficiency.get("status") not in {"pass", "fail"}:
        raise ValueError("efficiency evidence is not evaluable")
    rows = []
    for method in ("B4", "P"):
        selected = [record for key, record in resources.items() if key[4] == method]
        adaptation = [float(item["adaptation_seconds"]) for item in selected]
        inference = [float(item["frozen_inference_seconds"]) for item in selected]
        multipliers = [
            float(item["peak_memory_bytes"]) / float(item["frozen_peak_memory_bytes"])
            for item in selected
        ]
        summary = _mapping(
            _mapping(efficiency["by_method"], label="efficiency by_method")[method],
            label=f"efficiency {method}",
        )
        if summary.get("n_cells") != len(selected):
            raise ValueError(f"efficiency {method} cell count drifted from resources")
        for field, values in (
            ("adaptation_seconds", adaptation),
            ("frozen_inference_seconds", inference),
            ("peak_memory_multiplier", multipliers),
        ):
            analysis_distribution = _mapping(summary[field], label=f"efficiency {method}.{field}")
            local = _distribution(values)
            for statistic in ("mean", "median", "maximum"):
                _assert_close(
                    analysis_distribution[statistic],
                    local[statistic],
                    label=f"efficiency {method}.{field}.{statistic}",
                )
        fallback_rate = sum(bool(item["fallback_used"]) for item in selected) / len(selected)
        _assert_close(
            summary["fallback_rate"], fallback_rate, label=f"efficiency {method}.fallback_rate"
        )
        rows.append(
            {
                "method": method,
                "n_cells": str(len(selected)),
                "adaptation_seconds_mean_raw": _raw_number(_distribution(adaptation)["mean"]),
                "adaptation_seconds_mean_display": f"{_distribution(adaptation)['mean']:.3f}",
                "adaptation_seconds_max_raw": _raw_number(max(adaptation)),
                "adaptation_seconds_max_display": f"{max(adaptation):.3f}",
                "frozen_inference_seconds_mean_raw": _raw_number(_distribution(inference)["mean"]),
                "frozen_inference_seconds_mean_display": f"{_distribution(inference)['mean']:.3f}",
                "peak_memory_multiplier_max_raw": _raw_number(max(multipliers)),
                "peak_memory_multiplier_max_display": f"{max(multipliers):.3f}",
                "fallback_rate_raw": _raw_number(fallback_rate),
                "fallback_rate_display": _display(fallback_rate, kind="percent"),
            }
        )
    return rows


def _volume_token(volume_id: str) -> str:
    return hashlib.sha256(f"safetta-report-volume-token-v1|{volume_id}".encode()).hexdigest()


def _figure_and_selection(
    metrics: Mapping[tuple[str, str, int, int, str], Mapping[str, object]],
    conditions: Sequence[str],
) -> tuple[dict[str, object], dict[str, object]]:
    mask_averaged = _mask_averaged_nmse(metrics)
    figure_rows = []
    for condition in ("C0", *conditions):
        for method in ("B3", "B4", "B5", "P"):
            values = [
                value
                for (volume, row_condition, seed, row_method), value in mask_averaged.items()
                if row_condition == condition and row_method == method
            ]
            figure_rows.append(
                {
                    "condition_id": condition,
                    "method": method,
                    "n_volume_seed_cells": len(values),
                    "mean_nmse": math.fsum(values) / len(values),
                }
            )
    _, by_volume = _comparison_values(
        mask_averaged, method="P", reference="B5", conditions=conditions
    )
    volume_rows = [
        {
            "volume_token": _volume_token(volume),
            "p_vs_b5_relative_nmse_change": math.expm1(value),
        }
        for volume, value in sorted(by_volume.items())
    ]
    ordered_relative = sorted(item["p_vs_b5_relative_nmse_change"] for item in volume_rows)
    midpoint = len(ordered_relative) // 2
    median_value = (
        ordered_relative[midpoint]
        if len(ordered_relative) % 2
        else (ordered_relative[midpoint - 1] + ordered_relative[midpoint]) / 2.0
    )
    worst_value = max(item["p_vs_b5_relative_nmse_change"] for item in volume_rows)
    worst = min(
        (item for item in volume_rows if item["p_vs_b5_relative_nmse_change"] == worst_value),
        key=lambda item: item["volume_token"],
    )
    representative = min(
        volume_rows,
        key=lambda item: (
            abs(item["p_vs_b5_relative_nmse_change"] - median_value),
            item["volume_token"],
        ),
    )
    figure = {
        "schema_version": 1,
        "renderer_version": REPORT_RENDERER_VERSION,
        "artifact_role": "deterministic_machine_readable_figure_data",
        "contains_medical_images": False,
        "statistical_revalidation": False,
        "aggregation": "mask_mean_then_descriptive_volume_seed_mean",
        "method_condition_rows": figure_rows,
        "p_vs_b5_primary_by_volume": volume_rows,
    }
    selection = {
        "schema_version": 1,
        "renderer_version": REPORT_RENDERER_VERSION,
        "selection_rule": "prespecified_P_vs_B5_primary_volume_relative_nmse_v1",
        "worst_rule": "maximum_relative_nmse_change_tie_break_volume_token_ascending",
        "representative_rule": (
            "minimum_absolute_distance_to_sample_median_tie_break_volume_token_ascending"
        ),
        "metric_direction": "larger_relative_nmse_change_is_worse",
        "contains_medical_images": False,
        "medical_image_export_permitted": False,
        "separate_governance_authorization_required": True,
        "volume_identifiers": "one_way_report_tokens_no_patient_identifiers_or_paths",
        "selections": [
            {
                "role": "worst",
                "volume_token": worst["volume_token"],
                "raw_relative_nmse_change": worst["p_vs_b5_relative_nmse_change"],
            },
            {
                "role": "representative",
                "volume_token": representative["volume_token"],
                "raw_relative_nmse_change": representative["p_vs_b5_relative_nmse_change"],
            },
        ],
    }
    return figure, selection


def _latex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in value)


def _latex_fragment(
    analysis: Mapping[str, object], main_rows: Sequence[Mapping[str, object]]
) -> bytes:
    status = str(analysis["analysis_status"])
    interpretation = (
        "All prespecified computational claim gates passed in the sealed analysis."
        if status == "pass"
        else "At least one prespecified computational claim gate failed; the primary claim is not supported."
    )
    lines = [
        "% Generated from exact bound artifacts; human author verification is required.",
        "% This fragment is a renderer output, not an independent statistical reanalysis.",
        rf"\providecommand{{\SafeTTAClaimGateStatus}}{{{status.upper()}}}",
        r"\paragraph{Results.}",
        _latex_escape(interpretation)
        + " Human author verification is required before manuscript inclusion. ",
        (
            "Inference is clustered by acquisition volume because no authorized "
            "volume-to-patient grouping key was available; no patient-level claim is permitted."
        ),
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Prespecified formal result summary. Raw values remain in the bound CSV.}",
        r"\begin{tabular}{lccc}",
        r"\hline",
        r"Comparison & Estimate & 95\% CI & Gate \\",
        r"\hline",
    ]
    for row in main_rows:
        estimate = _latex_escape(str(row["estimate_display"]))
        interval = _latex_escape(f"[{row['ci_low_display']}, {row['ci_high_display']}]")
        lines.append(
            f"{_latex_escape(str(row['comparison']))} & {estimate} & {interval} & "
            f"{_latex_escape(str(row['gate_status']))} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}"])
    return ("\n".join(lines) + "\n").encode("utf-8")


def _assert_path_free_output(value: object, *, location: str = "$") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if _FORBIDDEN_OUTPUT_KEY.fullmatch(str(key)):
                raise ValueError(f"forbidden PHI/path field in report output at {location}.{key}")
            _assert_path_free_output(item, location=f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_path_free_output(item, location=f"{location}[{index}]")
    elif isinstance(value, str) and (
        re.match(r"^(?:[A-Za-z]:[\\/]|/|\\\\)", value) or "..\\" in value or "../" in value
    ):
        raise ValueError(f"filesystem path is forbidden in report output at {location}")


def validate_result_report_bundle(manifest: Mapping[str, object]) -> dict[str, object]:
    """Validate the path-free internal integrity of a report bundle manifest."""

    required = {
        "schema_version",
        "renderer_version",
        "report_kind",
        "created_at_utc",
        "analysis_status",
        "claim_gate_status",
        "human_author_verification_required",
        "patient_limitation",
        "statistical_revalidation",
        "image_policy",
        "inputs",
        "outputs",
        "bundle_manifest_sha256",
    }
    if set(manifest) != required or manifest.get("schema_version") != REPORT_SCHEMA_VERSION:
        raise ValueError("result-report bundle schema drift")
    if manifest.get("renderer_version") != REPORT_RENDERER_VERSION:
        raise ValueError("unsupported result-report renderer version")
    if manifest.get("report_kind") != "formal_analysis_manuscript_evidence_bundle":
        raise ValueError("unsupported result-report kind")
    _canonical_utc_timestamp(manifest.get("created_at_utc"), label="report created_at_utc")
    if manifest.get("analysis_status") not in {"pass", "fail"}:
        raise ValueError("report analysis_status must be pass or fail")
    if manifest.get("claim_gate_status") != manifest.get("analysis_status"):
        raise ValueError("report claim_gate_status must preserve the analysis status")
    if manifest.get("human_author_verification_required") is not True:
        raise ValueError("report must require human author verification")
    patient = _mapping(manifest.get("patient_limitation"), label="patient limitation")
    if (
        patient.get("patient_disjoint_limitation") is not True
        or patient.get("patient_level_claim_permitted") is not False
    ):
        raise ValueError("report patient limitation is invalid")
    statistical = _mapping(
        manifest.get("statistical_revalidation"), label="statistical revalidation"
    )
    if statistical.get("independent_statistical_reanalysis_performed") is not False:
        raise ValueError("renderer must not claim independent statistical reanalysis")
    image_policy = _mapping(manifest.get("image_policy"), label="image policy")
    if (
        image_policy.get("medical_images_published") is not False
        or image_policy.get("separate_governance_authorization_required") is not True
    ):
        raise ValueError("report image policy is invalid")
    expected_inputs = {"analysis", "result_bundle", "raw_outcomes", "metrics", "resources"}
    expected_outputs = set(REPORT_OUTPUT_FILENAMES)
    for label, expected in (("inputs", expected_inputs), ("outputs", expected_outputs)):
        records = _mapping(manifest.get(label), label=label)
        if set(records) != expected:
            raise ValueError(f"report {label} roles drifted")
        for role, raw_record in records.items():
            record = _mapping(raw_record, label=f"{label}.{role}")
            if set(record) != {"filename", "sha256", "size_bytes"}:
                raise ValueError(f"report {label}.{role} artifact schema drift")
            filename = record.get("filename")
            if (
                not isinstance(filename, str)
                or Path(filename).name != filename
                or filename in {"", ".", ".."}
            ):
                raise ValueError(f"report {label}.{role} filename is not path-free")
            if (
                not isinstance(record.get("sha256"), str)
                or _SHA256.fullmatch(str(record["sha256"])) is None
            ):
                raise ValueError(f"report {label}.{role} SHA-256 is invalid")
            _integer(record.get("size_bytes"), label=f"report {label}.{role} size", minimum=1)
    claimed = manifest.get("bundle_manifest_sha256")
    if not isinstance(claimed, str) or _SHA256.fullmatch(claimed) is None:
        raise ValueError("report bundle canonical digest is invalid")
    digest_payload = dict(manifest)
    digest_payload.pop("bundle_manifest_sha256")
    if canonical_config_hash(digest_payload) != claimed:
        raise ValueError("report bundle internal canonical digest is invalid")
    _assert_path_free_output(manifest)
    return dict(manifest)


def build_result_report(
    *,
    analysis_payload: bytes,
    result_bundle_payload: bytes,
    raw_outcomes_payload: bytes,
    metrics_payload: bytes,
    resources_payload: bytes,
    input_filenames: Mapping[str, str],
    created_at: datetime | None = None,
) -> ResultReportArtifacts:
    """Build a report bundle entirely in memory after fail-closed cross-validation."""

    expected_names = {"analysis", "result_bundle", "raw_outcomes", "metrics", "resources"}
    if set(input_filenames) != expected_names:
        raise ValueError("input_filenames must exactly cover the five reporting inputs")
    for role, filename in input_filenames.items():
        if Path(filename).name != filename or filename in {"", ".", ".."}:
            raise ValueError(f"{role} filename must be path-free")

    analysis = _strict_json(analysis_payload, label="formal analysis")
    result_bundle = _strict_json(result_bundle_payload, label="result bundle")
    artifacts = _validate_result_bundle(result_bundle)
    _verify_bound_artifact(raw_outcomes_payload, artifacts, role="raw_outcomes")
    _verify_bound_artifact(metrics_payload, artifacts, role="metrics")
    _verify_bound_artifact(resources_payload, artifacts, role="resources")
    input_payloads = {
        "result_bundle": result_bundle_payload,
        "raw_outcomes": raw_outcomes_payload,
        "metrics": metrics_payload,
        "resources": resources_payload,
    }
    _verify_analysis_binding(
        analysis,
        analysis_paths=input_filenames,
        input_payloads=input_payloads,
    )
    _verify_analysis_context(analysis, result_bundle)
    if _mapping(analysis["expected_design"], label="expected design").get(
        "design_id"
    ) != result_bundle.get("design_id"):
        raise ValueError("analysis design_id does not match the result bundle")
    if _mapping(analysis["terminal_manifest"], label="terminal manifest summary").get(
        "planned_design_sha256"
    ) != result_bundle.get("planned_design_sha256"):
        raise ValueError("analysis planned design hash does not match the result bundle")

    raw_records = _load_raw_records(raw_outcomes_payload)
    metrics = _normalized_metric_rows(metrics_payload)
    resources = _normalized_resource_rows(resources_payload)
    _verify_rows_against_raw(raw_records, metrics, resources)
    conditions, _ = _validate_analysis_and_points(analysis, metrics)
    _validate_claim_gate_coherence(analysis)

    main_columns = (
        "comparison",
        "scope",
        "estimate_field",
        "estimate_raw",
        "estimate_display",
        "ci_low_raw",
        "ci_low_display",
        "ci_high_raw",
        "ci_high_display",
        "holm_adjusted_p_raw",
        "holm_adjusted_p_display",
        "gate_status",
        "claim_gate",
    )
    condition_columns = (
        "comparison",
        "condition_id",
        "estimate_field",
        "estimate_raw",
        "estimate_display",
        "ci_low_raw",
        "ci_low_display",
        "ci_high_raw",
        "ci_high_display",
        "inferential_role",
    )
    reliability_columns = (
        "gate",
        "scope",
        "status",
        "claim_gate",
        "numeric_evidence_raw_json",
        "decision_rule",
    )
    efficiency_columns = (
        "method",
        "n_cells",
        "adaptation_seconds_mean_raw",
        "adaptation_seconds_mean_display",
        "adaptation_seconds_max_raw",
        "adaptation_seconds_max_display",
        "frozen_inference_seconds_mean_raw",
        "frozen_inference_seconds_mean_display",
        "peak_memory_multiplier_max_raw",
        "peak_memory_multiplier_max_display",
        "fallback_rate_raw",
        "fallback_rate_display",
    )
    main_rows = _main_rows(analysis)
    condition_rows = _condition_rows(analysis, conditions)
    reliability_rows = _reliability_rows(analysis, conditions)
    efficiency_rows = _efficiency_rows(analysis, resources)
    figure, selection = _figure_and_selection(metrics, conditions)
    output_payloads = {
        "main_results_csv": _csv_payload(main_rows, main_columns),
        "condition_results_csv": _csv_payload(condition_rows, condition_columns),
        "reliability_csv": _csv_payload(reliability_rows, reliability_columns),
        "efficiency_csv": _csv_payload(efficiency_rows, efficiency_columns),
        "figure_data_json": _canonical_json_bytes(figure),
        "image_selection_manifest_json": _canonical_json_bytes(selection),
        "latex_results_fragment": _latex_fragment(analysis, main_rows),
    }
    if set(output_payloads) != set(REPORT_OUTPUT_FILENAMES):
        raise RuntimeError("internal report output roles drifted")

    timestamp = datetime.now(UTC) if created_at is None else created_at
    if timestamp.tzinfo is None or timestamp.utcoffset() != UTC.utcoffset(timestamp):
        raise ValueError("created_at must be timezone-aware UTC")
    timestamp_text = timestamp.astimezone(UTC).isoformat(timespec="microseconds")
    bundle: dict[str, object] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "renderer_version": REPORT_RENDERER_VERSION,
        "report_kind": "formal_analysis_manuscript_evidence_bundle",
        "created_at_utc": timestamp_text,
        "analysis_status": analysis["analysis_status"],
        "claim_gate_status": analysis["analysis_status"],
        "human_author_verification_required": True,
        "patient_limitation": {
            "analysis_unit": "acquisition_volume",
            "patient_disjoint_limitation": True,
            "patient_level_claim_permitted": False,
            "statement": (
                "No authorized volume-to-patient grouping key was available; inference is "
                "clustered by acquisition volume and cannot support a patient-level claim."
            ),
        },
        "statistical_revalidation": {
            "independent_statistical_reanalysis_performed": False,
            "status": "descriptive_point_and_resource_cross_checks_only",
            "limitation": (
                "The renderer verifies exact bytes and independently recomputes displayed "
                "point/resource summaries, but does not rerun bootstrap or p-value procedures."
            ),
        },
        "image_policy": {
            "medical_images_published": False,
            "selection_manifest_only": True,
            "separate_governance_authorization_required": True,
        },
        "inputs": {
            "analysis": _artifact(analysis_payload, filename=input_filenames["analysis"]),
            "result_bundle": _artifact(
                result_bundle_payload, filename=input_filenames["result_bundle"]
            ),
            "raw_outcomes": _artifact(
                raw_outcomes_payload, filename=input_filenames["raw_outcomes"]
            ),
            "metrics": _artifact(metrics_payload, filename=input_filenames["metrics"]),
            "resources": _artifact(resources_payload, filename=input_filenames["resources"]),
        },
        "outputs": {
            role: _artifact(payload, filename=REPORT_OUTPUT_FILENAMES[role])
            for role, payload in output_payloads.items()
        },
    }
    bundle["bundle_manifest_sha256"] = canonical_config_hash(bundle)
    validate_result_report_bundle(bundle)
    bundle_payload = _canonical_json_bytes(bundle)
    return ResultReportArtifacts(
        output_payloads=output_payloads,
        bundle_payload=bundle_payload,
        bundle=bundle,
    )


def _lexists(path: Path) -> bool:
    return os.path.lexists(os.fspath(path))


def _write_temp(parent: Path, payload: bytes) -> Path:
    temporary = parent / f".result-report.{uuid.uuid4().hex}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    descriptor = os.open(temporary, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            if handle.write(payload) != len(payload):
                raise OSError("short write while staging result report")
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        if _lexists(temporary):
            temporary.unlink()
        raise
    return temporary


def publish_result_report(
    artifacts: ResultReportArtifacts,
    *,
    project_root: Path | str,
    output_dir: Path | str,
) -> Mapping[str, object]:
    """Transactionally publish all report outputs and the bundle last, without overwrite."""

    if not isinstance(artifacts, ResultReportArtifacts):
        raise TypeError("artifacts must be ResultReportArtifacts")
    root = Path(project_root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    raw_output = Path(output_dir)
    if raw_output.is_symlink():
        raise ValueError("output_dir must not be a symlink")
    resolved_output = raw_output.resolve(strict=False)
    try:
        relative = resolved_output.relative_to(root)
    except ValueError as exc:
        raise ValueError("output_dir must be below project_root") from exc
    if not relative.parts:
        raise ValueError("output_dir must be below project_root, not the project root")
    resolved_output.mkdir(parents=True, exist_ok=True)
    if resolved_output.is_symlink() or not resolved_output.is_dir():
        raise ValueError("output_dir must be a non-symlink directory")

    targets = {
        role: resolved_output / REPORT_OUTPUT_FILENAMES[role] for role in REPORT_OUTPUT_FILENAMES
    }
    targets["bundle"] = resolved_output / REPORT_BUNDLE_FILENAME
    for target in targets.values():
        if _lexists(target):
            raise FileExistsError(f"refusing to overwrite result-report artifact: {target.name}")

    payloads = {**artifacts.output_payloads, "bundle": artifacts.bundle_payload}
    temporary: dict[str, Path] = {}
    published: list[Path] = []
    try:
        for role, payload in payloads.items():
            temporary[role] = _write_temp(resolved_output, payload)
        for role in (*REPORT_OUTPUT_FILENAMES, "bundle"):
            os.link(temporary[role], targets[role])
            published.append(targets[role])
        for role, target in targets.items():
            expected = payloads[role]
            observed = target.read_bytes()
            if observed != expected:
                raise OSError(
                    f"published result-report artifact verification failed: {target.name}"
                )
    except BaseException:
        for target in reversed(published):
            if _lexists(target):
                target.unlink()
        raise
    finally:
        for path in temporary.values():
            if _lexists(path):
                path.unlink()
    return artifacts.bundle


def render_result_report(
    *,
    project_root: Path | str,
    analysis_path: Path | str,
    result_bundle_path: Path | str,
    raw_outcomes_path: Path | str,
    metrics_path: Path | str,
    resources_path: Path | str,
    output_dir: Path | str,
) -> Mapping[str, object]:
    """Read exact regular files, build a report, and publish it transactionally."""

    root = Path(project_root).resolve(strict=True)
    paths = {
        "analysis": Path(analysis_path),
        "result_bundle": Path(result_bundle_path),
        "raw_outcomes": Path(raw_outcomes_path),
        "metrics": Path(metrics_path),
        "resources": Path(resources_path),
    }
    resolved: dict[str, Path] = {}
    for role, path in paths.items():
        if path.is_symlink():
            raise ValueError(f"{role} must be a non-symlink regular file")
        candidate = path.resolve(strict=True)
        if not candidate.is_file():
            raise ValueError(f"{role} must be a regular file")
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"{role} must be below project_root") from exc
        resolved[role] = candidate
    if len(set(resolved.values())) != len(resolved):
        raise ValueError("reporting inputs must be distinct files")
    artifacts = build_result_report(
        analysis_payload=resolved["analysis"].read_bytes(),
        result_bundle_payload=resolved["result_bundle"].read_bytes(),
        raw_outcomes_payload=resolved["raw_outcomes"].read_bytes(),
        metrics_payload=resolved["metrics"].read_bytes(),
        resources_payload=resolved["resources"].read_bytes(),
        input_filenames={role: path.name for role, path in resolved.items()},
    )
    return publish_result_report(artifacts, project_root=root, output_dir=output_dir)
