"""Local builders for governance and sensitivity-validation evidence artifacts.

These builders hash private evidence in place and emit path-free public attestations. They do
not inspect the legal meaning of governance documents or establish that scientific observations
are authentic; the emitted manifests state those software limits explicitly.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path

from safetta_mri.provenance import (
    canonical_config_hash,
    hash_artifact,
    validate_data_governance_attestation,
    validate_data_split_manifest,
    validate_sensitivity_development_ledger,
    validate_sensitivity_validation_manifest,
)

__all__ = [
    "build_data_governance_attestation",
    "build_sensitivity_development_ledger",
    "build_sensitivity_validation_manifest",
    "publish_json_bundle_exclusive",
    "render_json_artifact",
]

_GOVERNANCE_EVIDENCE_ROLES = {
    "dataset_release",
    "terms_or_dua",
    "institutional_determination",
    "access_authorization",
    "retention_and_disclosure",
}


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _safe_json_copy(value: object) -> object:
    """Round-trip through strict JSON-compatible values without retaining caller aliases."""

    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True))


def render_json_artifact(value: object) -> bytes:
    """Render the exact deterministic bytes used by the exclusive evidence publisher."""

    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")


def build_data_governance_attestation(
    metadata: Mapping[str, object],
    *,
    evidence_paths: Mapping[str, Path | str],
) -> dict[str, object]:
    """Hash five private governance records and build a path-free v2 attestation.

    ``metadata`` is the final public schema without ``manifest_sha256`` and without the five
    nested ``evidence_sha256`` fields.  The accountable human review outcome remains metadata;
    software only supplies byte-integrity bindings and consistency checks.
    """

    if set(evidence_paths) != _GOVERNANCE_EVIDENCE_ROLES:
        raise ValueError(
            "governance evidence_paths must contain exactly dataset release, terms/DUA, "
            "institutional determination, access authorization, and retention/disclosure roles"
        )
    manifest = _safe_json_copy(dict(metadata))
    if not isinstance(manifest, dict):  # pragma: no cover - mapping copy is always a dict
        raise AssertionError("governance metadata normalization failed")
    if "manifest_sha256" in manifest:
        raise ValueError("governance metadata must not supply manifest_sha256")
    for role in sorted(_GOVERNANCE_EVIDENCE_ROLES):
        record = _mapping(manifest.get(role), f"governance metadata {role}")
        if "evidence_sha256" in record:
            raise ValueError(f"governance metadata {role} must not supply evidence_sha256")
        enriched = dict(record)
        enriched["evidence_sha256"] = hash_artifact(evidence_paths[role])
        manifest[role] = enriched
    manifest["manifest_sha256"] = canonical_config_hash(manifest)
    validate_data_governance_attestation(manifest, require_authorized=False)
    return manifest


def build_sensitivity_development_ledger(
    raw_ledger: Mapping[str, object],
    *,
    protocol_config_sha256: str,
    implementation_manifest_sha256: str,
    data_split_manifest_sha256: str,
    data_split_manifest: Mapping[str, object],
) -> dict[str, object]:
    """Bind raw development observations and generate deterministic record IDs."""

    allowed = {
        "schema_version",
        "purpose",
        "run_id",
        "instrumentation_id",
        "evaluator_id",
        "recorded_at_utc",
        "estimator_id",
        "access_audit_scope",
        "access_log_complete",
        "accessed_volume_ids",
        "observations",
    }
    missing = sorted(allowed - set(raw_ledger))
    extra = sorted(set(raw_ledger) - allowed)
    if missing or extra:
        raise ValueError(
            "raw sensitivity ledger fields do not match builder schema; "
            f"missing={missing}, unsupported={extra}"
        )
    observations = raw_ledger.get("observations")
    if not isinstance(observations, list) or not observations:
        raise ValueError("raw sensitivity observations must be a non-empty list")
    estimator_id = raw_ledger.get("estimator_id")
    run_id = raw_ledger.get("run_id")
    normalized_observations: list[dict[str, object]] = []
    for index, raw in enumerate(observations):
        record = _mapping(raw, f"raw sensitivity observation {index}")
        if set(record) != {"volume_id", "endpoint_id", "observed_value"}:
            raise ValueError(
                "raw sensitivity observations must contain exactly volume_id, endpoint_id, and "
                "observed_value"
            )
        identity = {
            "schema": "sensitivity-development-observation-v1",
            "run_id": run_id,
            "volume_id": record.get("volume_id"),
            "estimator_id": estimator_id,
            "endpoint_id": record.get("endpoint_id"),
        }
        normalized_observations.append(
            {
                "record_id": f"sensobs-{canonical_config_hash(identity)}",
                "volume_id": record.get("volume_id"),
                "data_role": "tta_development",
                "estimator_id": estimator_id,
                "endpoint_id": record.get("endpoint_id"),
                "observed_value": record.get("observed_value"),
            }
        )
    normalized_observations.sort(
        key=lambda item: (str(item["endpoint_id"]), str(item["volume_id"]))
    )
    ledger = {
        **{key: _safe_json_copy(raw_ledger[key]) for key in allowed - {"observations"}},
        "protocol_config_sha256": protocol_config_sha256,
        "implementation_manifest_sha256": implementation_manifest_sha256,
        "data_split_manifest_sha256": data_split_manifest_sha256,
        "observations": normalized_observations,
    }
    split = validate_data_split_manifest(data_split_manifest)
    validate_sensitivity_development_ledger(
        ledger,
        protocol_config_sha256=protocol_config_sha256,
        implementation_manifest_sha256=implementation_manifest_sha256,
        data_split_manifest_sha256=data_split_manifest_sha256,
        estimator_id=str(estimator_id),
        tta_development_volume_ids=split["tta_development_volume_ids"],
        sealed_test_volume_ids=split["sealed_test_volume_ids"],
    )
    return ledger


def build_sensitivity_validation_manifest(
    *,
    protocol_config_sha256: str,
    implementation_manifest_sha256: str,
    data_split_manifest_sha256: str,
    data_split_manifest: Mapping[str, object],
    development_ledger_sha256: str,
    development_ledger: Mapping[str, object],
    acceptance_plan: Mapping[str, object],
    expected_estimator_id: str,
) -> dict[str, object]:
    """Compute endpoint summaries and the accept/reject decision from a sealed-input ledger."""

    split = validate_data_split_manifest(data_split_manifest)
    ledger = validate_sensitivity_development_ledger(
        development_ledger,
        protocol_config_sha256=protocol_config_sha256,
        implementation_manifest_sha256=implementation_manifest_sha256,
        data_split_manifest_sha256=data_split_manifest_sha256,
        estimator_id=expected_estimator_id,
        tta_development_volume_ids=split["tta_development_volume_ids"],
        sealed_test_volume_ids=split["sealed_test_volume_ids"],
    )
    if set(acceptance_plan) != {"plan_id", "declared_at_utc", "criteria"}:
        raise ValueError(
            "sensitivity acceptance plan must contain exactly plan_id, declared_at_utc, criteria"
        )
    criteria = acceptance_plan.get("criteria")
    if not isinstance(criteria, list) or not criteria:
        raise ValueError("sensitivity acceptance criteria must be a non-empty list")
    criteria_copy = _safe_json_copy(criteria)
    if not isinstance(criteria_copy, list):  # pragma: no cover - established above
        raise AssertionError("sensitivity criteria normalization failed")
    criteria_copy.sort(key=lambda item: str(_mapping(item, "criterion").get("endpoint_id")))

    by_endpoint: dict[str, dict[str, float]] = {}
    for raw in ledger["observations"]:
        observation = _mapping(raw, "validated sensitivity observation")
        endpoint = str(observation["endpoint_id"])
        by_endpoint.setdefault(endpoint, {})[str(observation["volume_id"])] = float(
            observation["observed_value"]
        )
    tta_ids = list(split["tta_development_volume_ids"])
    observed_results: list[dict[str, object]] = []
    for raw in criteria_copy:
        criterion = _mapping(raw, "sensitivity acceptance criterion")
        endpoint = str(criterion.get("endpoint_id"))
        values_by_volume = by_endpoint.get(endpoint, {})
        if set(values_by_volume) != set(tta_ids):
            raise ValueError(
                "each sensitivity criterion must have one observation for every TTA-dev volume"
            )
        values = [values_by_volume[volume] for volume in tta_ids]
        aggregate = math.fsum(values) / len(values)
        direction = criterion.get("direction")
        threshold = criterion.get("threshold")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("sensitivity threshold must be numeric")
        met = (
            aggregate <= float(threshold)
            if direction == "at_most"
            else aggregate >= float(threshold)
        )
        observed_results.append(
            {
                "endpoint_id": endpoint,
                "n_volumes": len(values),
                "aggregated_value": aggregate,
                "criterion_met": met,
            }
        )
    decision = (
        "accepted"
        if all(bool(result["criterion_met"]) for result in observed_results)
        else "rejected"
    )
    manifest: dict[str, object] = {
        "schema_version": 2,
        "purpose": "sensitivity_estimator_development_validation_v2",
        "software_validation_scope": (
            "integrity_access_scope_and_decision_recomputation_not_observation_authenticity"
        ),
        "estimator_id": expected_estimator_id,
        "decision": decision,
        "engineering_default_only": decision != "accepted",
        "protocol_config_sha256": protocol_config_sha256,
        "implementation_manifest_sha256": implementation_manifest_sha256,
        "data_split_manifest_sha256": data_split_manifest_sha256,
        "development_ledger_sha256": development_ledger_sha256,
        "tta_development_volume_ids": tta_ids,
        "acceptance_plan": {
            "plan_id": acceptance_plan.get("plan_id"),
            "declared_at_utc": acceptance_plan.get("declared_at_utc"),
            "criteria": criteria_copy,
        },
        "observed_results": observed_results,
        "development_data_only": True,
        "sealed_test_data_accessed": False,
    }
    manifest["manifest_sha256"] = canonical_config_hash(manifest)
    return validate_sensitivity_validation_manifest(
        manifest,
        protocol_config_sha256=protocol_config_sha256,
        implementation_manifest_sha256=implementation_manifest_sha256,
        data_split_manifest_sha256=data_split_manifest_sha256,
        data_split_manifest=data_split_manifest,
        development_ledger_sha256=development_ledger_sha256,
        development_ledger=development_ledger,
        expected_estimator_id=expected_estimator_id,
    )


def publish_json_bundle_exclusive(artifacts: Mapping[Path | str, object]) -> None:
    """Publish one or more JSON artifacts with exclusive creation and rollback on failure."""

    if not artifacts:
        raise ValueError("at least one artifact is required")
    normalized: list[tuple[Path, bytes]] = []
    paths: set[Path] = set()
    for raw_path, value in artifacts.items():
        path = Path(raw_path).resolve(strict=False)
        if path in paths:
            raise ValueError("artifact output paths must be distinct")
        paths.add(path)
        payload = render_json_artifact(value)
        normalized.append((path, payload))
    created: list[Path] = []
    try:
        for path, payload in normalized:
            path.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_BINARY"):
                flags |= os.O_BINARY
            descriptor = os.open(path, flags, 0o600)
            created.append(path)
            try:
                written = os.write(descriptor, payload)
                if written != len(payload):
                    raise OSError(f"short evidence write: wrote {written} of {len(payload)} bytes")
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    except BaseException:
        for path in reversed(created):
            with suppress(FileNotFoundError):
                path.unlink()
        raise
