"""Auditable protocol sealing, hashing, and append-only experiment ledgers.

The functions in this module intentionally keep three hashes distinct:

* configuration hashes cover a canonical, parsed JSON/YAML value;
* artifact hashes cover the exact bytes of a regular file; and
* seal hashes are artifact hashes of an immutable seal manifest.

This distinction lets formatting-only configuration changes retain the same semantic
configuration hash while still recording the exact source-file bytes in a seal manifest.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import BinaryIO

import yaml

__all__ = [
    "append_run_record",
    "canonical_config_bytes",
    "canonical_config_hash",
    "hash_artifact",
    "hash_config_file",
    "load_config_file",
    "seal_protocol",
    "validate_data_governance_attestation",
    "validate_data_split_manifest",
    "validate_run_record",
    "validate_sensitivity_development_ledger",
    "validate_sensitivity_validation_manifest",
    "validate_source_checkpoint_manifest",
]

SCHEMA_VERSION = 1
RUN_RECORD_SCHEMA_VERSION = 2
CANONICAL_FORMAT = "safetta-canonical-json-v1"
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_SAFE_IDENTIFIER_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_WINDOWS_ABSOLUTE_PATTERN = re.compile(r"(?i)(?:^|\s)[a-z]:[\\/]")
_UNC_PATTERN = re.compile(r"(?:^|\s)\\\\[^\\\s]+\\")
_REQUIRED_SEAL_ARTIFACT_ROLES = frozenset(
    {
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
    }
)
_UNRESOLVED_SEAL_TOKENS = frozenset({"missing", "pending", "required", "todo", "unresolved"})
_FORBIDDEN_FIELD_COMPONENTS = frozenset(
    {
        "path",
        "filepath",
        "filename",
        "file",
        "directory",
        "dirname",
        "folder",
        "root",
        "uri",
        "url",
        "patient",
        "patientid",
        "patientidentifier",
        "subject",
        "subjectid",
        "participant",
        "participantid",
        "personid",
        "mrn",
        "medicalrecordnumber",
    }
)
_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()
_RELATIVE_FILE_PATTERN = re.compile(
    r"(?:^|\s)(?:\.{1,2}[\\/])?(?:[^\\/\s]+[\\/])+[^\\/\s]+\.[A-Za-z0-9]{1,10}(?:$|\s|[,:;])"
)


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """PyYAML safe loader that rejects ambiguous duplicate mapping keys."""


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[object, object]:
    loader.flatten_mapping(node)
    result: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in result
        except TypeError as exc:
            raise ValueError("configuration mapping keys must be scalar and hashable") from exc
        if duplicate:
            raise ValueError(f"duplicate configuration key: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number is forbidden: {value}")


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate configuration key: {key!r}")
        result[key] = value
    return result


def _normalize_config_value(value: object, *, location: str = "$") -> object:
    """Return a canonical-JSON-compatible value or reject ambiguous input."""

    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"configuration contains NaN or Infinity at {location}")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"configuration mapping key at {location} must be a string")
            normalized[key] = _normalize_config_value(item, location=f"{location}.{key}")
        return normalized
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [
            _normalize_config_value(item, location=f"{location}[{index}]")
            for index, item in enumerate(value)
        ]
    raise TypeError(
        f"unsupported configuration value at {location}: {type(value).__name__}; "
        "quote YAML dates and use only JSON-compatible values"
    )


def canonical_config_bytes(config: object) -> bytes:
    """Serialize a JSON-compatible configuration to deterministic UTF-8 bytes.

    Mapping keys are sorted recursively, insignificant whitespace is removed, Unicode is
    preserved as UTF-8, and non-finite floating-point values are rejected.
    """

    normalized = _normalize_config_value(config)
    return json.dumps(
        normalized,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def canonical_config_hash(config: object) -> str:
    """Return the SHA-256 digest of :func:`canonical_config_bytes`."""

    return hashlib.sha256(canonical_config_bytes(config)).hexdigest()


def load_config_file(path: Path | str) -> object:
    """Load a JSON or YAML configuration with duplicate/non-finite value checks."""

    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    suffix = config_path.suffix.lower()
    source = config_path.read_text(encoding="utf-8")
    if suffix == ".json":
        parsed = json.loads(
            source,
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
        )
    elif suffix in {".yaml", ".yml"}:
        parsed = yaml.load(source, Loader=_UniqueKeySafeLoader)
    else:
        raise ValueError("configuration file must use .json, .yaml, or .yml")
    _normalize_config_value(parsed)
    return parsed


def hash_config_file(path: Path | str) -> str:
    """Return a semantic SHA-256 hash for a JSON/YAML configuration file."""

    return canonical_config_hash(load_config_file(path))


def hash_artifact(path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
    """Return a deterministic SHA-256 digest of a regular file's exact bytes."""

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    artifact_path = Path(path)
    if artifact_path.is_symlink():
        raise ValueError(
            "artifact symlinks are forbidden; hash the resolved regular file explicitly"
        )
    if not artifact_path.is_file():
        raise FileNotFoundError(artifact_path)
    digest = hashlib.sha256()
    with artifact_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_timestamp(value: datetime | None) -> str:
    timestamp = datetime.now(UTC) if value is None else value
    if not isinstance(timestamp, datetime) or timestamp.tzinfo is None:
        raise ValueError("created_at must be a timezone-aware datetime")
    if timestamp.utcoffset() != UTC.utcoffset(timestamp):
        raise ValueError("created_at must use UTC")
    return timestamp.astimezone(UTC).isoformat(timespec="microseconds")


def _relative_project_path(path: Path, root: Path, *, label: str) -> str:
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} must be located under project_root") from exc
    if not relative.parts:
        raise ValueError(f"{label} must name a file below project_root")
    return relative.as_posix()


def _resolve_bound_seal_artifacts(
    parsed_config: Mapping[str, object],
    *,
    root: Path,
    protected_paths: set[Path],
) -> tuple[list[dict[str, str]], dict[Path, bytes]]:
    """Resolve and hash the project-specific artifacts named by ``seal_requirements``.

    The field is optional for backward-compatible generic callers.  When present, however,
    it must bind every required SafeTTA-MRI readiness role and cannot contain placeholders.
    """

    raw = parsed_config.get("seal_requirements")
    if raw is None:
        return [], {}
    if not isinstance(raw, Mapping):
        raise ValueError("seal_requirements must be a role-to-relative-path mapping")
    if any(not isinstance(role, str) or not role.strip() or role != role.strip() for role in raw):
        raise ValueError("seal_requirements roles must be trimmed non-empty strings")
    roles = set(raw)
    missing_roles = sorted(_REQUIRED_SEAL_ARTIFACT_ROLES - roles)
    if missing_roles:
        raise ValueError(f"seal_requirements is missing required roles: {missing_roles}")

    records: list[dict[str, str]] = []
    source_bytes: dict[Path, bytes] = {}
    for role in sorted(roles):
        value = raw[role]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"seal_requirements.{role} must be a non-empty relative path")
        normalized_value = value.strip()
        lowered_tokens = set(filter(None, re.split(r"[^a-z0-9]+", normalized_value.lower())))
        if lowered_tokens & _UNRESOLVED_SEAL_TOKENS:
            raise ValueError(f"seal_requirements.{role} is still unresolved")
        relative = Path(normalized_value)
        if relative.is_absolute():
            raise ValueError(f"seal_requirements.{role} must be relative to project_root")
        unresolved_path = root / relative
        if unresolved_path.is_symlink():
            raise ValueError(f"seal_requirements.{role} must not be a symlink")
        artifact = unresolved_path.resolve(strict=True)
        if not artifact.is_file():
            raise ValueError(f"seal_requirements.{role} must identify a regular file")
        relative_path = _relative_project_path(artifact, root, label=f"seal_requirements.{role}")
        if artifact in protected_paths:
            raise ValueError(f"seal_requirements.{role} duplicates a protocol seal source/target")
        if artifact in source_bytes:
            raise ValueError("seal_requirements roles must identify distinct artifact files")
        payload = artifact.read_bytes()
        source_bytes[artifact] = payload
        records.append(
            {
                "role": role,
                "relative_path": relative_path,
                "artifact_sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return records, source_bytes


def _validate_source_training_config_binding(
    parsed_config: Mapping[str, object],
    *,
    root: Path,
    bound_artifacts: Sequence[Mapping[str, str]],
) -> None:
    """Cross-check the isolated source config when the project binds one.

    Hashing the file is insufficient if the full protocol points at a different
    source configuration or silently duplicates incompatible architecture and
    source-operator settings.  This check remains optional for generic users of
    :func:`seal_protocol`, but becomes mandatory whenever the
    ``source_training_config`` seal role is present.
    """

    records = {
        record.get("role"): record
        for record in bound_artifacts
        if isinstance(record.get("role"), str)
    }
    source_record = records.get("source_training_config")
    if source_record is None:
        return

    source_training = parsed_config.get("source_training")
    if not isinstance(source_training, Mapping):
        raise ValueError("source_training_config binding requires a source_training mapping")
    declared_path = source_training.get("isolated_config")
    if declared_path != source_record.get("relative_path"):
        raise ValueError(
            "source_training.isolated_config must equal the bound source_training_config path"
        )
    declared_hash = source_training.get("isolated_config_semantic_sha256")
    if not isinstance(declared_hash, str) or _SHA256_PATTERN.fullmatch(declared_hash) is None:
        raise ValueError(
            "source_training.isolated_config_semantic_sha256 must be a lowercase SHA-256 digest"
        )
    source_config = load_config_file(root / str(source_record["relative_path"]))
    if not isinstance(source_config, Mapping):
        raise ValueError("bound source training configuration root must be a mapping")
    if canonical_config_hash(source_config) != declared_hash:
        raise ValueError("bound source training configuration semantic hash does not match")

    protocol_model = parsed_config.get("model")
    source_model = source_config.get("model")
    if not isinstance(protocol_model, Mapping) or not isinstance(source_model, Mapping):
        raise ValueError("protocol and source training configurations must define model mappings")
    model_pairs = {
        "architecture_id": "backbone",
        "cascades": "cascades",
        "latent_dim": "latent_dim",
        "hidden_channels": "hidden_channels",
        "bottleneck_channels": "bottleneck_channels",
        "operator_encoder_hidden_channels": "operator_encoder_hidden_channels",
        "operator_encoder_kernel_size": "operator_encoder_kernel_size",
        "film_strength": "film_strength",
        "base_dc_step": "base_dc_step",
        "minimum_dc_step": "minimum_dc_step",
        "maximum_dc_step": "maximum_dc_step",
        "dc_modulation_bound": "dc_modulation_bound",
    }
    for source_key, protocol_key in model_pairs.items():
        if source_model.get(source_key) != protocol_model.get(protocol_key):
            raise ValueError(
                f"source model {source_key!r} does not match protocol model {protocol_key!r}"
            )

    protocol_operators = parsed_config.get("source_operators")
    source_operators = source_config.get("source_operators")
    if not isinstance(protocol_operators, Mapping) or not isinstance(source_operators, Mapping):
        raise ValueError(
            "protocol and source training configurations must define source_operators mappings"
        )
    if protocol_operators.get("family") != source_operators.get("family"):
        raise ValueError("source operator families differ between bound configurations")

    def normalized_conditions(value: object) -> list[dict[str, object]]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
            raise ValueError("source operator conditions must be a sequence")
        normalized: list[dict[str, object]] = []
        for item in value:
            if not isinstance(item, Mapping):
                raise ValueError("every source operator condition must be a mapping")
            normalized.append(
                {
                    "effective_acceleration": item.get("effective_acceleration"),
                    "acs_fraction": item.get("acs_fraction"),
                }
            )
        return normalized

    if normalized_conditions(protocol_operators.get("conditions")) != normalized_conditions(
        source_operators.get("conditions")
    ):
        raise ValueError("source operator conditions differ between bound configurations")

    if source_training.get("objective") != "reconstruction_rss_magnitude_l1_v1":
        raise ValueError("source_training.objective does not match the implemented objective")
    source_training_choices = source_config.get("training")
    augmentation = source_training.get("split_robust_augmentation")
    if not isinstance(source_training_choices, Mapping) or not isinstance(augmentation, Mapping):
        raise ValueError("bound source training augmentation settings are missing")
    if source_training_choices.get("augmentation_probability") != augmentation.get(
        "probability"
    ) or source_training_choices.get("augmentation_removal_fraction") != augmentation.get(
        "non_acs_removal_fraction"
    ):
        raise ValueError("source training augmentation settings differ between configurations")


def _manifest_hash(value: object, *, field: str) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _manifest_identifier(value: object, *, field: str) -> str:
    if not isinstance(value, str) or _SAFE_IDENTIFIER_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field} must be a path-free identifier")
    return value


def _manifest_date(value: object, *, field: str) -> date:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"{field} must be an ISO-8601 calendar date (YYYY-MM-DD)")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be a valid ISO-8601 calendar date") from exc


def _manifest_utc_timestamp(value: object, *, field: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty ISO-8601 UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be a valid ISO-8601 UTC timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError(f"{field} must include a UTC offset")
    return parsed


def _exact_mapping(
    value: object,
    *,
    fields: set[str],
    label: str,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    missing = sorted(fields - set(value))
    extra = sorted(set(value) - fields)
    if missing or extra:
        raise ValueError(
            f"{label} fields do not match schema v2; missing={missing}, unsupported={extra}"
        )
    return value


def validate_data_governance_attestation(
    manifest: Mapping[str, object],
    *,
    expected_dataset_id: str | None = None,
    require_authorized: bool = True,
) -> dict[str, object]:
    """Validate a v2, human-accountable governance evidence attestation.

    The validator checks schema, exact-byte SHA-256 bindings, internal consistency, and temporal
    ordering.  It deliberately does *not* decide whether a DUA, institutional determination, or
    other private record is legally or ethically sufficient.  That decision remains attributable
    to the named human reviewer and is made explicit in the manifest.

    Schema v2 still has no authorized volume-to-patient-cluster mapping. It therefore cannot
    substantiate a patient-disjoint claim or patient-cluster bootstrap.
    """

    if not isinstance(manifest, Mapping):
        raise TypeError("data governance attestation must be a mapping")
    fields = {
        "schema_version",
        "purpose",
        "attestation_id",
        "dataset_id",
        "decision",
        "software_validation_scope",
        "accountable_reviewer",
        "dataset_release",
        "terms_or_dua",
        "institutional_determination",
        "access_authorization",
        "retention_and_disclosure",
        "access_authorized",
        "terms_accepted",
        "institutional_use_authorized",
        "sealed_test_use_authorized",
        "grouping_key_verified",
        "manifest_sha256",
    }
    missing = sorted(fields - set(manifest))
    extra = sorted(set(manifest) - fields)
    if missing or extra:
        raise ValueError(
            "data governance attestation fields do not match schema v2; "
            f"missing={missing}, unsupported={extra}"
        )
    if (
        manifest.get("schema_version") != 2
        or manifest.get("purpose") != "data_governance_integrity_attestation_v2"
    ):
        raise ValueError(
            "data governance attestation must use data_governance_integrity_attestation_v2 "
            "schema v2"
        )
    _manifest_identifier(manifest.get("attestation_id"), field="data governance attestation_id")
    dataset_id = _manifest_identifier(
        manifest.get("dataset_id"), field="data governance dataset_id"
    )
    decision = manifest.get("decision")
    if decision not in {"authorized", "rejected", "pending"}:
        raise ValueError("data governance decision must be authorized, rejected, or pending")
    if (
        manifest.get("software_validation_scope")
        != "integrity_and_schema_only_not_legal_or_ethics_sufficiency"
    ):
        raise ValueError(
            "data governance software_validation_scope must state that software validates only "
            "integrity/schema, not legal or ethics sufficiency"
        )
    boolean_fields = (
        "access_authorized",
        "terms_accepted",
        "institutional_use_authorized",
        "sealed_test_use_authorized",
        "grouping_key_verified",
    )
    if any(not isinstance(manifest.get(field), bool) for field in boolean_fields):
        raise ValueError("data governance authorization fields must be boolean")
    if expected_dataset_id is not None and dataset_id != expected_dataset_id:
        raise ValueError("data governance dataset_id does not match the sealed protocol")
    authorization_fields = (
        "access_authorized",
        "terms_accepted",
        "institutional_use_authorized",
        "sealed_test_use_authorized",
    )
    if manifest["grouping_key_verified"] is not False:
        raise ValueError(
            "data governance schema v2 cannot claim a verified grouping key without an "
            "authorized volume-to-patient-cluster mapping"
        )

    reviewer = _exact_mapping(
        manifest.get("accountable_reviewer"),
        fields={
            "reviewer_id",
            "reviewer_role",
            "reviewed_at_utc",
            "legal_and_ethics_sufficiency_determined_by_human",
        },
        label="accountable_reviewer",
    )
    _manifest_identifier(reviewer.get("reviewer_id"), field="accountable_reviewer.reviewer_id")
    _manifest_identifier(reviewer.get("reviewer_role"), field="accountable_reviewer.reviewer_role")
    reviewed_at = _manifest_utc_timestamp(
        reviewer.get("reviewed_at_utc"), field="accountable_reviewer.reviewed_at_utc"
    )
    human_determination = reviewer.get("legal_and_ethics_sufficiency_determined_by_human")
    if not isinstance(human_determination, bool):
        raise ValueError(
            "accountable_reviewer.legal_and_ethics_sufficiency_determined_by_human must be boolean"
        )

    release = _exact_mapping(
        manifest.get("dataset_release"),
        fields={"release_id", "release_date", "evidence_sha256"},
        label="dataset_release",
    )
    _manifest_identifier(release.get("release_id"), field="dataset_release.release_id")
    release_date = _manifest_date(release.get("release_date"), field="dataset_release.release_date")
    _manifest_hash(release.get("evidence_sha256"), field="dataset_release.evidence_sha256")

    terms = _exact_mapping(
        manifest.get("terms_or_dua"),
        fields={
            "document_id",
            "document_version",
            "effective_date",
            "accepted_at_utc",
            "evidence_sha256",
        },
        label="terms_or_dua",
    )
    for field in ("document_id", "document_version"):
        _manifest_identifier(terms.get(field), field=f"terms_or_dua.{field}")
    terms_effective = _manifest_date(
        terms.get("effective_date"), field="terms_or_dua.effective_date"
    )
    terms_accepted_at = _manifest_utc_timestamp(
        terms.get("accepted_at_utc"), field="terms_or_dua.accepted_at_utc"
    )
    _manifest_hash(terms.get("evidence_sha256"), field="terms_or_dua.evidence_sha256")

    determination = _exact_mapping(
        manifest.get("institutional_determination"),
        fields={
            "determination_id",
            "document_version",
            "determination_type",
            "decision_date",
            "expires_at_utc",
            "evidence_sha256",
        },
        label="institutional_determination",
    )
    for field in ("determination_id", "document_version"):
        _manifest_identifier(determination.get(field), field=f"institutional_determination.{field}")
    if determination.get("determination_type") not in {
        "institutional_irb_approved",
        "institutional_irb_exempt",
        "institutional_not_human_subjects_research",
        "institutional_governance_approved",
    }:
        raise ValueError("institutional_determination.determination_type is unsupported")
    determination_date = _manifest_date(
        determination.get("decision_date"), field="institutional_determination.decision_date"
    )
    determination_expiry_raw = determination.get("expires_at_utc")
    determination_expiry = (
        None
        if determination_expiry_raw is None
        else _manifest_utc_timestamp(
            determination_expiry_raw,
            field="institutional_determination.expires_at_utc",
        )
    )
    _manifest_hash(
        determination.get("evidence_sha256"),
        field="institutional_determination.evidence_sha256",
    )

    access = _exact_mapping(
        manifest.get("access_authorization"),
        fields={
            "authorization_id",
            "document_version",
            "granted_at_utc",
            "expires_at_utc",
            "evidence_sha256",
        },
        label="access_authorization",
    )
    for field in ("authorization_id", "document_version"):
        _manifest_identifier(access.get(field), field=f"access_authorization.{field}")
    access_granted = _manifest_utc_timestamp(
        access.get("granted_at_utc"), field="access_authorization.granted_at_utc"
    )
    access_expiry_raw = access.get("expires_at_utc")
    access_expiry = (
        None
        if access_expiry_raw is None
        else _manifest_utc_timestamp(access_expiry_raw, field="access_authorization.expires_at_utc")
    )
    _manifest_hash(access.get("evidence_sha256"), field="access_authorization.evidence_sha256")

    retention = _exact_mapping(
        manifest.get("retention_and_disclosure"),
        fields={
            "policy_id",
            "document_version",
            "effective_date",
            "retention_condition_code",
            "redistribution_permitted",
            "aggregate_results_publication_permitted",
            "evidence_sha256",
        },
        label="retention_and_disclosure",
    )
    for field in ("policy_id", "document_version", "retention_condition_code"):
        _manifest_identifier(retention.get(field), field=f"retention_and_disclosure.{field}")
    retention_effective = _manifest_date(
        retention.get("effective_date"), field="retention_and_disclosure.effective_date"
    )
    for field in ("redistribution_permitted", "aggregate_results_publication_permitted"):
        if not isinstance(retention.get(field), bool):
            raise ValueError(f"retention_and_disclosure.{field} must be boolean")
    _manifest_hash(
        retention.get("evidence_sha256"),
        field="retention_and_disclosure.evidence_sha256",
    )

    reviewed_date = reviewed_at.date()
    if any(
        value > reviewed_date
        for value in (release_date, terms_effective, determination_date, retention_effective)
    ):
        raise ValueError("governance evidence dates must not postdate accountable review")
    if terms_accepted_at > reviewed_at or access_granted > reviewed_at:
        raise ValueError("terms acceptance/access grant must not postdate accountable review")
    if terms_effective > terms_accepted_at.date():
        raise ValueError("terms cannot be accepted before their effective date")
    if determination_expiry is not None and determination_expiry < reviewed_at:
        raise ValueError("institutional determination was expired at accountable review")
    if access_expiry is not None and access_expiry < reviewed_at:
        raise ValueError("dataset access authorization was expired at accountable review")

    declared_digest = _manifest_hash(
        manifest.get("manifest_sha256"), field="data governance manifest_sha256"
    )
    digest_payload = dict(manifest)
    digest_payload.pop("manifest_sha256")
    if canonical_config_hash(digest_payload) != declared_digest:
        raise ValueError("data governance manifest internal canonical digest is invalid")

    authorization_ready = (
        all(manifest[field] is True for field in authorization_fields)
        and human_determination is True
        and retention["aggregate_results_publication_permitted"] is True
    )
    if decision == "authorized" and not authorization_ready:
        raise ValueError(
            "authorized data governance requires human legal/ethics determination, lawful "
            "access, accepted terms, institutional and sealed-test authorization, and aggregate "
            "results publication permission"
        )
    if require_authorized and decision != "authorized":
        raise ValueError("formal data governance requires decision=authorized")
    return {
        **dict(manifest),
        "analysis_unit": "acquisition_volume",
        "patient_disjointness": "unverified_without_authorized_grouping_key",
        "patient_disjoint_limitation": True,
    }


def validate_data_split_manifest(
    manifest: Mapping[str, object],
    *,
    expected_dataset_id: str | None = None,
    expected_volume_id_derivation: str | None = None,
) -> dict[str, object]:
    """Validate disjoint source/dev/TTA-dev/sealed-test acquisition-volume roles.

    The v1 manifest proves acquisition-volume disjointness only. It contains no authorized
    volume-to-patient-cluster mapping, so ``patient_disjoint_verified=true`` is fail-closed.
    """

    if not isinstance(manifest, Mapping):
        raise TypeError("data split manifest must be a mapping")
    fields = {
        "schema_version",
        "purpose",
        "dataset_id",
        "grouping_unit",
        "volume_id_derivation",
        "patient_disjoint_verified",
        "source_split",
        "tta_development_volume_ids",
        "sealed_test_volume_ids",
        "manifest_sha256",
    }
    missing = sorted(fields - set(manifest))
    extra = sorted(set(manifest) - fields)
    if missing or extra:
        raise ValueError(
            "data split manifest fields do not match schema v1; "
            f"missing={missing}, unsupported={extra}"
        )
    if manifest.get("schema_version") != 1 or manifest.get("purpose") != ("formal_volume_roles_v1"):
        raise ValueError("data split manifest must use formal_volume_roles_v1 schema v1")
    if manifest.get("grouping_unit") != "acquisition_volume":
        raise ValueError("data split grouping_unit must be acquisition_volume")
    if manifest.get("patient_disjoint_verified") is not False:
        raise ValueError(
            "data split schema v1 cannot claim patient_disjoint_verified=true without an "
            "authorized volume-to-patient-cluster mapping"
        )
    dataset_id = manifest.get("dataset_id")
    derivation = manifest.get("volume_id_derivation")
    for value, field in ((dataset_id, "dataset_id"), (derivation, "volume_id_derivation")):
        if not isinstance(value, str) or _SAFE_IDENTIFIER_PATTERN.fullmatch(value) is None:
            raise ValueError(f"data split {field} must be a path-free identifier")
    if expected_dataset_id is not None and dataset_id != expected_dataset_id:
        raise ValueError("data split dataset_id does not match the sealed protocol")
    if expected_volume_id_derivation is not None and derivation != expected_volume_id_derivation:
        raise ValueError("data split volume_id_derivation does not match the sealed protocol")
    source = manifest.get("source_split")
    if not isinstance(source, Mapping) or set(source) != {
        "schema_version",
        "purpose",
        "grouping_unit",
        "seed",
        "assignments",
    }:
        raise ValueError("data split source_split must embed the strict source manifest")
    if (
        source.get("schema_version") != 1
        or source.get("purpose") != "source_train_dev_only"
        or source.get("grouping_unit") != "acquisition_volume"
        or not isinstance(source.get("seed"), str)
        or _SAFE_IDENTIFIER_PATTERN.fullmatch(str(source.get("seed"))) is None
    ):
        raise ValueError("embedded source split header is invalid")
    assignments = source.get("assignments")
    if not isinstance(assignments, list) or not assignments:
        raise ValueError("embedded source split assignments must be non-empty")
    role_ids: dict[str, list[str]] = {"train": [], "dev": []}
    for index, assignment in enumerate(assignments):
        if not isinstance(assignment, Mapping) or set(assignment) != {"volume_id", "role"}:
            raise ValueError(f"source split assignment {index} has an invalid schema")
        volume = assignment.get("volume_id")
        role = assignment.get("role")
        if not isinstance(volume, str) or _SAFE_IDENTIFIER_PATTERN.fullmatch(volume) is None:
            raise ValueError("source split volume_id must be path-free")
        if role not in role_ids:
            raise ValueError("source split role must be train or dev")
        role_ids[str(role)].append(volume)
    if any(not values for values in role_ids.values()):
        raise ValueError("embedded source split must contain both train and dev volumes")

    def volume_list(field: str) -> list[str]:
        raw = manifest.get(field)
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"data split {field} must be a non-empty list")
        values = []
        for value in raw:
            if not isinstance(value, str) or _SAFE_IDENTIFIER_PATTERN.fullmatch(value) is None:
                raise ValueError(f"data split {field} must contain path-free IDs")
            values.append(value)
        if values != sorted(values) or len(values) != len(set(values)):
            raise ValueError(f"data split {field} must be sorted and unique")
        return values

    tta_dev = volume_list("tta_development_volume_ids")
    sealed_test = volume_list("sealed_test_volume_ids")
    all_roles = [*role_ids["train"], *role_ids["dev"], *tta_dev, *sealed_test]
    if len(all_roles) != len(set(all_roles)):
        raise ValueError("data split roles must be mutually volume-disjoint")
    internal = _manifest_hash(manifest.get("manifest_sha256"), field="manifest_sha256")
    payload = dict(manifest)
    payload.pop("manifest_sha256")
    if canonical_config_hash(payload) != internal:
        raise ValueError("data split manifest internal canonical digest is invalid")
    normalized_source = {
        "schema_version": 1,
        "purpose": "source_train_dev_only",
        "grouping_unit": "acquisition_volume",
        "seed": source["seed"],
        "assignments": sorted(
            (dict(assignment) for assignment in assignments),
            key=lambda assignment: str(assignment["volume_id"]),
        ),
    }
    return {
        **dict(manifest),
        "source_split_semantic_sha256": canonical_config_hash(normalized_source),
        "source_train_volume_ids": tuple(sorted(role_ids["train"])),
        "source_dev_volume_ids": tuple(sorted(role_ids["dev"])),
        "tta_development_volume_ids": tuple(tta_dev),
        "sealed_test_volume_ids": tuple(sealed_test),
        "analysis_unit": "acquisition_volume",
        "patient_disjointness": "unverified_without_authorized_grouping_key",
        "patient_disjoint_limitation": True,
    }


def _validate_formal_analysis_unit_policy(config: Mapping[str, object]) -> dict[str, object]:
    """Require config and confirmatory analysis to lock the supported v1 limitation."""

    data = config.get("data")
    analysis = config.get("confirmatory_analysis")
    if not isinstance(data, Mapping) or not isinstance(analysis, Mapping):
        raise ValueError("sealed config must define data and confirmatory_analysis mappings")
    policy = {
        "analysis_unit": analysis.get("analysis_unit"),
        "patient_disjointness": analysis.get("patient_disjointness"),
        "patient_disjoint_limitation": True,
    }
    if data.get("minimum_disjoint_unit") != "acquisition_volume":
        raise ValueError("data.minimum_disjoint_unit must equal acquisition_volume")
    if data.get("patient_disjointness") != "unverified_without_authorized_grouping_key":
        raise ValueError(
            "data.patient_disjointness must retain the unverified grouping-key limitation"
        )
    if (
        policy["analysis_unit"] != "acquisition_volume"
        or policy["patient_disjointness"] != "unverified_without_authorized_grouping_key"
    ):
        raise ValueError(
            "confirmatory analysis must use acquisition_volume and retain the unverified "
            "patient-disjointness limitation"
        )
    return policy


def _manifest_id_list(value: object, *, field: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty sorted list")
    result = [_manifest_identifier(item, field=f"{field} item") for item in value]
    if result != sorted(result) or len(result) != len(set(result)):
        raise ValueError(f"{field} must be sorted and unique")
    return result


def validate_sensitivity_development_ledger(
    ledger: Mapping[str, object],
    *,
    protocol_config_sha256: str,
    implementation_manifest_sha256: str,
    data_split_manifest_sha256: str,
    estimator_id: str,
    tta_development_volume_ids: Sequence[str],
    sealed_test_volume_ids: Sequence[str],
) -> dict[str, object]:
    """Validate the complete, instrumented development-only sensitivity ledger.

    The access conclusion is derived from the ledger's complete accessed-ID list and the exact
    split manifest.  A free-form ``sealed_test_data_accessed=false`` assertion is intentionally
    absent from this schema.
    """

    fields = {
        "schema_version",
        "purpose",
        "run_id",
        "instrumentation_id",
        "evaluator_id",
        "recorded_at_utc",
        "protocol_config_sha256",
        "implementation_manifest_sha256",
        "data_split_manifest_sha256",
        "estimator_id",
        "access_audit_scope",
        "access_log_complete",
        "accessed_volume_ids",
        "observations",
    }
    value = _exact_mapping(ledger, fields=fields, label="sensitivity development ledger")
    if (
        value.get("schema_version") != 1
        or value.get("purpose") != "sensitivity_development_observations_v1"
    ):
        raise ValueError(
            "sensitivity development ledger must use "
            "sensitivity_development_observations_v1 schema v1"
        )
    for field in ("run_id", "instrumentation_id", "evaluator_id"):
        _manifest_identifier(value.get(field), field=f"sensitivity development ledger {field}")
    _manifest_utc_timestamp(
        value.get("recorded_at_utc"), field="sensitivity development ledger recorded_at_utc"
    )
    expected_bindings = {
        "protocol_config_sha256": _manifest_hash(
            protocol_config_sha256, field="expected protocol_config_sha256"
        ),
        "implementation_manifest_sha256": _manifest_hash(
            implementation_manifest_sha256,
            field="expected implementation_manifest_sha256",
        ),
        "data_split_manifest_sha256": _manifest_hash(
            data_split_manifest_sha256,
            field="expected data_split_manifest_sha256",
        ),
    }
    for field, expected in expected_bindings.items():
        actual = _manifest_hash(value.get(field), field=f"sensitivity development ledger {field}")
        if actual != expected:
            raise ValueError(f"sensitivity development ledger binds a different {field}")
    normalized_estimator = _manifest_identifier(
        estimator_id, field="expected sensitivity estimator_id"
    )
    if value.get("estimator_id") != normalized_estimator:
        raise ValueError("sensitivity development ledger binds a different estimator_id")
    if (
        value.get("access_audit_scope") != "complete_instrumented_sensitivity_validation_run_v1"
        or value.get("access_log_complete") is not True
    ):
        raise ValueError(
            "sensitivity development ledger requires a complete instrumented access log"
        )
    accessed = _manifest_id_list(
        value.get("accessed_volume_ids"), field="sensitivity development accessed_volume_ids"
    )
    tta_ids = sorted(
        _manifest_identifier(item, field="TTA-development volume ID")
        for item in tta_development_volume_ids
    )
    sealed_ids = {
        _manifest_identifier(item, field="sealed-test volume ID") for item in sealed_test_volume_ids
    }
    if accessed != tta_ids:
        raise ValueError(
            "sensitivity development access log must exactly equal the TTA-development IDs"
        )
    accessed_sealed = sorted(set(accessed) & sealed_ids)
    if accessed_sealed:
        raise ValueError("sensitivity development ledger records sealed-test data access")

    observations = value.get("observations")
    if not isinstance(observations, list) or not observations:
        raise ValueError("sensitivity development observations must be a non-empty list")
    normalized_observations: list[dict[str, object]] = []
    observed_keys: set[tuple[str, str]] = set()
    for index, raw in enumerate(observations):
        record = _exact_mapping(
            raw,
            fields={
                "record_id",
                "volume_id",
                "data_role",
                "estimator_id",
                "endpoint_id",
                "observed_value",
            },
            label=f"sensitivity development observation {index}",
        )
        volume_id = _manifest_identifier(
            record.get("volume_id"), field=f"sensitivity observation {index} volume_id"
        )
        endpoint_id = _manifest_identifier(
            record.get("endpoint_id"), field=f"sensitivity observation {index} endpoint_id"
        )
        record_estimator = _manifest_identifier(
            record.get("estimator_id"), field=f"sensitivity observation {index} estimator_id"
        )
        if volume_id not in set(tta_ids) or record.get("data_role") != "tta_development":
            raise ValueError("sensitivity observations must use only exact TTA-development IDs")
        if record_estimator != normalized_estimator:
            raise ValueError("sensitivity observation estimator_id differs from the candidate")
        observed = record.get("observed_value")
        if isinstance(observed, bool) or not isinstance(observed, (int, float)):
            raise ValueError("sensitivity observed_value must be numeric")
        observed_float = float(observed)
        if not math.isfinite(observed_float):
            raise ValueError("sensitivity observed_value must be finite")
        key = (endpoint_id, volume_id)
        if key in observed_keys:
            raise ValueError("sensitivity development observations contain a duplicate cell")
        observed_keys.add(key)
        identity = {
            "schema": "sensitivity-development-observation-v1",
            "run_id": value["run_id"],
            "volume_id": volume_id,
            "estimator_id": normalized_estimator,
            "endpoint_id": endpoint_id,
        }
        expected_record_id = f"sensobs-{canonical_config_hash(identity)}"
        if record.get("record_id") != expected_record_id:
            raise ValueError("sensitivity observation record_id is not deterministic")
        normalized_observations.append(
            {
                "record_id": expected_record_id,
                "volume_id": volume_id,
                "data_role": "tta_development",
                "estimator_id": normalized_estimator,
                "endpoint_id": endpoint_id,
                "observed_value": observed_float,
            }
        )
    normalized_observations.sort(key=lambda item: (item["endpoint_id"], item["volume_id"]))
    if observations != normalized_observations:
        raise ValueError("sensitivity development observations must use canonical sorted order")
    return {
        **dict(value),
        "accessed_volume_ids": accessed,
        "observations": normalized_observations,
        "sealed_test_data_accessed": False,
        "development_data_only": True,
    }


def validate_sensitivity_validation_manifest(
    manifest: Mapping[str, object],
    *,
    protocol_config_sha256: str,
    implementation_manifest_sha256: str,
    data_split_manifest_sha256: str,
    data_split_manifest: Mapping[str, object],
    development_ledger_sha256: str,
    development_ledger: Mapping[str, object],
    expected_estimator_id: str | None = None,
) -> dict[str, object]:
    """Recompute a v2 sensitivity decision from its exact development-only ledger.

    ``decision`` and every observed endpoint summary are checked against the ledger. They cannot
    be accepted by manually asserting booleans. The complete ledger access list is intersected
    with the exact sealed-test IDs from the bound full data-split artifact.
    """

    if not isinstance(manifest, Mapping):
        raise TypeError("sensitivity validation manifest must be a mapping")
    expected_fields = {
        "schema_version",
        "purpose",
        "software_validation_scope",
        "estimator_id",
        "decision",
        "engineering_default_only",
        "protocol_config_sha256",
        "implementation_manifest_sha256",
        "data_split_manifest_sha256",
        "development_ledger_sha256",
        "tta_development_volume_ids",
        "acceptance_plan",
        "observed_results",
        "development_data_only",
        "sealed_test_data_accessed",
        "manifest_sha256",
    }
    missing = sorted(expected_fields - set(manifest))
    extra = sorted(set(manifest) - expected_fields)
    if missing or extra:
        raise ValueError(
            "sensitivity validation manifest fields do not match schema v2; "
            f"missing={missing}, unsupported={extra}"
        )
    if (
        manifest.get("schema_version") != 2
        or manifest.get("purpose") != "sensitivity_estimator_development_validation_v2"
    ):
        raise ValueError(
            "sensitivity validation must use sensitivity_estimator_development_validation_v2 "
            "schema v2"
        )
    if (
        manifest.get("software_validation_scope")
        != "integrity_access_scope_and_decision_recomputation_not_observation_authenticity"
    ):
        raise ValueError("sensitivity software_validation_scope is invalid")
    estimator_id = _manifest_identifier(
        manifest.get("estimator_id"), field="sensitivity validation estimator_id"
    )
    if expected_estimator_id is not None and estimator_id != _manifest_identifier(
        expected_estimator_id, field="expected sensitivity estimator_id"
    ):
        raise ValueError("sensitivity validation estimator does not match the protocol candidate")
    config_hash = _manifest_hash(
        manifest.get("protocol_config_sha256"), field="protocol_config_sha256"
    )
    implementation_hash = _manifest_hash(
        manifest.get("implementation_manifest_sha256"),
        field="implementation_manifest_sha256",
    )
    split_hash = _manifest_hash(
        manifest.get("data_split_manifest_sha256"), field="data_split_manifest_sha256"
    )
    ledger_hash = _manifest_hash(
        manifest.get("development_ledger_sha256"), field="development_ledger_sha256"
    )
    expected_hashes = {
        "protocol configuration": (
            config_hash,
            _manifest_hash(protocol_config_sha256, field="expected protocol_config_sha256"),
        ),
        "implementation manifest": (
            implementation_hash,
            _manifest_hash(
                implementation_manifest_sha256,
                field="expected implementation_manifest_sha256",
            ),
        ),
        "full data-split manifest": (
            split_hash,
            _manifest_hash(data_split_manifest_sha256, field="expected data_split_manifest_sha256"),
        ),
        "development ledger": (
            ledger_hash,
            _manifest_hash(development_ledger_sha256, field="expected development_ledger_sha256"),
        ),
    }
    for label, (actual, expected) in expected_hashes.items():
        if actual != expected:
            raise ValueError(f"sensitivity validation binds a different {label}")

    normalized_split = validate_data_split_manifest(data_split_manifest)
    tta_ids = list(normalized_split["tta_development_volume_ids"])
    sealed_ids = list(normalized_split["sealed_test_volume_ids"])
    declared_tta = _manifest_id_list(
        manifest.get("tta_development_volume_ids"),
        field="sensitivity validation tta_development_volume_ids",
    )
    if declared_tta != tta_ids:
        raise ValueError(
            "sensitivity validation TTA-development IDs differ from the bound data split"
        )
    ledger = validate_sensitivity_development_ledger(
        development_ledger,
        protocol_config_sha256=config_hash,
        implementation_manifest_sha256=implementation_hash,
        data_split_manifest_sha256=split_hash,
        estimator_id=estimator_id,
        tta_development_volume_ids=tta_ids,
        sealed_test_volume_ids=sealed_ids,
    )

    plan = _exact_mapping(
        manifest.get("acceptance_plan"),
        fields={"plan_id", "declared_at_utc", "criteria"},
        label="sensitivity acceptance_plan",
    )
    _manifest_identifier(plan.get("plan_id"), field="sensitivity acceptance_plan.plan_id")
    declared_at = _manifest_utc_timestamp(
        plan.get("declared_at_utc"), field="sensitivity acceptance_plan.declared_at_utc"
    )
    recorded_at = _manifest_utc_timestamp(
        ledger.get("recorded_at_utc"), field="sensitivity development ledger recorded_at_utc"
    )
    if declared_at > recorded_at:
        raise ValueError("sensitivity acceptance thresholds were declared after observations")
    criteria = plan.get("criteria")
    if not isinstance(criteria, list) or not criteria:
        raise ValueError("sensitivity acceptance_plan.criteria must be non-empty")
    normalized_criteria: list[dict[str, object]] = []
    endpoint_ids: set[str] = set()
    for index, raw in enumerate(criteria):
        criterion = _exact_mapping(
            raw,
            fields={"endpoint_id", "aggregation", "direction", "threshold"},
            label=f"sensitivity acceptance criterion {index}",
        )
        endpoint = _manifest_identifier(
            criterion.get("endpoint_id"),
            field=f"sensitivity acceptance criterion {index} endpoint_id",
        )
        if endpoint in endpoint_ids:
            raise ValueError("sensitivity acceptance criteria contain duplicate endpoint_id")
        endpoint_ids.add(endpoint)
        if criterion.get("aggregation") != "mean_over_tta_development_volumes":
            raise ValueError("sensitivity acceptance aggregation is unsupported")
        direction = criterion.get("direction")
        if direction not in {"at_most", "at_least"}:
            raise ValueError("sensitivity acceptance direction must be at_most or at_least")
        threshold = criterion.get("threshold")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("sensitivity acceptance threshold must be numeric")
        threshold_float = float(threshold)
        if not math.isfinite(threshold_float):
            raise ValueError("sensitivity acceptance threshold must be finite")
        normalized_criteria.append(
            {
                "endpoint_id": endpoint,
                "aggregation": "mean_over_tta_development_volumes",
                "direction": direction,
                "threshold": threshold_float,
            }
        )
    normalized_criteria.sort(key=lambda item: str(item["endpoint_id"]))
    if criteria != normalized_criteria:
        raise ValueError("sensitivity acceptance criteria must use canonical sorted order")

    by_endpoint: dict[str, dict[str, float]] = {endpoint: {} for endpoint in endpoint_ids}
    for observation in ledger["observations"]:
        endpoint = str(observation["endpoint_id"])
        if endpoint not in by_endpoint:
            raise ValueError("sensitivity ledger contains an undeclared endpoint")
        by_endpoint[endpoint][str(observation["volume_id"])] = float(observation["observed_value"])
    expected_volume_set = set(tta_ids)
    if any(set(values) != expected_volume_set for values in by_endpoint.values()):
        raise ValueError(
            "each sensitivity endpoint must exactly cover every TTA-development volume"
        )

    recomputed: list[dict[str, object]] = []
    for criterion in normalized_criteria:
        endpoint = str(criterion["endpoint_id"])
        values = [by_endpoint[endpoint][volume] for volume in tta_ids]
        aggregate = math.fsum(values) / len(values)
        met = (
            aggregate <= float(criterion["threshold"])
            if criterion["direction"] == "at_most"
            else aggregate >= float(criterion["threshold"])
        )
        recomputed.append(
            {
                "endpoint_id": endpoint,
                "n_volumes": len(values),
                "aggregated_value": aggregate,
                "criterion_met": met,
            }
        )
    if manifest.get("observed_results") != recomputed:
        raise ValueError("sensitivity observed_results do not equal ledger-recomputed results")
    recomputed_decision = (
        "accepted" if all(bool(item["criterion_met"]) for item in recomputed) else "rejected"
    )
    if manifest.get("decision") != recomputed_decision:
        raise ValueError("sensitivity decision does not equal the ledger-recomputed decision")
    expected_engineering_default = recomputed_decision != "accepted"
    if manifest.get("engineering_default_only") is not expected_engineering_default:
        raise ValueError("sensitivity engineering_default_only disagrees with recomputed decision")
    if (
        manifest.get("development_data_only") is not True
        or manifest.get("sealed_test_data_accessed") is not False
    ):
        raise ValueError(
            "sensitivity access flags must be derived as development-only with no sealed-test "
            "access"
        )
    manifest_digest = _manifest_hash(
        manifest.get("manifest_sha256"), field="sensitivity manifest_sha256"
    )
    digest_payload = dict(manifest)
    digest_payload.pop("manifest_sha256")
    if canonical_config_hash(digest_payload) != manifest_digest:
        raise ValueError("sensitivity validation manifest internal canonical digest is invalid")
    return {
        **dict(manifest),
        "decision": recomputed_decision,
        "engineering_default_only": expected_engineering_default,
        "development_data_only": True,
        "sealed_test_data_accessed": False,
    }


def validate_source_checkpoint_manifest(
    manifest: Mapping[str, object],
    *,
    expected_training_seeds: Sequence[int] | None = None,
    source_training_config_semantic_sha256: str | None = None,
    expected_split_manifest_hash: str | None = None,
    expected_model_architecture_id: str | None = None,
    expected_training_objective_version: str | None = None,
    expected_mask_generator_version: str | None = None,
    expected_sensitivity_estimator_id: str | None = None,
) -> dict[str, object]:
    """Validate complete source identities and development-best selection provenance.

    Schema v2 mirrors every field consumed by ``load_source_checkpoint`` and adds a backbone-only
    tensor-schema digest.  Fixed/spatial groups must share all source data, objective, mask,
    sensitivity, backbone, and selection-rule identities; only initializer-specific identity and
    the observed development-best checkpoint may differ.
    """

    if not isinstance(manifest, Mapping):
        raise TypeError("source checkpoint manifest must be a mapping")
    fields = {"schema_version", "source_training_config_semantic_sha256", "checkpoints"}
    missing = sorted(fields - set(manifest))
    extra = sorted(set(manifest) - fields)
    if missing or extra:
        raise ValueError(
            "source checkpoint manifest fields do not match schema v2; "
            f"missing={missing}, unsupported={extra}"
        )
    if manifest.get("schema_version") != 2:
        raise ValueError("source checkpoint manifest schema_version must equal 2")
    source_hash = _manifest_hash(
        manifest.get("source_training_config_semantic_sha256"),
        field="source_training_config_semantic_sha256",
    )
    if source_training_config_semantic_sha256 is not None and source_hash != _manifest_hash(
        source_training_config_semantic_sha256,
        field="expected source_training_config_semantic_sha256",
    ):
        raise ValueError("source checkpoint manifest binds a different source training config")
    raw_checkpoints = manifest.get("checkpoints")
    if not isinstance(raw_checkpoints, list) or not raw_checkpoints:
        raise ValueError("source checkpoint manifest checkpoints must be a non-empty list")
    checkpoint_fields = {
        "config_hash",
        "split_manifest_hash",
        "seed",
        "initializer_kind",
        "methods",
        "model_architecture_id",
        "model_architecture_signature",
        "backbone_architecture_signature",
        "training_objective_version",
        "mask_generator_version",
        "sensitivity_estimator_id",
        "checkpoint_group_id",
        "epoch",
        "step",
        "selection_metric",
        "selection_direction",
        "selection_value",
        "checkpoint_artifact_sha256",
        "checkpoint_state_sha256",
    }
    kinds = {
        "fixed_descriptor_encoder": ("B3", "B4"),
        "spatial_encoder": ("B5", "P"),
    }
    normalized: list[dict[str, object]] = []
    observed: dict[tuple[int, str], dict[str, object]] = {}
    for index, raw in enumerate(raw_checkpoints):
        if not isinstance(raw, Mapping):
            raise ValueError(f"source checkpoint entry {index} must be a mapping")
        entry_missing = sorted(checkpoint_fields - set(raw))
        entry_extra = sorted(set(raw) - checkpoint_fields)
        if entry_missing or entry_extra:
            raise ValueError(
                f"source checkpoint entry {index} fields do not match schema; "
                f"missing={entry_missing}, unsupported={entry_extra}"
            )
        config_hash = _manifest_hash(raw.get("config_hash"), field="config_hash")
        split_hash = _manifest_hash(raw.get("split_manifest_hash"), field="split_manifest_hash")
        seed = raw.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("source checkpoint seed must be a nonnegative integer")
        kind = raw.get("initializer_kind")
        if kind not in kinds:
            raise ValueError("source checkpoint initializer_kind is unsupported")
        methods = raw.get("methods")
        expected_methods = kinds[str(kind)]
        if not isinstance(methods, list) or tuple(methods) != expected_methods:
            raise ValueError(
                f"source checkpoint {kind} methods must equal {list(expected_methods)}"
            )
        artifact_hash = _manifest_hash(
            raw.get("checkpoint_artifact_sha256"), field="checkpoint_artifact_sha256"
        )
        state_hash = _manifest_hash(
            raw.get("checkpoint_state_sha256"), field="checkpoint_state_sha256"
        )
        architecture_id = raw.get("model_architecture_id")
        objective = raw.get("training_objective_version")
        mask_version = raw.get("mask_generator_version")
        estimator_id = raw.get("sensitivity_estimator_id")
        for value, field in (
            (architecture_id, "model_architecture_id"),
            (objective, "training_objective_version"),
            (mask_version, "mask_generator_version"),
            (estimator_id, "sensitivity_estimator_id"),
        ):
            if not isinstance(value, str) or _SAFE_IDENTIFIER_PATTERN.fullmatch(value) is None:
                raise ValueError(f"source checkpoint {field} must be a path-free identifier")
        model_signature = _manifest_hash(
            raw.get("model_architecture_signature"), field="model_architecture_signature"
        )
        backbone_signature = _manifest_hash(
            raw.get("backbone_architecture_signature"),
            field="backbone_architecture_signature",
        )
        group_id = raw.get("checkpoint_group_id")
        group_match = re.fullmatch(r"srcgrp-([0-9a-f]{64})", str(group_id))
        if group_match is None:
            raise ValueError("checkpoint_group_id must equal srcgrp- plus a SHA-256 digest")
        expected_group_digest = canonical_config_hash(
            {
                "schema": "source-checkpoint-group-v1",
                "config_hash": config_hash,
                "split_manifest_hash": split_hash,
                "seed": seed,
                "initializer_kind": kind,
                "model_architecture_id": architecture_id,
                "model_architecture_signature": model_signature,
                "training_objective_version": objective,
                "mask_generator_version": mask_version,
                "sensitivity_estimator_id": estimator_id,
            }
        )
        if group_match.group(1) != expected_group_digest:
            raise ValueError("checkpoint_group_id is not the deterministic source identity")
        epoch = raw.get("epoch")
        step = raw.get("step")
        for value, field in ((epoch, "epoch"), (step, "step")):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"source checkpoint {field} must be a nonnegative integer")
        selection_metric = raw.get("selection_metric")
        selection_direction = raw.get("selection_direction")
        if selection_metric != "development_magnitude_l1":
            raise ValueError("selection_metric must equal development_magnitude_l1")
        if selection_direction != "minimize":
            raise ValueError("selection_direction must equal minimize")
        selection_value = raw.get("selection_value")
        if (
            isinstance(selection_value, bool)
            or not isinstance(selection_value, (int, float))
            or not math.isfinite(float(selection_value))
            or float(selection_value) < 0.0
        ):
            raise ValueError("selection_value must be finite and nonnegative")
        key = (seed, str(kind))
        if key in observed:
            raise ValueError(f"duplicate source checkpoint group for seed {seed} and {kind}")
        item = {
            "config_hash": config_hash,
            "split_manifest_hash": split_hash,
            "seed": seed,
            "initializer_kind": kind,
            "methods": list(expected_methods),
            "model_architecture_id": architecture_id,
            "model_architecture_signature": model_signature,
            "backbone_architecture_signature": backbone_signature,
            "training_objective_version": objective,
            "mask_generator_version": mask_version,
            "sensitivity_estimator_id": estimator_id,
            "checkpoint_group_id": str(group_id),
            "epoch": epoch,
            "step": step,
            "selection_metric": selection_metric,
            "selection_direction": selection_direction,
            "selection_value": float(selection_value),
            "checkpoint_artifact_sha256": artifact_hash,
            "checkpoint_state_sha256": state_hash,
        }
        observed[key] = item
        normalized.append(item)
    if expected_training_seeds is not None:
        seeds: list[int] = []
        for value in expected_training_seeds:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("expected training seeds must be nonnegative integers")
            seeds.append(value)
        if not seeds or len(seeds) != len(set(seeds)):
            raise ValueError("expected training seeds must be non-empty and unique")
    else:
        seeds = sorted({seed for seed, _ in observed})
    expected_keys = {(seed, kind) for seed in seeds for kind in kinds}
    if set(observed) != expected_keys:
        raise ValueError(
            "source checkpoint groups must exactly cover protocol training seeds; "
            f"missing={sorted(expected_keys - set(observed))}, "
            f"unexpected={sorted(set(observed) - expected_keys)}"
        )
    expectations = {
        "config_hash": source_hash,
        "split_manifest_hash": expected_split_manifest_hash,
        "model_architecture_id": expected_model_architecture_id,
        "training_objective_version": expected_training_objective_version,
        "mask_generator_version": expected_mask_generator_version,
        "sensitivity_estimator_id": expected_sensitivity_estimator_id,
    }
    for field, expected in expectations.items():
        values = {item[field] for item in normalized}
        if len(values) != 1:
            raise ValueError(f"source checkpoint groups must share one {field}")
        if expected is not None and values != {expected}:
            raise ValueError(f"source checkpoint {field} does not match the sealed protocol")
    if len({item["backbone_architecture_signature"] for item in normalized}) != 1:
        raise ValueError("fixed/spatial checkpoints must have backbone-equivalent tensor schemas")
    if (
        len({item["selection_metric"] for item in normalized}) != 1
        or len({item["selection_direction"] for item in normalized}) != 1
    ):
        raise ValueError("source checkpoint groups must share one development selection rule")
    for kind in kinds:
        signatures = {
            item["model_architecture_signature"]
            for item in normalized
            if item["initializer_kind"] == kind
        }
        if len(signatures) != 1:
            raise ValueError("architecture signature changed across training seeds")
    for seed in seeds:
        fixed = observed[(seed, "fixed_descriptor_encoder")]
        spatial = observed[(seed, "spatial_encoder")]
        if fixed["model_architecture_signature"] == spatial["model_architecture_signature"]:
            raise ValueError("fixed and spatial initializer signatures must remain distinct")
        if fixed["checkpoint_artifact_sha256"] == spatial["checkpoint_artifact_sha256"]:
            raise ValueError("fixed and spatial checkpoints must bind distinct artifacts")
        if fixed["checkpoint_state_sha256"] == spatial["checkpoint_state_sha256"]:
            raise ValueError("fixed and spatial checkpoints must bind distinct states")
    normalized.sort(key=lambda item: (int(item["seed"]), str(item["initializer_kind"])))
    return {
        "schema_version": 2,
        "source_training_config_semantic_sha256": source_hash,
        "checkpoints": normalized,
    }


def seal_protocol(
    *,
    protocol_path: Path | str,
    config_path: Path | str,
    output_path: Path | str,
    project_root: Path | str,
    created_at: datetime | None = None,
) -> dict[str, object]:
    """Create an immutable protocol seal manifest without modifying source files.

    The output is created with exclusive-create semantics, so an existing manifest is never
    overwritten. Protocol and configuration inputs must be regular, non-symlink files within
    ``project_root``. The returned mapping is exactly the value written to disk.
    """

    root = Path(project_root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    protocol_input = Path(protocol_path)
    config_input = Path(config_path)
    if protocol_input.is_symlink() or config_input.is_symlink():
        raise ValueError("protocol_path and config_path must not be symlinks")
    protocol = protocol_input.resolve(strict=True)
    config = config_input.resolve(strict=True)
    output = Path(output_path).resolve(strict=False)
    for label, source in (("protocol_path", protocol), ("config_path", config)):
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"{label} must be a non-symlink regular file")
        _relative_project_path(source, root, label=label)
    if protocol == config:
        raise ValueError("protocol_path and config_path must be different files")
    if output in {protocol, config}:
        raise ValueError("output_path must not target the protocol or configuration source")
    _relative_project_path(output, root, label="output_path")

    protocol_bytes_before = protocol.read_bytes()
    config_bytes_before = config.read_bytes()
    parsed_config = load_config_file(config)
    if not isinstance(parsed_config, Mapping):
        raise ValueError("configuration root must be a mapping before protocol sealing")
    if parsed_config.get("status") != "sealed":
        raise ValueError("configuration status must equal 'sealed' before protocol sealing")
    if parsed_config.get("sealed_test_locked") is not True:
        raise ValueError("configuration sealed_test_locked must be true before protocol sealing")
    bound_artifacts, bound_bytes_before = _resolve_bound_seal_artifacts(
        parsed_config,
        root=root,
        protected_paths={protocol, config, output},
    )
    _validate_source_training_config_binding(
        parsed_config,
        root=root,
        bound_artifacts=bound_artifacts,
    )
    bound_by_role = {record["role"]: record for record in bound_artifacts}
    implementation_record = bound_by_role.get("implementation_manifest")
    environment_record = bound_by_role.get("environment_snapshot")
    if implementation_record is not None or environment_record is not None:
        if implementation_record is None or environment_record is None:
            raise ValueError(
                "implementation_manifest and environment_snapshot must be sealed together"
            )
        from safetta_mri.environment import (
            load_environment_snapshot,
            recapture_and_compare_environment_snapshot,
        )
        from safetta_mri.implementation import (
            load_implementation_manifest,
            verify_implementation_manifest,
        )

        implementation_path = root / str(implementation_record["relative_path"])
        environment_path = root / str(environment_record["relative_path"])
        implementation_manifest = load_implementation_manifest(implementation_path)
        verify_implementation_manifest(implementation_manifest, project_root=root)
        environment_snapshot = load_environment_snapshot(environment_path)
        environment_bindings = environment_snapshot["bindings"]
        if not isinstance(environment_bindings, Mapping):  # pragma: no cover - validator proves it
            raise AssertionError("validated environment bindings invariant failed")
        if (
            environment_bindings["implementation_manifest_artifact_sha256"]
            != implementation_record["artifact_sha256"]
        ):
            raise ValueError(
                "environment snapshot does not bind the sealed implementation manifest bytes"
            )
        if environment_bindings["protocol_config_canonical_sha256"] != canonical_config_hash(
            parsed_config
        ):
            raise ValueError(
                "environment snapshot does not bind the sealed protocol configuration semantics"
            )
        uv_lock_path = root / "uv.lock"
        if uv_lock_path.is_symlink() or not uv_lock_path.is_file():
            raise ValueError("strict environment sealing requires a regular project uv.lock")
        if environment_bindings["uv_lock_artifact_sha256"] != hash_artifact(uv_lock_path):
            raise ValueError("environment snapshot does not bind the live project uv.lock bytes")
        recapture_and_compare_environment_snapshot(
            environment_snapshot,
            uv_lock_path=uv_lock_path,
            implementation_manifest_path=implementation_path,
            protocol_config_path=config,
        )
    data_config = parsed_config.get("data")
    identifiers_config = parsed_config.get("identifiers")
    expected_dataset = (
        data_config.get("primary_candidate") if isinstance(data_config, Mapping) else None
    )
    expected_derivation = (
        identifiers_config.get("volume_id_derivation")
        if isinstance(identifiers_config, Mapping)
        else None
    )
    governance_record = bound_by_role.get("data_governance_attestation")
    data_split_record = bound_by_role.get("data_split_manifest")
    analysis_policy: dict[str, object] | None = None
    if governance_record is not None or data_split_record is not None:
        analysis_policy = _validate_formal_analysis_unit_policy(parsed_config)
        if (
            not isinstance(expected_dataset, str)
            or _SAFE_IDENTIFIER_PATTERN.fullmatch(expected_dataset) is None
        ):
            raise ValueError("data.primary_candidate must be a path-free sealed dataset ID")
        if (
            not isinstance(expected_derivation, str)
            or _SAFE_IDENTIFIER_PATTERN.fullmatch(expected_derivation) is None
        ):
            raise ValueError(
                "identifiers.volume_id_derivation must be a path-free sealed identifier"
            )
    validated_split: dict[str, object] | None = None
    split_manifest_for_sensitivity: Mapping[str, object] | None = None
    if governance_record is not None:
        governance = load_config_file(root / governance_record["relative_path"])
        if not isinstance(governance, Mapping):
            raise ValueError("bound data governance attestation must be a mapping")
        validated_governance = validate_data_governance_attestation(
            governance,
            expected_dataset_id=(expected_dataset if isinstance(expected_dataset, str) else None),
        )
        if analysis_policy is None:  # pragma: no cover - initialized with the role above
            raise AssertionError("formal analysis policy was not initialized")
        if any(validated_governance[field] != value for field, value in analysis_policy.items()):
            raise ValueError("data governance attestation conflicts with the analysis-unit policy")
    if data_split_record is not None:
        split_manifest = load_config_file(root / data_split_record["relative_path"])
        if not isinstance(split_manifest, Mapping):
            raise ValueError("bound data split manifest must be a mapping")
        split_manifest_for_sensitivity = split_manifest
        validated_split = validate_data_split_manifest(
            split_manifest,
            expected_dataset_id=(expected_dataset if isinstance(expected_dataset, str) else None),
            expected_volume_id_derivation=(
                expected_derivation if isinstance(expected_derivation, str) else None
            ),
        )
        if analysis_policy is None:  # pragma: no cover - initialized with the role above
            raise AssertionError("formal analysis policy was not initialized")
        if any(validated_split[field] != value for field, value in analysis_policy.items()):
            raise ValueError("data split manifest conflicts with the analysis-unit policy")
    sensitivity_record = bound_by_role.get("sensitivity_validation")
    sensitivity_ledger_record = bound_by_role.get("sensitivity_development_ledger")
    sensitivity_bundle = (
        sensitivity_record,
        sensitivity_ledger_record,
        implementation_record,
        data_split_record,
    )
    if any(record is not None for record in sensitivity_bundle):
        if any(record is None for record in sensitivity_bundle):
            raise ValueError(
                "sensitivity_validation, sensitivity_development_ledger, data_split_manifest, "
                "and implementation_manifest must be sealed together"
            )
        assert sensitivity_record is not None
        assert sensitivity_ledger_record is not None
        assert implementation_record is not None
        assert data_split_record is not None
        if split_manifest_for_sensitivity is None:
            raise AssertionError("validated split manifest was not retained")
        sensitivity_manifest = load_config_file(root / sensitivity_record["relative_path"])
        if not isinstance(sensitivity_manifest, Mapping):
            raise ValueError("bound sensitivity validation manifest must be a mapping")
        sensitivity_ledger = load_config_file(root / sensitivity_ledger_record["relative_path"])
        if not isinstance(sensitivity_ledger, Mapping):
            raise ValueError("bound sensitivity development ledger must be a mapping")
        model = parsed_config.get("model")
        validate_sensitivity_validation_manifest(
            sensitivity_manifest,
            protocol_config_sha256=canonical_config_hash(parsed_config),
            implementation_manifest_sha256=implementation_record["artifact_sha256"],
            data_split_manifest_sha256=data_split_record["artifact_sha256"],
            data_split_manifest=split_manifest_for_sensitivity,
            development_ledger_sha256=sensitivity_ledger_record["artifact_sha256"],
            development_ledger=sensitivity_ledger,
            expected_estimator_id=(
                model.get("sensitivity_estimator_candidate")
                if isinstance(model, Mapping)
                and isinstance(model.get("sensitivity_estimator_candidate"), str)
                else None
            ),
        )
    calibration_record = bound_by_role.get("inference_calibration")
    expected_design_record = bound_by_role.get("expected_design_manifest")
    calibration_bundle = (
        calibration_record,
        expected_design_record,
        implementation_record,
    )
    if any(record is not None for record in calibration_bundle):
        if any(record is None for record in calibration_bundle):
            raise ValueError(
                "inference_calibration, expected_design_manifest, and "
                "implementation_manifest must be sealed together"
            )
        assert calibration_record is not None
        assert expected_design_record is not None
        assert implementation_record is not None
        from safetta_mri.inference_calibration import validate_inference_calibration_manifest

        calibration_manifest = load_config_file(root / calibration_record["relative_path"])
        expected_design = load_config_file(root / expected_design_record["relative_path"])
        if not isinstance(calibration_manifest, Mapping):
            raise ValueError("bound inference calibration manifest must be a mapping")
        if not isinstance(expected_design, Mapping):
            raise ValueError("bound expected design manifest must be a mapping")
        validate_inference_calibration_manifest(
            calibration_manifest,
            protocol_config=parsed_config,
            protocol_config_sha256=canonical_config_hash(parsed_config),
            expected_design=expected_design,
            expected_design_sha256=expected_design_record["artifact_sha256"],
            implementation_manifest_sha256=implementation_record["artifact_sha256"],
        )
    checkpoint_record = bound_by_role.get("source_checkpoint_manifest")
    if checkpoint_record is not None:
        checkpoint_manifest = load_config_file(root / checkpoint_record["relative_path"])
        if not isinstance(checkpoint_manifest, Mapping):
            raise ValueError("bound source checkpoint manifest must be a mapping")
        randomness = parsed_config.get("randomness")
        training_seeds: Sequence[int] | None = None
        if isinstance(randomness, Mapping):
            raw_seeds = randomness.get("training_seeds")
            if isinstance(raw_seeds, Sequence) and not isinstance(
                raw_seeds, (str, bytes, bytearray)
            ):
                training_seeds = raw_seeds  # type: ignore[assignment]
        source_training = parsed_config.get("source_training")
        source_training_hash: str | None = None
        objective: str | None = None
        if isinstance(source_training, Mapping):
            declared = source_training.get("isolated_config_semantic_sha256")
            if declared is not None:
                source_training_hash = _manifest_hash(
                    declared, field="source_training.isolated_config_semantic_sha256"
                )
            raw_objective = source_training.get("objective")
            if isinstance(raw_objective, str):
                objective = raw_objective
        split_hash: str | None = None
        if validated_split is not None:
            split_hash = str(validated_split["source_split_semantic_sha256"])
        model = parsed_config.get("model")
        architecture_id = model.get("backbone") if isinstance(model, Mapping) else None
        estimator_id = (
            model.get("sensitivity_estimator_candidate") if isinstance(model, Mapping) else None
        )
        sampling = parsed_config.get("retrospective_sampling")
        mask_version = sampling.get("generator_version") if isinstance(sampling, Mapping) else None
        validate_source_checkpoint_manifest(
            checkpoint_manifest,
            expected_training_seeds=training_seeds,
            source_training_config_semantic_sha256=source_training_hash,
            expected_split_manifest_hash=split_hash,
            expected_model_architecture_id=(
                architecture_id if isinstance(architecture_id, str) else None
            ),
            expected_training_objective_version=objective,
            expected_mask_generator_version=(
                mask_version if isinstance(mask_version, str) else None
            ),
            expected_sensitivity_estimator_id=(
                estimator_id if isinstance(estimator_id, str) else None
            ),
        )
    manifest: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": _utc_timestamp(created_at),
        "sealed_test_locked": True,
        "hash_algorithm": "sha256",
        "canonical_config_format": CANONICAL_FORMAT,
        "protocol": {
            "relative_path": _relative_project_path(protocol, root, label="protocol_path"),
            "artifact_sha256": hashlib.sha256(protocol_bytes_before).hexdigest(),
        },
        "config": {
            "relative_path": _relative_project_path(config, root, label="config_path"),
            "canonical_sha256": canonical_config_hash(parsed_config),
            "artifact_sha256": hashlib.sha256(config_bytes_before).hexdigest(),
        },
        "bound_artifacts": bound_artifacts,
    }
    serialized = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"

    output.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    descriptor = os.open(output, flags, 0o600)
    try:
        payload = serialized.encode("utf-8")
        written = os.write(descriptor, payload)
        if written != len(payload):
            raise OSError(f"short seal-manifest write: wrote {written} of {len(payload)} bytes")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)

    if protocol.read_bytes() != protocol_bytes_before or config.read_bytes() != config_bytes_before:
        raise RuntimeError("protocol or configuration changed while the seal was being created")
    for artifact, before in bound_bytes_before.items():
        if artifact.read_bytes() != before:
            raise RuntimeError("a bound seal artifact changed while the seal was being created")
    return manifest


def _field_tokens(key: str) -> set[str]:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    separated = set(filter(None, re.split(r"[^a-z0-9]+", key.lower())))
    return separated | {compact}


def _check_no_sensitive_fields(value: object, *, location: str = "$") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"ledger key at {location} must be a string")
            if _field_tokens(key) & _FORBIDDEN_FIELD_COMPONENTS:
                raise ValueError(
                    f"raw-path or patient-identifier field is forbidden: {location}.{key}"
                )
            _check_no_sensitive_fields(item, location=f"{location}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, item in enumerate(value):
            _check_no_sensitive_fields(item, location=f"{location}[{index}]")
    elif isinstance(value, str):
        lowered = value.lower()
        if (
            lowered.startswith("file://")
            or value.startswith("/")
            or value.startswith(("./", "../", ".\\", "..\\"))
            or _WINDOWS_ABSOLUTE_PATTERN.search(value)
            or _UNC_PATTERN.search(value)
            or _RELATIVE_FILE_PATTERN.search(value)
        ):
            raise ValueError(f"absolute/raw path value is forbidden at {location}")


def _require_safe_identifier(record: Mapping[str, object], field: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or _SAFE_IDENTIFIER_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{field} must be a non-empty path-free identifier of at most 128 characters"
        )
    return value


def _require_hash(record: Mapping[str, object], field: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 hex digest")
    return value


def _require_seed(record: Mapping[str, object], field: str, *, allow_string: bool = False) -> None:
    value = record.get(field)
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a nonnegative integer")
    if isinstance(value, int) and value >= 0:
        return
    if allow_string and isinstance(value, str) and _SAFE_IDENTIFIER_PATTERN.fullmatch(value):
        return
    suffix = " or path-free identifier" if allow_string else ""
    raise ValueError(f"{field} must be a nonnegative integer{suffix}")


def _parse_utc_timestamp(record: Mapping[str, object], field: str) -> datetime:
    value = record.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty ISO-8601 UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be a valid ISO-8601 UTC timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError(f"{field} must include a UTC offset")
    return parsed


def _validate_metrics(metrics: object) -> None:
    if not isinstance(metrics, Mapping) or not metrics:
        raise ValueError("completed runs require a non-empty metrics mapping")
    for name, value in metrics.items():
        if not isinstance(name, str) or _SAFE_IDENTIFIER_PATTERN.fullmatch(name) is None:
            raise ValueError("metric names must be path-free identifiers")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"metric {name!r} must be numeric")
        if not math.isfinite(float(value)):
            raise ValueError(f"metric {name!r} must be finite")


def _validate_artifact_hashes(artifact_hashes: object, *, required: bool) -> None:
    if artifact_hashes is None and not required:
        return
    if not isinstance(artifact_hashes, Mapping) or not artifact_hashes:
        qualifier = "completed runs require" if required else "artifact_hashes must be"
        raise ValueError(f"{qualifier} a non-empty artifact-hash mapping")
    for name, value in artifact_hashes.items():
        if not isinstance(name, str) or _SAFE_IDENTIFIER_PATTERN.fullmatch(name) is None:
            raise ValueError("artifact names must be path-free identifiers")
        if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
            raise ValueError(f"artifact hash {name!r} must be a lowercase SHA-256 hex digest")


def _require_boolean(record: Mapping[str, object], field: str) -> bool:
    value = record.get(field)
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a boolean")
    return value


def _validate_nonnegative_measure(record: Mapping[str, object], field: str) -> None:
    value = record.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite nonnegative number")
    if not math.isfinite(float(value)) or value < 0:
        raise ValueError(f"{field} must be a finite nonnegative number")


def _require_failure_reason(record: Mapping[str, object], *, status: str) -> None:
    reason = record.get("failure_reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(f"{status} runs require a non-empty failure_reason")


def _validate_run_record_v2(record: Mapping[str, object]) -> None:
    """Validate a lossless benchmark-to-ledger terminal record."""

    fields = {
        "schema_version",
        "record_type",
        "materialized_at_utc",
        "run_id",
        "volume_id",
        "condition_id",
        "mask_seed",
        "training_seed",
        "method",
        "slice_role_sha256",
        "status",
        "failure_reason",
        "fallback_used",
        "fallback_description",
        "estimator_id",
        "sensitivity_validation_decision",
        "engineering_default_only",
        "binding",
        "outcome",
    }
    missing = sorted(fields - set(record))
    extra = sorted(set(record) - fields)
    if missing or extra:
        raise ValueError(
            "run record schema v2 fields do not match exactly; "
            f"missing={missing}, unsupported={extra}"
        )
    if record.get("record_type") != "safetta_mri_terminal_run":
        raise ValueError("schema v2 record_type must equal safetta_mri_terminal_run")
    _parse_utc_timestamp(record, "materialized_at_utc")
    for field in ("run_id", "volume_id", "condition_id", "method", "estimator_id"):
        _require_safe_identifier(record, field)
    _require_seed(record, "mask_seed")
    _require_seed(record, "training_seed")
    _require_hash(record, "slice_role_sha256")
    status = record.get("status")
    if status not in {"completed", "failed"}:
        raise ValueError("schema v2 status must be completed or failed")
    fallback = _require_boolean(record, "fallback_used")
    reason = record.get("failure_reason")
    fallback_description = record.get("fallback_description")
    if status == "failed":
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("failed schema v2 records require failure_reason")
        if fallback:
            raise ValueError("failed schema v2 records cannot use fallback")
    elif reason is not None:
        raise ValueError("completed schema v2 records must have failure_reason=null")
    if fallback:
        if fallback_description != "deploy_matching_frozen_reconstruction":
            raise ValueError("fallback description must equal the protocol-planned action")
    elif fallback_description is not None:
        raise ValueError("non-fallback schema v2 records require fallback_description=null")
    decision = record.get("sensitivity_validation_decision")
    if decision not in {"accepted", "rejected", "pending"}:
        raise ValueError("invalid sensitivity_validation_decision")
    engineering_default = _require_boolean(record, "engineering_default_only")
    if status == "completed" and (decision != "accepted" or engineering_default):
        raise ValueError(
            "completed schema v2 records require accepted sensitivity validation and "
            "engineering_default_only=false"
        )
    binding = record.get("binding")
    binding_fields = {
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
        "checkpoint_artifact_sha256",
        "checkpoint_state_sha256",
    }
    if not isinstance(binding, Mapping) or set(binding) != binding_fields:
        raise ValueError("schema v2 binding must contain exactly the required hash fields")
    for field in binding_fields:
        _require_hash(binding, field)
    outcome = record.get("outcome")
    if not isinstance(outcome, Mapping):
        raise ValueError("schema v2 outcome must be a mapping")
    # Import lazily to keep the generic provenance primitives independent at import time.
    from safetta_mri.results import validate_raw_outcome_record

    validate_raw_outcome_record(outcome)
    mirrors = {
        "run_id": "run_id",
        "volume_id": "volume_id",
        "condition_id": "condition_id",
        "mask_seed": "mask_seed",
        "training_seed": "training_seed",
        "method": "method",
        "estimator_id": "sensitivity_estimator_id",
    }
    for ledger_field, outcome_field in mirrors.items():
        if record[ledger_field] != outcome.get(outcome_field):
            raise ValueError(f"schema v2 {ledger_field} disagrees with the raw outcome")
    raw_status = outcome.get("status")
    expected_status = (
        "completed" if raw_status in {"completed", "completed_with_fallback"} else raw_status
    )
    if status != expected_status:
        raise ValueError("schema v2 status disagrees with the raw outcome")
    if fallback != (raw_status == "completed_with_fallback"):
        raise ValueError("schema v2 fallback_used disagrees with the raw outcome")
    if record["slice_role_sha256"] != outcome.get("slice_role_sha256", record["slice_role_sha256"]):
        raise ValueError("schema v2 slice_role_sha256 disagrees with the raw outcome")
    hash_mirrors = {
        "protocol_config_sha256": "config_sha256",
        "protocol_document_sha256": "protocol_sha256",
        "implementation_manifest_sha256": "implementation_sha256",
        "environment_snapshot_sha256": "environment_snapshot_sha256",
        "checkpoint_artifact_sha256": "checkpoint_artifact_sha256",
        "checkpoint_state_sha256": "checkpoint_state_sha256",
    }
    for binding_field, outcome_field in hash_mirrors.items():
        if binding[binding_field] != outcome.get(outcome_field):
            raise ValueError(f"binding {binding_field} disagrees with the raw outcome")


def validate_run_record(record: Mapping[str, object]) -> None:
    """Validate one terminal experiment-run record before ledger append.

    Completed records require finite metrics and artifact hashes. Failed records require a
    non-empty failure reason and may include hashes of diagnostic artifacts. Absolute path
    values and raw-path/patient-identifier field names are rejected recursively.
    """

    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    _check_no_sensitive_fields(record)
    schema_version = record.get("schema_version", SCHEMA_VERSION)
    if schema_version == RUN_RECORD_SCHEMA_VERSION:
        _validate_run_record_v2(record)
        canonical_config_bytes(dict(record))
        return
    _require_safe_identifier(record, "run_id")
    _require_safe_identifier(record, "method")
    _require_safe_identifier(record, "condition")
    _require_safe_identifier(record, "volume_pseudonym")
    _require_seed(record, "train_seed")
    _require_seed(record, "mask_seed")
    _require_seed(record, "split_seed", allow_string=True)
    _require_hash(record, "config_hash")
    _require_hash(record, "seal_hash")

    started = _parse_utc_timestamp(record, "started_at_utc")
    ended = _parse_utc_timestamp(record, "ended_at_utc")
    if ended < started:
        raise ValueError("ended_at_utc must not precede started_at_utc")

    if isinstance(schema_version, bool) or schema_version != SCHEMA_VERSION:
        raise ValueError(f"schema_version must equal {SCHEMA_VERSION}")
    _require_boolean(record, "rollback")
    fallback_used = _require_boolean(record, "fallback_used")
    status = record.get("status")
    if status == "completed":
        if fallback_used:
            raise ValueError("completed runs require fallback_used=false")
        _validate_metrics(record.get("metrics"))
        _validate_artifact_hashes(record.get("artifact_hashes"), required=True)
        _validate_nonnegative_measure(record, "runtime_seconds")
        _validate_nonnegative_measure(record, "peak_memory_bytes")
        if "failure_reason" in record:
            raise ValueError("completed runs must not include failure_reason")
    elif status == "completed_with_fallback":
        if not fallback_used:
            raise ValueError("completed_with_fallback runs require fallback_used=true")
        _require_failure_reason(record, status=status)
        _validate_metrics(record.get("metrics"))
        _validate_artifact_hashes(record.get("artifact_hashes"), required=True)
        _validate_nonnegative_measure(record, "runtime_seconds")
        _validate_nonnegative_measure(record, "peak_memory_bytes")
    elif status == "failed":
        _require_failure_reason(record, status=status)
        if "metrics" in record:
            raise ValueError("failed runs must not include metrics")
        _validate_artifact_hashes(record.get("artifact_hashes"), required=False)
        for field in ("runtime_seconds", "peak_memory_bytes"):
            if field in record:
                _validate_nonnegative_measure(record, field)
    else:
        raise ValueError("status must be 'completed', 'completed_with_fallback', or 'failed'")

    # This final pass rejects NaN/Infinity in optional metadata as well.
    canonical_config_bytes(dict(record))


def _thread_lock_for(path: Path) -> threading.Lock:
    key = os.path.normcase(str(path.resolve(strict=False)))
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.Lock())


@contextmanager
def _interprocess_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle: BinaryIO = lock_path.open("a+b")
    locked = False
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
            os.fsync(handle.fileno())
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        locked = True
        yield
    finally:
        try:
            if locked:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _existing_run_ids(ledger_path: Path) -> set[str]:
    if not ledger_path.exists():
        return set()
    if ledger_path.is_symlink() or not ledger_path.is_file():
        raise ValueError("ledger must be a non-symlink regular file")
    payload = ledger_path.read_bytes()
    if payload and not payload.endswith(b"\n"):
        raise ValueError("existing ledger is truncated: final line has no newline")
    run_ids: set[str] = set()
    for line_number, raw_line in enumerate(payload.splitlines(), start=1):
        if not raw_line.strip():
            raise ValueError(f"existing ledger contains a blank line at {line_number}")
        try:
            parsed = json.loads(
                raw_line,
                object_pairs_hook=_unique_json_object,
                parse_constant=_reject_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"existing ledger line {line_number} is invalid JSON") from exc
        if not isinstance(parsed, Mapping):
            raise ValueError(f"existing ledger line {line_number} must contain an object")
        validate_run_record(parsed)
        run_id = str(parsed["run_id"])
        if run_id in run_ids:
            raise ValueError(f"existing ledger contains duplicate run_id {run_id!r}")
        run_ids.add(run_id)
    return run_ids


def append_run_record(ledger_path: Path | str, record: Mapping[str, object]) -> None:
    """Atomically append one validated JSON line while rejecting duplicate run IDs.

    A sidecar inter-process lock and an in-process thread lock cover the complete
    read/check/append transaction. The record itself is emitted through exactly one
    ``os.write`` call opened with append semantics and then fsynced.
    """

    validate_run_record(record)
    ledger = Path(ledger_path).resolve(strict=False)
    if ledger.is_symlink():
        raise ValueError("ledger symlinks are forbidden")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    line = canonical_config_bytes(dict(record)) + b"\n"
    run_id = str(record["run_id"])
    thread_lock = _thread_lock_for(ledger)
    with thread_lock, _interprocess_lock(ledger.with_name(f"{ledger.name}.lock")):
        if run_id in _existing_run_ids(ledger):
            raise ValueError(f"duplicate run_id is forbidden: {run_id!r}")
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY
        descriptor = os.open(ledger, flags, 0o600)
        try:
            written = os.write(descriptor, line)
            if written != len(line):
                raise OSError(f"short ledger write: wrote {written} of {len(line)} bytes")
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
