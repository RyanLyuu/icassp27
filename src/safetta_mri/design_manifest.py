"""Build the path-free, pre-seal formal experiment design artifacts.

This module is intentionally metadata-only.  It derives pseudonymous volume
identifiers from test HDF5 paths below an explicit data root and inspects the
validated dataset shapes through :class:`~safetta_mri.fastmri.FastMRIVolumeReader`.
It never calls ``read_slice`` and therefore never reads k-space or target values.

The two emitted artifacts are a schema-v1 slice-role manifest and a schema-v3
expected-design manifest.  The latter binds the exact bytes of the former and
enumerates the complete B3/B4/B5/P Cartesian grid before protocol sealing.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Literal

from safetta_mri.fastmri import FastMRIVolumeReader
from safetta_mri.provenance import (
    canonical_config_hash,
    hash_artifact,
    load_config_file,
    validate_data_split_manifest,
)
from safetta_mri.slice_selection import SLICE_SELECTOR_VERSION, select_adaptation_slices

__all__ = [
    "EXPECTED_DESIGN_SCHEMA_VERSION",
    "SLICE_ROLE_SCHEMA_VERSION",
    "FormalDesignArtifacts",
    "build_formal_design_artifacts",
    "inspect_test_volume_shapes",
    "prepare_formal_design",
    "publish_formal_design_artifacts",
]

EXPECTED_DESIGN_SCHEMA_VERSION = 3
SLICE_ROLE_SCHEMA_VERSION = 1

_FORMAL_CONDITION_IDS = ("C0", "C1", "C2", "C3")
_FORMAL_METHOD_IDS = ("B3", "B4", "B5", "P")
_EXPECTED_FACTORIAL_METHODS = (
    {"id": "B3", "operator_initializer": "fixed_descriptor_encoder", "tta": False},
    {"id": "B4", "operator_initializer": "fixed_descriptor_encoder", "tta": True},
    {"id": "B5", "operator_initializer": "spatial_encoder", "tta": False},
    {"id": "P", "operator_initializer": "spatial_encoder", "tta": True},
)
_EXPECTED_TEST_OPERATORS = (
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
)
_SAFE_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")


@dataclass(frozen=True, slots=True)
class FormalDesignArtifacts:
    """In-memory formal design artifacts and exact-byte digests."""

    slice_role_manifest: dict[str, object]
    expected_design_manifest: dict[str, object]
    slice_role_bytes: bytes
    expected_design_bytes: bytes
    slice_role_artifact_sha256: str
    expected_design_artifact_sha256: str

    @property
    def volume_count(self) -> int:
        """Return the number of sealed-test acquisition volumes."""

        volumes = self.expected_design_manifest["volume_ids"]
        if not isinstance(volumes, list):  # pragma: no cover - construction invariant
            raise AssertionError("expected-design volume_ids construction invariant failed")
        return len(volumes)

    @property
    def cell_count(self) -> int:
        """Return the number of predeclared Cartesian experiment cells."""

        cells = self.expected_design_manifest["cells"]
        if not isinstance(cells, list):  # pragma: no cover - construction invariant
            raise AssertionError("expected-design cells construction invariant failed")
        return len(cells)

    def path_free_summary(self) -> dict[str, object]:
        """Return a success summary containing no filesystem locations or results."""

        return {
            "artifact_type": "formal_design_preseal_summary_v1",
            "pre_seal": True,
            "results_generated": False,
            "result_values_accessed": False,
            "volume_count": self.volume_count,
            "cell_count": self.cell_count,
            "slice_role_manifest_sha256": self.slice_role_artifact_sha256,
            "expected_design_manifest_sha256": self.expected_design_artifact_sha256,
        }


@dataclass(frozen=True, slots=True)
class _LockedDesign:
    design_id: str
    dataset_id: str
    volume_id_derivation: str
    requested_slices: int
    edge_fraction: float
    short_volume_policy: Literal["use_all_eligible", "error"]
    condition_ids: tuple[str, ...]
    mask_seeds: tuple[int, ...]
    training_seeds: tuple[int, ...]
    method_ids: tuple[str, ...]


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"protocol {name} must be a string-keyed mapping")
    return value


def _safe_identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or _SAFE_IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"{name} must be a path-free identifier")
    if value in {".", ".."}:
        raise ValueError(f"{name} must not be a path segment")
    return value


def _seed_list(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"protocol {name} must be a non-empty list")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in value):
        raise ValueError(f"protocol {name} must contain non-negative integers")
    seeds = tuple(value)
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"protocol {name} must contain unique seeds")
    return seeds


def _locked_protocol_design(protocol: Mapping[str, object]) -> _LockedDesign:
    if protocol.get("schema_version") != 1:
        raise ValueError("protocol schema_version must equal 1")
    study_id = _safe_identifier(protocol.get("study_id"), "protocol study_id")
    if study_id != "safetta_mri_v1":
        raise ValueError("formal design builder only supports study_id='safetta_mri_v1'")
    if (
        protocol.get("status") != "preregistration_draft"
        or protocol.get("sealed_test_locked") is not False
    ):
        raise ValueError("formal design must be prepared from the unsealed preregistration draft")

    data = _mapping(protocol.get("data"), "data")
    dataset_id = _safe_identifier(data.get("primary_candidate"), "protocol dataset ID")
    if (
        data.get("hdf5_target_key") != "reconstruction_rss"
        or data.get("minimum_disjoint_unit") != "acquisition_volume"
        or data.get("patient_disjointness") != "unverified_without_authorized_grouping_key"
    ):
        raise ValueError("protocol data identity/unit/limitation differs from formal schema v1")

    identifiers = _mapping(protocol.get("identifiers"), "identifiers")
    derivation = _safe_identifier(
        identifiers.get("volume_id_derivation"), "protocol volume_id_derivation"
    )
    if (
        derivation != "hmac_sha256_data_root_relative_path_v1"
        or identifiers.get("salt_environment_variable") != "SAFETTA_ID_SALT"
        or identifiers.get("salt_persistence") != "forbidden"
    ):
        raise ValueError("protocol pseudonymous volume-ID policy is unsupported")

    adaptation = _mapping(protocol.get("adaptation"), "adaptation")
    if adaptation.get("slice_selector") != SLICE_SELECTOR_VERSION:
        raise ValueError("protocol slice selector does not match the implemented selector version")
    requested = adaptation.get("slices_per_volume")
    if isinstance(requested, bool) or not isinstance(requested, int) or requested <= 0:
        raise ValueError("protocol adaptation.slices_per_volume must be a positive integer")
    edge_fraction = adaptation.get("adaptation_edge_fraction")
    if isinstance(edge_fraction, bool) or not isinstance(edge_fraction, (int, float)):
        raise ValueError("protocol adaptation_edge_fraction must be a real number")
    normalized_edge_fraction = float(edge_fraction)
    if not math.isfinite(normalized_edge_fraction) or not 0.0 <= normalized_edge_fraction < 0.5:
        raise ValueError("protocol adaptation_edge_fraction must lie in [0, 0.5)")
    short_policy = adaptation.get("short_volume_policy")
    if short_policy not in {"use_all_eligible", "error"}:
        raise ValueError("protocol short_volume_policy is unsupported")

    operators = protocol.get("test_operators")
    if (
        not isinstance(operators, list)
        or tuple(dict(item) for item in operators if isinstance(item, Mapping))
        != _EXPECTED_TEST_OPERATORS
        or len(operators) != len(_EXPECTED_TEST_OPERATORS)
    ):
        raise ValueError("protocol test_operators must exactly equal the locked C0-C3 definitions")
    condition_ids = tuple(str(item["id"]) for item in operators)
    if condition_ids != _FORMAL_CONDITION_IDS:  # pragma: no cover - implied by exact records
        raise AssertionError("formal condition construction invariant failed")

    randomness = _mapping(protocol.get("randomness"), "randomness")
    if randomness.get("split_seed_fields") != ["volume_id", "condition_id", "mask_seed"]:
        raise ValueError("protocol split_seed_fields differ from the formal identity")
    mask_seeds = _seed_list(randomness.get("evaluation_mask_seeds"), "evaluation_mask_seeds")
    training_seeds = _seed_list(randomness.get("training_seeds"), "training_seeds")

    methods = protocol.get("factorial_methods")
    if (
        not isinstance(methods, list)
        or tuple(dict(item) for item in methods if isinstance(item, Mapping))
        != _EXPECTED_FACTORIAL_METHODS
        or len(methods) != len(_EXPECTED_FACTORIAL_METHODS)
    ):
        raise ValueError("protocol factorial_methods must exactly equal the locked B3/B4/B5/P grid")
    method_ids = tuple(str(item["id"]) for item in methods)
    if method_ids != _FORMAL_METHOD_IDS:  # pragma: no cover - implied by exact records
        raise AssertionError("formal method construction invariant failed")

    return _LockedDesign(
        design_id=f"{study_id}_formal_design_v3",
        dataset_id=dataset_id,
        volume_id_derivation=derivation,
        requested_slices=requested,
        edge_fraction=normalized_edge_fraction,
        short_volume_policy=short_policy,
        condition_ids=condition_ids,
        mask_seeds=mask_seeds,
        training_seeds=training_seeds,
        method_ids=method_ids,
    )


def _artifact_bytes(manifest: Mapping[str, object]) -> bytes:
    return (
        json.dumps(
            manifest,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _looks_absolute_path(value: str) -> bool:
    return value.startswith(("/", "\\\\")) or _WINDOWS_ABSOLUTE.match(value) is not None


def _assert_path_free_json(value: object, *, location: str = "$") -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite number is forbidden at {location}")
        return
    if isinstance(value, str):
        if _looks_absolute_path(value):
            raise ValueError(f"absolute filesystem path is forbidden at {location}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"non-string JSON key is forbidden at {location}")
            _assert_path_free_json(item, location=f"{location}.{key}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for index, item in enumerate(value):
            _assert_path_free_json(item, location=f"{location}[{index}]")
        return
    raise TypeError(f"non-JSON value is forbidden at {location}: {type(value).__name__}")


def _normalized_salt(id_salt: str | bytes) -> bytes:
    salt = id_salt.encode("utf-8") if isinstance(id_salt, str) else id_salt
    if not isinstance(salt, bytes) or len(salt) < 16:
        raise ValueError("SAFETTA_ID_SALT must contain at least 16 private bytes")
    return salt


def inspect_test_volume_shapes(
    *,
    data_root: Path | str,
    id_salt: str | bytes,
) -> dict[str, int]:
    """Return pseudonymous volume IDs and slice counts without reading values."""

    _normalized_salt(id_salt)
    root = Path(data_root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    candidates = sorted(
        (
            candidate
            for candidate in root.rglob("*")
            if candidate.suffix.lower() in {".h5", ".hdf5"}
        ),
        key=lambda candidate: candidate.relative_to(root).as_posix(),
    )
    if not candidates:
        raise ValueError("test data root contains no .h5 or .hdf5 volumes")

    counts: dict[str, int] = {}
    for candidate in candidates:
        reader = FastMRIVolumeReader(candidate, data_root=root, id_salt=id_salt)
        volume_id = reader.metadata.volume_id
        if volume_id in counts:
            raise ValueError("test data root produced a duplicate pseudonymous volume ID")
        counts[volume_id] = reader.metadata.number_of_slices
    return dict(sorted(counts.items()))


def _slice_role_manifest(
    volume_slice_counts: Mapping[str, int], locked: _LockedDesign
) -> dict[str, object]:
    records: list[dict[str, object]] = []
    for volume_id in sorted(volume_slice_counts):
        _safe_identifier(volume_id, "pseudonymous volume_id")
        n_slices = volume_slice_counts[volume_id]
        if isinstance(n_slices, bool) or not isinstance(n_slices, int) or n_slices <= 0:
            raise ValueError("every HDF5 volume must have a positive integer slice count")
        selection = select_adaptation_slices(
            n_slices,
            requested=locked.requested_slices,
            edge_fraction=locked.edge_fraction,
            short_volume_policy=locked.short_volume_policy,
        )
        role_payload: dict[str, object] = {
            "schema_version": SLICE_ROLE_SCHEMA_VERSION,
            "selector_version": SLICE_SELECTOR_VERSION,
            "number_of_slices": n_slices,
            "primary_evaluation_indices": list(range(n_slices)),
            "adaptation_indices": list(selection.adaptation_indices),
            "non_adaptation_indices": list(selection.non_adaptation_indices),
        }
        records.append(
            {
                "volume_id": volume_id,
                "selector_version": SLICE_SELECTOR_VERSION,
                "n_slices": n_slices,
                "adaptation_indices": list(selection.adaptation_indices),
                "non_adaptation_indices": list(selection.non_adaptation_indices),
                "primary_evaluation_indices": list(range(n_slices)),
                "slice_role_sha256": canonical_config_hash(role_payload),
            }
        )

    payload: dict[str, object] = {
        "schema_version": SLICE_ROLE_SCHEMA_VERSION,
        "selector_version": SLICE_SELECTOR_VERSION,
        "selector_settings": {
            "requested": locked.requested_slices,
            "edge_fraction": locked.edge_fraction,
            "short_volume_policy": locked.short_volume_policy,
        },
        "volumes": records,
    }
    manifest = dict(payload)
    manifest["manifest_sha256"] = canonical_config_hash(payload)
    return manifest


def _expected_design_manifest(
    *,
    locked: _LockedDesign,
    volume_ids: tuple[str, ...],
    slice_role_artifact_sha256: str,
    role_hashes: Mapping[str, str],
) -> dict[str, object]:
    if _SHA256.fullmatch(slice_role_artifact_sha256) is None:
        raise ValueError("slice-role artifact digest must be lowercase SHA-256")
    dimensions: tuple[Sequence[object], ...] = (
        volume_ids,
        locked.condition_ids,
        locked.mask_seeds,
        locked.training_seeds,
        locked.method_ids,
    )
    cells = [
        {
            "volume_id": str(volume_id),
            "condition_id": str(condition_id),
            "mask_seed": int(mask_seed),
            "training_seed": int(training_seed),
            "method": str(method),
            "slice_role_sha256": role_hashes[str(volume_id)],
        }
        for volume_id, condition_id, mask_seed, training_seed, method in product(*dimensions)
    ]
    return {
        "schema_version": EXPECTED_DESIGN_SCHEMA_VERSION,
        "design_id": locked.design_id,
        "slice_role_manifest_sha256": slice_role_artifact_sha256,
        "volume_ids": list(volume_ids),
        "condition_ids": list(locked.condition_ids),
        "mask_seeds": list(locked.mask_seeds),
        "training_seeds": list(locked.training_seeds),
        "method_ids": list(locked.method_ids),
        "cells": cells,
    }


def build_formal_design_artifacts(
    *,
    protocol_config: Mapping[str, object],
    data_split_manifest: Mapping[str, object],
    volume_slice_counts: Mapping[str, int],
) -> FormalDesignArtifacts:
    """Build both manifests after validating all pre-seal design identities."""

    if not isinstance(protocol_config, Mapping):
        raise TypeError("protocol_config must be a mapping")
    if not isinstance(data_split_manifest, Mapping):
        raise TypeError("data_split_manifest must be a mapping")
    if not isinstance(volume_slice_counts, Mapping) or not volume_slice_counts:
        raise ValueError("volume_slice_counts must be a non-empty mapping")

    locked = _locked_protocol_design(protocol_config)
    validated_split = validate_data_split_manifest(
        data_split_manifest,
        expected_dataset_id=locked.dataset_id,
        expected_volume_id_derivation=locked.volume_id_derivation,
    )
    sealed_ids = tuple(validated_split["sealed_test_volume_ids"])
    observed_ids = tuple(sorted(volume_slice_counts))
    if set(observed_ids) != set(sealed_ids):
        missing = len(set(sealed_ids) - set(observed_ids))
        unexpected = len(set(observed_ids) - set(sealed_ids))
        raise ValueError(
            "derived test HDF5 IDs do not exactly match sealed_test_volume_ids; "
            f"missing_count={missing}, unexpected_count={unexpected}"
        )
    if observed_ids != sealed_ids:
        raise ValueError("sealed_test_volume_ids must use canonical sorted order")

    slice_manifest = _slice_role_manifest(volume_slice_counts, locked)
    _assert_path_free_json(slice_manifest)
    slice_bytes = _artifact_bytes(slice_manifest)
    slice_artifact_hash = _sha256_bytes(slice_bytes)
    volume_records = slice_manifest["volumes"]
    if not isinstance(volume_records, list):  # pragma: no cover - construction invariant
        raise AssertionError("slice-role volumes construction invariant failed")
    role_hashes = {
        str(record["volume_id"]): str(record["slice_role_sha256"])
        for record in volume_records
        if isinstance(record, Mapping)
    }
    if len(role_hashes) != len(volume_records):  # pragma: no cover - construction invariant
        raise AssertionError("slice-role record construction invariant failed")

    expected_manifest = _expected_design_manifest(
        locked=locked,
        volume_ids=sealed_ids,
        slice_role_artifact_sha256=slice_artifact_hash,
        role_hashes=role_hashes,
    )
    _assert_path_free_json(expected_manifest)
    expected_bytes = _artifact_bytes(expected_manifest)
    return FormalDesignArtifacts(
        slice_role_manifest=slice_manifest,
        expected_design_manifest=expected_manifest,
        slice_role_bytes=slice_bytes,
        expected_design_bytes=expected_bytes,
        slice_role_artifact_sha256=slice_artifact_hash,
        expected_design_artifact_sha256=_sha256_bytes(expected_bytes),
    )


def _output_pair(
    slice_role_output: Path | str,
    expected_design_output: Path | str,
    *,
    create_parent: bool,
) -> tuple[Path, Path]:
    raw_slice = Path(slice_role_output)
    raw_expected = Path(expected_design_output)
    if raw_slice.suffix.lower() != ".json" or raw_expected.suffix.lower() != ".json":
        raise ValueError("formal design outputs must use .json filenames")
    slice_parent = raw_slice.parent.resolve()
    expected_parent = raw_expected.parent.resolve()
    if slice_parent != expected_parent:
        raise ValueError("slice-role and expected-design outputs must share one directory")
    if create_parent:
        slice_parent.mkdir(parents=True, exist_ok=True)
    if not slice_parent.is_dir():
        raise NotADirectoryError(slice_parent)
    slice_path = slice_parent / raw_slice.name
    expected_path = slice_parent / raw_expected.name
    if slice_path == expected_path:
        raise ValueError("slice-role and expected-design outputs must be distinct files")
    return slice_path, expected_path


def _lexists(path: Path) -> bool:
    return os.path.lexists(os.fspath(path))


def _write_exclusive_temp(parent: Path, payload: bytes) -> Path:
    temp = parent / f".safetta-formal-design-{uuid.uuid4().hex}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    descriptor = os.open(temp, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        if _lexists(temp):
            temp.unlink()
        raise
    return temp


def publish_formal_design_artifacts(
    artifacts: FormalDesignArtifacts,
    *,
    slice_role_output: Path | str,
    expected_design_output: Path | str,
) -> None:
    """Publish both complete files without overwrite, rolling back on failure.

    Fully written O_EXCL temporary files are hard-linked into their final names.
    Hard-link creation has O_EXCL semantics on the destination and exposes only
    complete bytes.  If either publication or verification fails, every final
    file created by this call is removed.
    """

    if not isinstance(artifacts, FormalDesignArtifacts):
        raise TypeError("artifacts must be FormalDesignArtifacts")
    slice_path, expected_path = _output_pair(
        slice_role_output, expected_design_output, create_parent=True
    )
    for path in (slice_path, expected_path):
        if _lexists(path):
            raise FileExistsError(
                f"refusing to overwrite existing formal design artifact: {path.name}"
            )

    temp_paths: list[Path] = []
    published: list[tuple[Path, Path]] = []
    try:
        temp_paths.append(_write_exclusive_temp(slice_path.parent, artifacts.slice_role_bytes))
        temp_paths.append(_write_exclusive_temp(slice_path.parent, artifacts.expected_design_bytes))
        for temp, target in zip(temp_paths, (slice_path, expected_path), strict=True):
            os.link(temp, target)
            published.append((target, temp))
        if hash_artifact(slice_path) != artifacts.slice_role_artifact_sha256:
            raise OSError("published slice-role artifact failed exact-byte verification")
        if hash_artifact(expected_path) != artifacts.expected_design_artifact_sha256:
            raise OSError("published expected-design artifact failed exact-byte verification")
    except BaseException:
        for target, temp in reversed(published):
            try:
                if _lexists(target) and os.path.samefile(target, temp):
                    target.unlink()
            except OSError:
                # Preserve the original exception; same-file checks prevent
                # deleting a concurrently replaced destination.
                pass
        raise
    finally:
        for temp in temp_paths:
            try:
                if _lexists(temp):
                    temp.unlink()
            except OSError:
                pass


def prepare_formal_design(
    *,
    protocol_config_path: Path | str,
    data_split_manifest_path: Path | str,
    data_root: Path | str,
    id_salt: str | bytes,
    slice_role_output: Path | str,
    expected_design_output: Path | str,
) -> FormalDesignArtifacts:
    """Inspect structural metadata, build the formal design, and publish it."""

    # Check destination policy before opening any test HDF5 file.  Publication
    # repeats the check to close the race before its O_EXCL links.
    slice_path, expected_path = _output_pair(
        slice_role_output, expected_design_output, create_parent=True
    )
    for path in (slice_path, expected_path):
        if _lexists(path):
            raise FileExistsError(
                f"refusing to overwrite existing formal design artifact: {path.name}"
            )

    protocol = load_config_file(protocol_config_path)
    data_split = load_config_file(data_split_manifest_path)
    if not isinstance(protocol, Mapping):
        raise ValueError("protocol config root must be a mapping")
    if not isinstance(data_split, Mapping):
        raise ValueError("data split manifest root must be a mapping")
    counts = inspect_test_volume_shapes(data_root=data_root, id_salt=id_salt)
    artifacts = build_formal_design_artifacts(
        protocol_config=protocol,
        data_split_manifest=data_split,
        volume_slice_counts=counts,
    )

    salt = _normalized_salt(id_salt)
    combined = artifacts.slice_role_bytes + artifacts.expected_design_bytes
    if salt in combined:
        raise ValueError("private ID salt must never be serialized into formal design artifacts")
    root = Path(data_root).resolve(strict=True)
    root_forms = {str(root).encode("utf-8"), root.as_posix().encode("utf-8")}
    if any(value and value in combined for value in root_forms):
        raise ValueError("data-root paths must never be serialized into formal design artifacts")

    publish_formal_design_artifacts(
        artifacts,
        slice_role_output=slice_path,
        expected_design_output=expected_path,
    )
    return artifacts
