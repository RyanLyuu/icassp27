"""Strict, path-free execution-environment evidence for formal runs.

The snapshot deliberately records only stable public runtime properties.  It binds
the exact lock and implementation-manifest bytes and the semantic protocol
configuration, but never serializes input or output paths, host names, GPU UUIDs,
environment variables, or command lines.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import torch

from safetta_mri.provenance import (
    canonical_config_bytes,
    canonical_config_hash,
    hash_artifact,
    load_config_file,
)

__all__ = [
    "ENVIRONMENT_PURPOSE",
    "ENVIRONMENT_SCHEMA_VERSION",
    "EnvironmentDriftError",
    "build_environment_snapshot",
    "capture_environment_snapshot",
    "collect_live_environment",
    "load_environment_snapshot",
    "publish_environment_snapshot",
    "recapture_and_compare_environment_snapshot",
    "render_environment_snapshot",
    "validate_environment_snapshot",
]

ENVIRONMENT_SCHEMA_VERSION = 2
ENVIRONMENT_PURPOSE = "formal_execution_environment_snapshot_v2"

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_PACKAGE_NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_TIMESTAMP_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")
_PACKAGE_SEPARATOR_PATTERN = re.compile(r"[-_.]+")


class EnvironmentDriftError(ValueError):
    """Raised when a strict live recapture differs from a stored snapshot."""


def _exact_keys(value: Mapping[str, object], expected: set[str], *, field: str) -> None:
    actual = set(value)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"unexpected={extra}")
        raise ValueError(f"{field} fields drifted: {', '.join(details)}")


def _mapping(value: object, *, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise TypeError(f"{field} must be a string-keyed mapping")
    return value


def _sequence(value: object, *, field: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{field} must be an array")
    return value


def _string(value: object, *, field: str, maximum: int = 256) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise ValueError(f"{field} must be a non-empty string of at most {maximum} characters")
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise ValueError(f"{field} contains forbidden control characters")
    if "/" in value or "\\" in value:
        raise ValueError(f"{field} contains a forbidden path-like value")
    return value


def _optional_string(value: object, *, field: str, maximum: int = 256) -> str | None:
    if value is None:
        return None
    return _string(value, field=field, maximum=maximum)


def _boolean(value: object, *, field: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{field} must be boolean")
    return value


def _integer(
    value: object,
    *,
    field: str,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        bound = f" between {minimum} and {maximum}" if maximum is not None else f" >= {minimum}"
        raise ValueError(f"{field} must be an integer{bound}")
    return value


def _sha256(value: object, *, field: str) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _utc_timestamp(value: object) -> str:
    if not isinstance(value, str) or _TIMESTAMP_PATTERN.fullmatch(value) is None:
        raise ValueError(
            "captured_at_utc must be a canonical microsecond UTC timestamp ending in Z"
        )
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as exc:
        raise ValueError("captured_at_utc is not a valid timestamp") from exc
    if parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError("captured_at_utc must use UTC")
    return value


def _format_timestamp(value: datetime | None) -> str:
    timestamp = datetime.now(UTC) if value is None else value
    if not isinstance(timestamp, datetime) or timestamp.tzinfo is None:
        raise ValueError("captured_at must be a timezone-aware datetime")
    return timestamp.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _canonical_package_name(value: object) -> str:
    name = _string(value, field="package metadata name", maximum=128)
    normalized = _PACKAGE_SEPARATOR_PATTERN.sub("-", name).lower()
    if _PACKAGE_NAME_PATTERN.fullmatch(normalized) is None:
        raise ValueError("package metadata contains a non-canonicalizable name")
    return normalized


def _collect_packages() -> list[dict[str, str]]:
    versions: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        name = _canonical_package_name(distribution.metadata.get("Name"))
        version = _string(distribution.version, field=f"package version for {name}", maximum=256)
        prior = versions.get(name)
        if prior is not None and prior != version:
            raise RuntimeError(f"conflicting installed versions reported for package {name}")
        versions[name] = version
    return [{"name": name, "version": versions[name]} for name in sorted(versions)]


def _collect_gpus(cuda_available: bool) -> list[dict[str, object]]:
    if not cuda_available:
        return []
    records: list[dict[str, object]] = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        records.append(
            {
                "index": index,
                "name": str(properties.name),
                "compute_capability_major": int(properties.major),
                "compute_capability_minor": int(properties.minor),
                "total_memory_bytes": int(properties.total_memory),
                "multi_processor_count": int(properties.multi_processor_count),
            }
        )
    return records


def collect_live_environment() -> dict[str, object]:
    """Collect stable path-free runtime fields without binding any artifacts."""

    packages = _collect_packages()
    package_versions = {record["name"]: record["version"] for record in packages}
    torch_distribution_version = package_versions.get("torch")
    if torch_distribution_version is None:
        raise RuntimeError("installed distribution inventory does not contain torch")
    cuda_available = bool(torch.cuda.is_available())
    cudnn_available = bool(torch.backends.cudnn.is_available())
    cudnn_version = torch.backends.cudnn.version() if cudnn_available else None
    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    gpus = _collect_gpus(cuda_available)
    if len(gpus) != device_count:
        raise RuntimeError("CUDA device inventory changed during environment capture")
    return {
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
            "cache_tag": sys.implementation.cache_tag,
            "byte_order": sys.byteorder,
            "debug_build": hasattr(sys, "gettotalrefcount"),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "torch": {
            "version": str(torch.__version__),
            "distribution_version": torch_distribution_version,
            "git_version": torch.version.git_version,
            "debug_build": bool(torch.version.debug),
        },
        "cuda": {
            "available": cuda_available,
            "compiled_version": torch.version.cuda,
            "cudnn_available": cudnn_available,
            "cudnn_version": int(cudnn_version) if cudnn_version is not None else None,
            "device_count": device_count,
        },
        "gpus": gpus,
        "packages": packages,
    }


def _regular_file(path: Path | str, *, field: str) -> Path:
    candidate = Path(path)
    if candidate.is_symlink():
        raise ValueError(f"{field} must not be a symlink")
    if not candidate.is_file():
        raise FileNotFoundError(f"{field} is not a regular file")
    return candidate


def _stable_artifact_hash(path: Path | str, *, field: str) -> str:
    candidate = _regular_file(path, field=field)
    first = hash_artifact(candidate)
    second = hash_artifact(candidate)
    if first != second:
        raise RuntimeError(f"{field} changed while its exact bytes were being captured")
    return first


def _stable_protocol_hash(path: Path | str) -> str:
    candidate = _regular_file(path, field="protocol config")
    first_artifact_hash = hash_artifact(candidate)
    parsed = load_config_file(candidate)
    second_artifact_hash = hash_artifact(candidate)
    if first_artifact_hash != second_artifact_hash:
        raise RuntimeError("protocol config changed while its semantic hash was being captured")
    return canonical_config_hash(parsed)


def build_environment_snapshot(
    *,
    uv_lock_path: Path | str,
    implementation_manifest_path: Path | str,
    protocol_config_path: Path | str,
    captured_at: datetime | None = None,
) -> dict[str, object]:
    """Build and strictly validate a schema-v2 live environment snapshot."""

    if Path(uv_lock_path).name != "uv.lock":
        raise ValueError("uv lock input must be named uv.lock")
    bindings = {
        "uv_lock_artifact_sha256": _stable_artifact_hash(uv_lock_path, field="uv lock"),
        "implementation_manifest_artifact_sha256": _stable_artifact_hash(
            implementation_manifest_path,
            field="implementation manifest",
        ),
        "protocol_config_canonical_sha256": _stable_protocol_hash(protocol_config_path),
    }
    live = collect_live_environment()
    snapshot: dict[str, object] = {
        "schema_version": ENVIRONMENT_SCHEMA_VERSION,
        "purpose": ENVIRONMENT_PURPOSE,
        "captured_at_utc": _format_timestamp(captured_at),
        "bindings": bindings,
        **live,
    }
    return validate_environment_snapshot(snapshot)


def validate_environment_snapshot(snapshot: Mapping[str, object]) -> dict[str, object]:
    """Return a normalized snapshot or fail closed on any schema/value drift."""

    root = _mapping(snapshot, field="environment snapshot")
    # This rejects non-finite numbers and unsupported Python objects before
    # field-specific validation can mask them as an unrelated schema error.
    canonical_config_bytes(root)
    _exact_keys(
        root,
        {
            "schema_version",
            "purpose",
            "captured_at_utc",
            "bindings",
            "python",
            "platform",
            "torch",
            "cuda",
            "gpus",
            "packages",
        },
        field="environment snapshot",
    )
    if type(root["schema_version"]) is not int or root["schema_version"] != 2:
        raise ValueError("environment snapshot schema_version must equal 2")
    if root["purpose"] != ENVIRONMENT_PURPOSE:
        raise ValueError(f"environment snapshot purpose must equal {ENVIRONMENT_PURPOSE}")
    _utc_timestamp(root["captured_at_utc"])

    bindings = _mapping(root["bindings"], field="bindings")
    _exact_keys(
        bindings,
        {
            "uv_lock_artifact_sha256",
            "implementation_manifest_artifact_sha256",
            "protocol_config_canonical_sha256",
        },
        field="bindings",
    )
    for key in bindings:
        _sha256(bindings[key], field=f"bindings.{key}")

    python = _mapping(root["python"], field="python")
    _exact_keys(
        python,
        {"implementation", "version", "cache_tag", "byte_order", "debug_build"},
        field="python",
    )
    _string(python["implementation"], field="python.implementation", maximum=64)
    _string(python["version"], field="python.version", maximum=64)
    _string(python["cache_tag"], field="python.cache_tag", maximum=64)
    if python["byte_order"] not in {"little", "big"}:
        raise ValueError("python.byte_order must be little or big")
    _boolean(python["debug_build"], field="python.debug_build")

    platform_record = _mapping(root["platform"], field="platform")
    _exact_keys(platform_record, {"system", "release", "machine"}, field="platform")
    for key in platform_record:
        _string(platform_record[key], field=f"platform.{key}", maximum=256)

    torch_record = _mapping(root["torch"], field="torch")
    _exact_keys(
        torch_record,
        {"version", "distribution_version", "git_version", "debug_build"},
        field="torch",
    )
    torch_version = _string(torch_record["version"], field="torch.version", maximum=128)
    torch_distribution_version = _string(
        torch_record["distribution_version"], field="torch.distribution_version", maximum=128
    )
    _optional_string(torch_record["git_version"], field="torch.git_version", maximum=128)
    _boolean(torch_record["debug_build"], field="torch.debug_build")

    cuda = _mapping(root["cuda"], field="cuda")
    _exact_keys(
        cuda,
        {
            "available",
            "compiled_version",
            "cudnn_available",
            "cudnn_version",
            "device_count",
        },
        field="cuda",
    )
    cuda_available = _boolean(cuda["available"], field="cuda.available")
    compiled_version = _optional_string(
        cuda["compiled_version"], field="cuda.compiled_version", maximum=64
    )
    cudnn_available = _boolean(cuda["cudnn_available"], field="cuda.cudnn_available")
    cudnn_version = cuda["cudnn_version"]
    if cudnn_version is not None:
        _integer(cudnn_version, field="cuda.cudnn_version", minimum=1)
    if cudnn_available != (cudnn_version is not None):
        raise ValueError("cuda.cudnn_available must agree with cuda.cudnn_version")
    device_count = _integer(cuda["device_count"], field="cuda.device_count", maximum=1024)
    if cuda_available and compiled_version is None:
        raise ValueError("CUDA cannot be available without a compiled CUDA version")
    if cuda_available != (device_count > 0):
        raise ValueError("cuda.available must agree with a positive cuda.device_count")

    gpus = _sequence(root["gpus"], field="gpus")
    if len(gpus) != device_count:
        raise ValueError("gpus length must equal cuda.device_count")
    gpu_keys = {
        "index",
        "name",
        "compute_capability_major",
        "compute_capability_minor",
        "total_memory_bytes",
        "multi_processor_count",
    }
    for expected_index, item in enumerate(gpus):
        gpu = _mapping(item, field=f"gpus[{expected_index}]")
        _exact_keys(gpu, gpu_keys, field=f"gpus[{expected_index}]")
        if _integer(gpu["index"], field=f"gpus[{expected_index}].index") != expected_index:
            raise ValueError("GPU indices must be consecutive and ordered from zero")
        _string(gpu["name"], field=f"gpus[{expected_index}].name", maximum=256)
        _integer(
            gpu["compute_capability_major"],
            field=f"gpus[{expected_index}].compute_capability_major",
            maximum=99,
        )
        _integer(
            gpu["compute_capability_minor"],
            field=f"gpus[{expected_index}].compute_capability_minor",
            maximum=99,
        )
        _integer(
            gpu["total_memory_bytes"],
            field=f"gpus[{expected_index}].total_memory_bytes",
            minimum=1,
        )
        _integer(
            gpu["multi_processor_count"],
            field=f"gpus[{expected_index}].multi_processor_count",
            minimum=1,
        )

    packages = _sequence(root["packages"], field="packages")
    if not packages:
        raise ValueError("packages must contain the installed distribution inventory")
    package_names: list[str] = []
    package_versions: dict[str, str] = {}
    for index, item in enumerate(packages):
        package = _mapping(item, field=f"packages[{index}]")
        _exact_keys(package, {"name", "version"}, field=f"packages[{index}]")
        name = _string(package["name"], field=f"packages[{index}].name", maximum=128)
        if _PACKAGE_NAME_PATTERN.fullmatch(name) is None:
            raise ValueError("package names must be lowercase normalized distribution names")
        version = _string(package["version"], field=f"packages[{index}].version", maximum=256)
        package_names.append(name)
        package_versions[name] = version
    if package_names != sorted(package_names) or len(set(package_names)) != len(package_names):
        raise ValueError("packages must be unique and sorted by canonical name")
    if package_versions.get("torch") != torch_distribution_version:
        raise ValueError(
            "packages must bind the same torch distribution version as the torch record"
        )
    if (
        torch_version.split("+", maxsplit=1)[0]
        != torch_distribution_version.split("+", maxsplit=1)[0]
    ):
        raise ValueError("torch runtime and distribution versions must share the same public base")

    # Canonical JSON round-tripping returns only plain JSON containers and also
    # ensures no caller-owned mutable objects escape the validation boundary.
    return json.loads(canonical_config_bytes(root).decode("utf-8"))


def load_environment_snapshot(path: Path | str) -> dict[str, object]:
    """Load a JSON snapshot with duplicate/non-finite checks and validate it."""

    candidate = _regular_file(path, field="environment snapshot")
    if candidate.suffix.lower() != ".json":
        raise ValueError("environment snapshot must use a .json filename")
    parsed = load_config_file(candidate)
    return validate_environment_snapshot(_mapping(parsed, field="environment snapshot"))


def render_environment_snapshot(snapshot: Mapping[str, object]) -> bytes:
    """Render validated snapshot bytes in the repository canonical JSON format."""

    return canonical_config_bytes(validate_environment_snapshot(snapshot)) + b"\n"


def _lexists(path: Path) -> bool:
    return os.path.lexists(os.fspath(path))


def _write_exclusive_temp(parent: Path, payload: bytes) -> Path:
    temp = parent / f".safetta-environment-{uuid.uuid4().hex}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    descriptor = os.open(temp, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            written = handle.write(payload)
            if written != len(payload):
                raise OSError("environment snapshot write was incomplete")
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        if _lexists(temp):
            temp.unlink()
        raise
    return temp


def publish_environment_snapshot(
    snapshot: Mapping[str, object],
    output: Path | str,
) -> str:
    """Atomically publish complete bytes with O_EXCL semantics and no overwrite."""

    raw_output = Path(output)
    if raw_output.suffix.lower() != ".json":
        raise ValueError("environment snapshot output must use a .json filename")
    raw_output.parent.mkdir(parents=True, exist_ok=True)
    parent = raw_output.parent.resolve(strict=True)
    target = parent / raw_output.name
    if _lexists(target):
        raise FileExistsError("refusing to overwrite an existing environment snapshot")
    payload = render_environment_snapshot(snapshot)
    expected_hash = hashlib.sha256(payload).hexdigest()
    temp: Path | None = None
    try:
        temp = _write_exclusive_temp(parent, payload)
        os.link(temp, target)
        if hash_artifact(target) != expected_hash:
            raise OSError("published environment snapshot failed exact-byte verification")
    except BaseException:
        if temp is not None:
            try:
                if _lexists(target) and os.path.samefile(target, temp):
                    target.unlink()
            except OSError:
                pass
        raise
    finally:
        if temp is not None:
            try:
                if _lexists(temp):
                    temp.unlink()
            except OSError:
                pass
    return expected_hash


def capture_environment_snapshot(
    *,
    uv_lock_path: Path | str,
    implementation_manifest_path: Path | str,
    protocol_config_path: Path | str,
    output: Path | str,
    captured_at: datetime | None = None,
) -> tuple[dict[str, object], str]:
    """Build and exclusively publish a schema-v2 live snapshot."""

    snapshot = build_environment_snapshot(
        uv_lock_path=uv_lock_path,
        implementation_manifest_path=implementation_manifest_path,
        protocol_config_path=protocol_config_path,
        captured_at=captured_at,
    )
    artifact_hash = publish_environment_snapshot(snapshot, output)
    return snapshot, artifact_hash


def _difference_paths(expected: object, observed: object, *, path: str = "$") -> list[str]:
    if type(expected) is not type(observed):
        return [path]
    if isinstance(expected, dict):
        paths: list[str] = []
        for key in sorted(set(expected) | set(observed)):
            child = f"{path}.{key}"
            if key not in expected or key not in observed:
                paths.append(child)
            else:
                paths.extend(_difference_paths(expected[key], observed[key], path=child))
            if len(paths) >= 8:
                break
        return paths
    if isinstance(expected, list):
        if len(expected) != len(observed):
            return [path]
        paths = []
        for index, (left, right) in enumerate(zip(expected, observed, strict=True)):
            paths.extend(_difference_paths(left, right, path=f"{path}[{index}]"))
            if len(paths) >= 8:
                break
        return paths
    return [] if expected == observed else [path]


def recapture_and_compare_environment_snapshot(
    snapshot: Mapping[str, object],
    *,
    uv_lock_path: Path | str,
    implementation_manifest_path: Path | str,
    protocol_config_path: Path | str,
) -> dict[str, object]:
    """Recapture live state and reject every drift except the capture timestamp."""

    expected = validate_environment_snapshot(snapshot)
    observed = build_environment_snapshot(
        uv_lock_path=uv_lock_path,
        implementation_manifest_path=implementation_manifest_path,
        protocol_config_path=protocol_config_path,
    )
    expected_without_time = dict(expected)
    observed_without_time = dict(observed)
    expected_without_time.pop("captured_at_utc")
    observed_without_time.pop("captured_at_utc")
    differences = _difference_paths(expected_without_time, observed_without_time)
    if differences:
        raise EnvironmentDriftError(
            "live environment differs from the sealed snapshot at " + ", ".join(differences[:8])
        )
    return observed
