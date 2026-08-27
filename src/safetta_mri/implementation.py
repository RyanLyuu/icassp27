"""Build and verify the immutable SafeTTA-MRI implementation manifest.

The manifest covers the complete, direct-glob formal implementation surface:

* ``src/safetta_mri/*.py``
* ``scripts/*.py``
* ``schemas/*.json``
* ``configs/*.yaml``
* ``pyproject.toml``
* ``uv.lock``

Nested files and files outside those scopes are deliberately not part of schema v1.
Every covered regular file is bound by its project-relative POSIX name, exact byte
count, and SHA-256 digest.  Validation is structural; live verification additionally
rescans the project and rejects missing, unexpected, replaced, or modified files.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import uuid
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from safetta_mri.provenance import canonical_config_bytes, canonical_config_hash

__all__ = [
    "IMPLEMENTATION_MANIFEST_SCHEMA_VERSION",
    "IMPLEMENTATION_SCOPES",
    "build_implementation_manifest",
    "create_implementation_manifest",
    "implementation_manifest_bytes",
    "load_implementation_manifest",
    "publish_implementation_manifest",
    "validate_implementation_manifest",
    "verify_implementation_manifest",
]

IMPLEMENTATION_MANIFEST_SCHEMA_VERSION = 1
IMPLEMENTATION_SCOPES: tuple[dict[str, object], ...] = (
    {"pattern": "src/safetta_mri/*.py", "recursive": False},
    {"pattern": "scripts/*.py", "recursive": False},
    {"pattern": "schemas/*.json", "recursive": False},
    {"pattern": "configs/*.yaml", "recursive": False},
    {"pattern": "pyproject.toml", "recursive": False},
    {"pattern": "uv.lock", "recursive": False},
)

_MANIFEST_FIELDS = {
    "schema_version",
    "purpose",
    "hash_algorithm",
    "canonicalization",
    "covered_scopes",
    "files",
    "manifest_sha256",
}
_FILE_FIELDS = {"relative_path", "size_bytes", "artifact_sha256"}
_SHA256_LENGTH = 64
_DIRECT_SCOPES = (
    (PurePosixPath("src/safetta_mri"), ".py"),
    (PurePosixPath("scripts"), ".py"),
    (PurePosixPath("schemas"), ".json"),
    (PurePosixPath("configs"), ".yaml"),
)
_ROOT_FILES = (PurePosixPath("pyproject.toml"), PurePosixPath("uv.lock"))


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == _SHA256_LENGTH
        and all(character in "0123456789abcdef" for character in value)
    )


def _exact_fields(value: object, expected: set[str], label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a string-keyed mapping")
    missing = sorted(expected - set(value))
    extra = sorted(set(value) - expected)
    if missing or extra:
        raise ValueError(f"{label} fields differ from schema v1; missing={missing}, extra={extra}")
    return value


def _supported_relative_path(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("relative_path must be a non-empty string")
    if "\\" in value:
        raise ValueError("relative_path must use canonical POSIX separators")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or value != path.as_posix()
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError("relative_path must be a normalized project-relative POSIX path")
    if path in _ROOT_FILES:
        return value
    if not any(
        path.parent == directory and path.suffix == suffix for directory, suffix in _DIRECT_SCOPES
    ):
        raise ValueError("relative_path lies outside the schema-v1 implementation scopes")
    return value


def _validated_scopes(value: object) -> list[dict[str, object]]:
    expected = [dict(scope) for scope in IMPLEMENTATION_SCOPES]
    if not isinstance(value, list) or value != expected:
        raise ValueError("covered_scopes must exactly equal the ordered schema-v1 scope set")
    for index, scope in enumerate(value):
        _exact_fields(scope, {"pattern", "recursive"}, f"covered_scopes[{index}]")
        if scope["recursive"] is not False:
            raise ValueError("schema-v1 implementation scopes are direct and non-recursive")
    return expected


def validate_implementation_manifest(manifest: Mapping[str, object]) -> dict[str, object]:
    """Validate schema v1 and its internal canonical digest.

    This operation intentionally does not touch the filesystem.  Call
    :func:`verify_implementation_manifest` to prove that a manifest still matches a
    particular project tree.
    """

    root = _exact_fields(manifest, _MANIFEST_FIELDS, "implementation manifest")
    if root.get("schema_version") != IMPLEMENTATION_MANIFEST_SCHEMA_VERSION:
        raise ValueError("implementation manifest schema_version must equal 1")
    if root.get("purpose") != "formal_implementation_snapshot_v1":
        raise ValueError("implementation manifest purpose is unsupported")
    if root.get("hash_algorithm") != "sha256":
        raise ValueError("implementation manifest hash_algorithm must equal sha256")
    if root.get("canonicalization") != "safetta-canonical-json-v1":
        raise ValueError("implementation manifest canonicalization is unsupported")
    scopes = _validated_scopes(root.get("covered_scopes"))

    raw_files = root.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ValueError("implementation manifest files must be a non-empty list")
    files: list[dict[str, object]] = []
    previous = ""
    for index, raw_record in enumerate(raw_files):
        record = _exact_fields(raw_record, _FILE_FIELDS, f"files[{index}]")
        relative_path = _supported_relative_path(record.get("relative_path"))
        if relative_path <= previous:
            raise ValueError("implementation manifest files must be unique and sorted by path")
        previous = relative_path
        size = record.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError("size_bytes must be a non-negative integer")
        digest = record.get("artifact_sha256")
        if not _is_sha256(digest):
            raise ValueError("artifact_sha256 must be a lowercase SHA-256 digest")
        files.append(
            {
                "relative_path": relative_path,
                "size_bytes": size,
                "artifact_sha256": digest,
            }
        )
    recorded_paths = {str(record["relative_path"]) for record in files}
    required_root_paths = {path.as_posix() for path in _ROOT_FILES}
    if not required_root_paths.issubset(recorded_paths):
        missing = sorted(required_root_paths - recorded_paths)
        raise ValueError(f"implementation manifest is missing required root files: {missing}")

    manifest_digest = root.get("manifest_sha256")
    if not _is_sha256(manifest_digest):
        raise ValueError("manifest_sha256 must be a lowercase SHA-256 digest")
    payload: dict[str, object] = {
        "schema_version": IMPLEMENTATION_MANIFEST_SCHEMA_VERSION,
        "purpose": "formal_implementation_snapshot_v1",
        "hash_algorithm": "sha256",
        "canonicalization": "safetta-canonical-json-v1",
        "covered_scopes": scopes,
        "files": files,
    }
    if canonical_config_hash(payload) != manifest_digest:
        raise ValueError("implementation manifest internal canonical digest is invalid")
    return {**payload, "manifest_sha256": manifest_digest}


def _root(project_root: Path | str) -> Path:
    raw = Path(project_root)
    if raw.is_symlink():
        raise ValueError("project_root must not be a symlink")
    root = raw.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    return root


def _candidate_relative(candidate: Path, root: Path) -> str:
    if candidate.is_symlink():
        raise ValueError("covered implementation files must not be symlinks")
    try:
        resolved = candidate.resolve(strict=True)
        relative = resolved.relative_to(root)
    except (FileNotFoundError, ValueError) as exc:
        raise ValueError("covered implementation file escapes project_root") from exc
    if resolved != candidate.absolute():
        # The file itself was already checked.  This closes traversal through a
        # symlinked parent directory without serializing the private absolute path.
        raise ValueError("covered implementation paths must not traverse symlinked directories")
    relative_path = relative.as_posix()
    _supported_relative_path(relative_path)
    return relative_path


def _discover(root: Path) -> dict[str, Path]:
    candidates: dict[str, Path] = {}
    for directory, suffix in _DIRECT_SCOPES:
        scope_directory = root.joinpath(*directory.parts)
        if scope_directory.is_symlink():
            raise ValueError("covered implementation directories must not be symlinks")
        if not scope_directory.is_dir():
            raise ValueError("a required implementation scope directory is missing")
        for candidate in scope_directory.glob(f"*{suffix}"):
            if candidate.is_symlink() or not candidate.is_file():
                raise ValueError("covered implementation entries must be regular non-symlink files")
            relative = _candidate_relative(candidate, root)
            if relative in candidates:  # pragma: no cover - impossible without filesystem aliasing
                raise ValueError("duplicate covered implementation path")
            candidates[relative] = candidate
    for relative_path in _ROOT_FILES:
        candidate = root.joinpath(*relative_path.parts)
        if candidate.is_symlink() or not candidate.is_file():
            raise ValueError("a required root implementation file is missing or not regular")
        relative = _candidate_relative(candidate, root)
        candidates[relative] = candidate
    return dict(sorted(candidates.items()))


def _hash_regular_file(path: Path) -> tuple[int, str]:
    if path.is_symlink():
        raise ValueError("covered implementation files must not be symlinks")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("covered implementation entries must be regular files")
        digest = hashlib.sha256()
        size = 0
        while chunk := os.read(descriptor, 1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
        after = os.fstat(descriptor)
        identity_before = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        if identity_before != identity_after or size != after.st_size:
            raise ValueError("covered implementation file changed while it was hashed")
    finally:
        os.close(descriptor)
    if path.is_symlink() or not path.is_file():
        raise ValueError("covered implementation file was replaced while it was hashed")
    return size, digest.hexdigest()


def _scan(project_root: Path | str) -> list[dict[str, object]]:
    root = _root(project_root)

    def one_pass() -> list[dict[str, object]]:
        discovered = _discover(root)
        return [
            {
                "relative_path": relative,
                "size_bytes": size,
                "artifact_sha256": digest,
            }
            for relative, path in discovered.items()
            for size, digest in [_hash_regular_file(path)]
        ]

    first = one_pass()
    second = one_pass()
    if first != second:
        raise ValueError("implementation scope changed during manifest scan")
    return first


def build_implementation_manifest(project_root: Path | str) -> dict[str, object]:
    """Build a deterministic schema-v1 manifest from the complete live scope."""

    payload: dict[str, object] = {
        "schema_version": IMPLEMENTATION_MANIFEST_SCHEMA_VERSION,
        "purpose": "formal_implementation_snapshot_v1",
        "hash_algorithm": "sha256",
        "canonicalization": "safetta-canonical-json-v1",
        "covered_scopes": [dict(scope) for scope in IMPLEMENTATION_SCOPES],
        "files": _scan(project_root),
    }
    manifest = {**payload, "manifest_sha256": canonical_config_hash(payload)}
    return validate_implementation_manifest(manifest)


def verify_implementation_manifest(
    manifest: Mapping[str, object], *, project_root: Path | str
) -> dict[str, object]:
    """Validate and compare a manifest with a fresh exact-byte project scan."""

    validated = validate_implementation_manifest(manifest)
    observed = _scan(project_root)
    expected = validated["files"]
    if not isinstance(expected, list):  # pragma: no cover - validator construction invariant
        raise AssertionError("validated implementation files invariant failed")
    expected_paths = {str(record["relative_path"]) for record in expected}
    observed_paths = {str(record["relative_path"]) for record in observed}
    missing = sorted(expected_paths - observed_paths)
    extra = sorted(observed_paths - expected_paths)
    if missing or extra:
        raise ValueError(
            f"live implementation file set differs from manifest; missing={missing}, extra={extra}"
        )
    if expected != observed:
        changed = [
            str(expected_record["relative_path"])
            for expected_record, observed_record in zip(expected, observed, strict=True)
            if expected_record != observed_record
        ]
        raise ValueError(f"live implementation bytes differ from manifest: changed={changed}")
    return validated


def implementation_manifest_bytes(manifest: Mapping[str, object]) -> bytes:
    """Return the canonical UTF-8 artifact bytes for a validated manifest."""

    return canonical_config_bytes(validate_implementation_manifest(manifest)) + b"\n"


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number is forbidden: {value}")


def load_implementation_manifest(path: Path | str) -> dict[str, object]:
    """Strictly load and validate one implementation manifest artifact."""

    manifest_path = Path(path)
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("implementation manifest must be a regular non-symlink file")
    try:
        parsed = json.loads(
            manifest_path.read_bytes(),
            object_pairs_hook=_unique_pairs,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("implementation manifest is not valid UTF-8 JSON") from exc
    if not isinstance(parsed, Mapping):
        raise ValueError("implementation manifest root must be a mapping")
    return validate_implementation_manifest(parsed)


def _lexists(path: Path) -> bool:
    return os.path.lexists(os.fspath(path))


def _output_path(project_root: Path | str, output_path: Path | str) -> Path:
    root = _root(project_root)
    raw = Path(output_path)
    candidate = raw if raw.is_absolute() else root / raw
    preview_parent = candidate.parent.resolve(strict=False)
    try:
        preview_parent.relative_to(root)
    except ValueError as exc:
        raise ValueError("implementation manifest output must remain under project_root") from exc
    candidate.parent.mkdir(parents=True, exist_ok=True)
    if candidate.parent.is_symlink():
        raise ValueError("implementation manifest output parent must not be a symlink")
    parent = candidate.parent.resolve(strict=True)
    try:
        parent.relative_to(root)
    except ValueError as exc:
        raise ValueError("implementation manifest output must remain under project_root") from exc
    target = parent / candidate.name
    try:
        relative = target.relative_to(root).as_posix()
    except ValueError as exc:  # pragma: no cover - implied by parent check
        raise ValueError("implementation manifest output escapes project_root") from exc
    try:
        _supported_relative_path(relative)
    except ValueError:
        pass
    else:
        raise ValueError("implementation manifest output must not lie inside its covered scopes")
    if target.suffix.lower() != ".json":
        raise ValueError("implementation manifest output must use a .json filename")
    return target


def _write_exclusive_temp(parent: Path, payload: bytes) -> Path:
    temp = parent / f".safetta-implementation-{uuid.uuid4().hex}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    descriptor = os.open(temp, flags, 0o600)
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("implementation manifest temporary write made no progress")
            view = view[written:]
        os.fsync(descriptor)
    except BaseException:
        os.close(descriptor)
        if _lexists(temp):
            temp.unlink()
        raise
    else:
        os.close(descriptor)
    return temp


def publish_implementation_manifest(
    manifest: Mapping[str, object], *, project_root: Path | str, output_path: Path | str
) -> str:
    """Atomically and exclusively publish canonical manifest bytes.

    A fully fsynced ``O_EXCL`` temporary file is hard-linked to the final name, so
    readers can observe only complete bytes and an existing artifact is never
    overwritten.  A failed publication is rolled back.
    """

    validated = verify_implementation_manifest(manifest, project_root=project_root)
    payload = implementation_manifest_bytes(validated)
    target = _output_path(project_root, output_path)
    if _lexists(target):
        raise FileExistsError("refusing to overwrite an existing implementation manifest")
    temp = _write_exclusive_temp(target.parent, payload)
    published = False
    try:
        os.link(temp, target)
        published = True
        if target.read_bytes() != payload:
            raise OSError("published implementation manifest failed exact-byte verification")
    except BaseException:
        if published:
            try:
                if _lexists(target) and os.path.samefile(target, temp):
                    target.unlink()
            except OSError:
                pass
        raise
    finally:
        if _lexists(temp):
            temp.unlink()
    return hashlib.sha256(payload).hexdigest()


def create_implementation_manifest(
    *, project_root: Path | str, output_path: Path | str
) -> dict[str, object]:
    """Build, publish, reload, and live-verify one implementation manifest."""

    manifest = build_implementation_manifest(project_root)
    artifact_sha256 = publish_implementation_manifest(
        manifest, project_root=project_root, output_path=output_path
    )
    target = _output_path(project_root, output_path)
    reloaded = load_implementation_manifest(target)
    verify_implementation_manifest(reloaded, project_root=project_root)
    return {
        "artifact_type": "implementation_manifest_summary_v1",
        "schema_version": IMPLEMENTATION_MANIFEST_SCHEMA_VERSION,
        "file_count": len(reloaded["files"]),
        "manifest_sha256": reloaded["manifest_sha256"],
        "manifest_artifact_sha256": artifact_sha256,
        "paths_emitted": False,
    }
