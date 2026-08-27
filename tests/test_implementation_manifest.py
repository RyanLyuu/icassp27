from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from safetta_mri.implementation import (
    IMPLEMENTATION_SCOPES,
    build_implementation_manifest,
    implementation_manifest_bytes,
    load_implementation_manifest,
    publish_implementation_manifest,
    validate_implementation_manifest,
    verify_implementation_manifest,
)
from safetta_mri.provenance import canonical_config_hash

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = PROJECT_ROOT / "scripts" / "build_implementation_manifest.py"
SCHEMA_PATH = PROJECT_ROOT / "schemas" / "implementation_manifest.schema.json"


def _write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    files = {
        "src/safetta_mri/__init__.py": b"\n",
        "src/safetta_mri/model.py": b"MODEL = 1\n",
        "scripts/run.py": b"print('run')\n",
        "schemas/input.json": b"{}\n",
        "configs/protocol.yaml": b"schema_version: 1\n",
        "pyproject.toml": b"[project]\nname='test'\n",
        "uv.lock": b"version = 1\n",
    }
    for relative, payload in files.items():
        _write(root / relative, payload)
    _write(root / "src/safetta_mri/nested/ignored.py", b"IGNORED = True\n")
    _write(root / "scripts/__pycache__/ignored.py", b"IGNORED = True\n")
    _write(root / "configs/ignored.yml", b"ignored: true\n")
    _write(root / "tests/not-covered.py", b"IGNORED = True\n")
    return root


def _resign(manifest: dict[str, object]) -> None:
    payload = dict(manifest)
    payload.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = canonical_config_hash(payload)


def test_build_covers_exact_direct_scope_with_exact_bytes(tmp_path: Path) -> None:
    root = _project(tmp_path)
    manifest = build_implementation_manifest(root)
    assert manifest["covered_scopes"] == [dict(scope) for scope in IMPLEMENTATION_SCOPES]
    records = manifest["files"]
    assert isinstance(records, list)
    expected_paths = [
        "configs/protocol.yaml",
        "pyproject.toml",
        "schemas/input.json",
        "scripts/run.py",
        "src/safetta_mri/__init__.py",
        "src/safetta_mri/model.py",
        "uv.lock",
    ]
    assert [record["relative_path"] for record in records] == expected_paths
    for record in records:
        path = root / str(record["relative_path"])
        payload = path.read_bytes()
        assert record["size_bytes"] == len(payload)
        assert record["artifact_sha256"] == hashlib.sha256(payload).hexdigest()
    payload = dict(manifest)
    digest = payload.pop("manifest_sha256")
    assert digest == canonical_config_hash(payload)
    assert implementation_manifest_bytes(manifest).endswith(b"\n")


def test_validator_rejects_extra_fields_paths_order_and_bad_digest(tmp_path: Path) -> None:
    manifest = build_implementation_manifest(_project(tmp_path))

    extra = copy.deepcopy(manifest)
    extra["unsupported"] = True
    with pytest.raises(ValueError, match=r"extra=.*unsupported"):
        validate_implementation_manifest(extra)

    escaped = copy.deepcopy(manifest)
    files = escaped["files"]
    assert isinstance(files, list)
    files[0]["relative_path"] = "../escape.yaml"
    _resign(escaped)
    with pytest.raises(ValueError, match="normalized project-relative"):
        validate_implementation_manifest(escaped)

    reordered = copy.deepcopy(manifest)
    reordered_files = reordered["files"]
    assert isinstance(reordered_files, list)
    reordered_files[0], reordered_files[1] = reordered_files[1], reordered_files[0]
    _resign(reordered)
    with pytest.raises(ValueError, match="unique and sorted"):
        validate_implementation_manifest(reordered)

    missing_root = copy.deepcopy(manifest)
    missing_root_files = missing_root["files"]
    assert isinstance(missing_root_files, list)
    missing_root["files"] = [
        record for record in missing_root_files if record["relative_path"] != "uv.lock"
    ]
    _resign(missing_root)
    with pytest.raises(ValueError, match="missing required root files"):
        validate_implementation_manifest(missing_root)

    bad_digest = copy.deepcopy(manifest)
    bad_digest["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="canonical digest"):
        validate_implementation_manifest(bad_digest)


def test_live_verification_rejects_changed_missing_and_extra_files(tmp_path: Path) -> None:
    changed_root = _project(tmp_path / "changed")
    changed_manifest = build_implementation_manifest(changed_root)
    (changed_root / "scripts/run.py").write_bytes(b"print('changed')\n")
    with pytest.raises(ValueError, match="live implementation bytes differ"):
        verify_implementation_manifest(changed_manifest, project_root=changed_root)

    missing_root = _project(tmp_path / "missing")
    missing_manifest = build_implementation_manifest(missing_root)
    (missing_root / "schemas/input.json").unlink()
    with pytest.raises(ValueError, match=r"missing=\['schemas/input.json'\]"):
        verify_implementation_manifest(missing_manifest, project_root=missing_root)

    extra_root = _project(tmp_path / "extra")
    extra_manifest = build_implementation_manifest(extra_root)
    _write(extra_root / "configs/extra.yaml", b"new: true\n")
    with pytest.raises(ValueError, match=r"extra=\['configs/extra.yaml'\]"):
        verify_implementation_manifest(extra_manifest, project_root=extra_root)


def test_scanner_rejects_symlinked_covered_file(tmp_path: Path) -> None:
    root = _project(tmp_path)
    link = root / "scripts/linked.py"
    try:
        link.symlink_to(root / "scripts/run.py")
    except OSError as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")
    with pytest.raises(ValueError, match="regular non-symlink"):
        build_implementation_manifest(root)


def test_publish_is_exclusive_canonical_and_reloadable(tmp_path: Path) -> None:
    root = _project(tmp_path)
    manifest = build_implementation_manifest(root)
    output = root / "evidence" / "implementation.json"
    artifact_hash = publish_implementation_manifest(manifest, project_root=root, output_path=output)
    assert artifact_hash == hashlib.sha256(output.read_bytes()).hexdigest()
    assert output.read_bytes() == implementation_manifest_bytes(manifest)
    loaded = load_implementation_manifest(output)
    assert verify_implementation_manifest(loaded, project_root=root) == manifest
    with pytest.raises(FileExistsError, match="overwrite"):
        publish_implementation_manifest(manifest, project_root=root, output_path=output)


def test_failed_atomic_publication_cleans_temp_and_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    manifest = build_implementation_manifest(root)
    output = root / "evidence" / "implementation.json"

    def fail_link(source: Path, destination: Path) -> None:
        raise OSError("simulated publication failure")

    monkeypatch.setattr("safetta_mri.implementation.os.link", fail_link)
    with pytest.raises(OSError, match="simulated publication failure"):
        publish_implementation_manifest(manifest, project_root=root, output_path=output)
    assert not output.exists()
    assert list(output.parent.glob(".safetta-implementation-*.tmp")) == []


def test_output_path_escape_is_rejected_without_creating_parent(tmp_path: Path) -> None:
    root = _project(tmp_path)
    manifest = build_implementation_manifest(root)
    outside = tmp_path / "not-created" / "implementation.json"
    with pytest.raises(ValueError, match="under project_root"):
        publish_implementation_manifest(manifest, project_root=root, output_path=outside)
    assert not outside.parent.exists()


def test_manifest_output_cannot_enter_covered_scope(tmp_path: Path) -> None:
    root = _project(tmp_path)
    manifest = build_implementation_manifest(root)
    with pytest.raises(ValueError, match="covered scopes"):
        publish_implementation_manifest(
            manifest,
            project_root=root,
            output_path=root / "schemas" / "implementation.json",
        )


def test_cli_stdout_is_path_free_and_schema_declares_exact_fields(tmp_path: Path) -> None:
    root = _project(tmp_path)
    output = root / "evidence" / "implementation.json"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(PROJECT_ROOT / "src"), environment.get("PYTHONPATH", "")])
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(CLI_PATH),
            "--project-root",
            str(root),
            "--output",
            str(output),
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(completed.stdout)
    assert summary["artifact_type"] == "implementation_manifest_summary_v1"
    assert summary["schema_version"] == 1
    assert summary["paths_emitted"] is False
    assert str(root) not in completed.stdout
    assert "src/safetta_mri" not in completed.stdout
    assert "scripts/run.py" not in completed.stdout
    assert completed.stderr == ""
    assert load_implementation_manifest(output)

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert set(schema["required"]) == set(schema["properties"])
    assert schema["properties"]["schema_version"]["const"] == 1
    assert schema["additionalProperties"] is False
