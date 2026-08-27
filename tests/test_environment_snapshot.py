from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

import safetta_mri.environment as environment
from safetta_mri.environment import (
    ENVIRONMENT_PURPOSE,
    EnvironmentDriftError,
    build_environment_snapshot,
    load_environment_snapshot,
    publish_environment_snapshot,
    recapture_and_compare_environment_snapshot,
    render_environment_snapshot,
    validate_environment_snapshot,
)
from safetta_mri.provenance import canonical_config_hash, hash_artifact, load_config_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _live_record(*, release: str = "test-release") -> dict[str, object]:
    return {
        "python": {
            "implementation": "CPython",
            "version": "3.12.9",
            "cache_tag": "cpython-312",
            "byte_order": "little",
            "debug_build": False,
        },
        "platform": {"system": "TestOS", "release": release, "machine": "test64"},
        "torch": {
            "version": "2.9.1+cu128",
            "distribution_version": "2.9.1",
            "git_version": "a" * 40,
            "debug_build": False,
        },
        "cuda": {
            "available": True,
            "compiled_version": "12.8",
            "cudnn_available": True,
            "cudnn_version": 91002,
            "device_count": 1,
        },
        "gpus": [
            {
                "index": 0,
                "name": "Test GPU",
                "compute_capability_major": 9,
                "compute_capability_minor": 0,
                "total_memory_bytes": 1024,
                "multi_processor_count": 8,
            }
        ],
        "packages": [
            {"name": "safetta-mri", "version": "0.1.0"},
            {"name": "torch", "version": "2.9.1"},
        ],
    }


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    uv_lock = tmp_path / "uv.lock"
    implementation = tmp_path / "implementation.json"
    protocol = tmp_path / "protocol.yaml"
    uv_lock.write_bytes(b"version = 1\n")
    implementation.write_bytes(b'{"schema_version":1,"purpose":"fixture"}\n')
    protocol.write_text("schema_version: 1\nmodel:\n  cascades: 4\n", encoding="utf-8")
    return uv_lock, implementation, protocol


def _snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    uv_lock, implementation, protocol = _inputs(tmp_path)
    monkeypatch.setattr(environment, "collect_live_environment", _live_record)
    return build_environment_snapshot(
        uv_lock_path=uv_lock,
        implementation_manifest_path=implementation,
        protocol_config_path=protocol,
        captured_at=datetime(2026, 8, 18, 1, 2, 3, 456789, tzinfo=UTC),
    )


def test_builder_binds_exact_artifacts_semantic_config_and_stable_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uv_lock, implementation, protocol = _inputs(tmp_path)
    monkeypatch.setattr(environment, "collect_live_environment", _live_record)

    snapshot = build_environment_snapshot(
        uv_lock_path=uv_lock,
        implementation_manifest_path=implementation,
        protocol_config_path=protocol,
        captured_at=datetime(2026, 8, 18, 1, 2, 3, 456789, tzinfo=UTC),
    )

    assert snapshot["schema_version"] == 2
    assert snapshot["purpose"] == ENVIRONMENT_PURPOSE
    assert snapshot["captured_at_utc"] == "2026-08-18T01:02:03.456789Z"
    assert snapshot["bindings"] == {
        "uv_lock_artifact_sha256": hash_artifact(uv_lock),
        "implementation_manifest_artifact_sha256": hash_artifact(implementation),
        "protocol_config_canonical_sha256": canonical_config_hash(load_config_file(protocol)),
    }
    assert snapshot["python"] == _live_record()["python"]
    assert snapshot["platform"] == _live_record()["platform"]
    assert snapshot["torch"] == _live_record()["torch"]
    assert snapshot["cuda"] == _live_record()["cuda"]
    assert snapshot["gpus"] == _live_record()["gpus"]
    assert snapshot["packages"] == _live_record()["packages"]
    serialized = render_environment_snapshot(snapshot)
    assert str(tmp_path).encode() not in serialized
    assert b"uv.lock" not in serialized


def test_builder_requires_exact_uv_lock_name_and_aware_timestamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uv_lock, implementation, protocol = _inputs(tmp_path)
    renamed = tmp_path / "other.lock"
    renamed.write_bytes(uv_lock.read_bytes())
    monkeypatch.setattr(environment, "collect_live_environment", _live_record)

    with pytest.raises(ValueError, match=r"named uv\.lock"):
        build_environment_snapshot(
            uv_lock_path=renamed,
            implementation_manifest_path=implementation,
            protocol_config_path=protocol,
        )
    with pytest.raises(ValueError, match="timezone-aware"):
        build_environment_snapshot(
            uv_lock_path=uv_lock,
            implementation_manifest_path=implementation,
            protocol_config_path=protocol,
            captured_at=datetime(2026, 8, 18),
        )


@pytest.mark.parametrize(
    "mutation",
    [
        lambda value: value.update({"unexpected": "field"}),
        lambda value: value.pop("platform"),
        lambda value: value["platform"].update({"release": "C:\\private\\host"}),
        lambda value: value["cuda"].update({"device_count": 2}),
        lambda value: value["gpus"][0].update({"total_memory_bytes": float("nan")}),
        lambda value: value["packages"].reverse(),
        lambda value: value["packages"][0].update({"version": "..\\private"}),
        lambda value: value.update({"captured_at_utc": "2026-08-18T01:02:03+00:00"}),
    ],
)
def test_validator_rejects_field_drift_nonfinite_and_path_leaks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: object,
) -> None:
    snapshot = copy.deepcopy(_snapshot(tmp_path, monkeypatch))
    mutation(snapshot)
    with pytest.raises((TypeError, ValueError)):
        validate_environment_snapshot(snapshot)


def test_validator_rejects_torch_package_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _snapshot(tmp_path, monkeypatch)
    snapshot["packages"][1]["version"] = "different"
    with pytest.raises(ValueError, match="same torch distribution version"):
        validate_environment_snapshot(snapshot)


def test_validator_allows_local_build_tag_but_rejects_public_runtime_version_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _snapshot(tmp_path, monkeypatch)
    assert validate_environment_snapshot(snapshot)["torch"]["version"] == "2.9.1+cu128"
    snapshot["torch"]["version"] = "2.10.0+cu128"
    with pytest.raises(ValueError, match="same public base"):
        validate_environment_snapshot(snapshot)


def test_live_recapture_ignores_only_timestamp_and_rejects_runtime_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uv_lock, implementation, protocol = _inputs(tmp_path)
    monkeypatch.setattr(environment, "collect_live_environment", _live_record)
    snapshot = build_environment_snapshot(
        uv_lock_path=uv_lock,
        implementation_manifest_path=implementation,
        protocol_config_path=protocol,
        captured_at=datetime(2020, 1, 1, tzinfo=UTC),
    )

    observed = recapture_and_compare_environment_snapshot(
        snapshot,
        uv_lock_path=uv_lock,
        implementation_manifest_path=implementation,
        protocol_config_path=protocol,
    )
    assert observed["captured_at_utc"] != snapshot["captured_at_utc"]

    monkeypatch.setattr(
        environment, "collect_live_environment", lambda: _live_record(release="drifted-release")
    )
    with pytest.raises(EnvironmentDriftError, match=r"\$\.platform\.release"):
        recapture_and_compare_environment_snapshot(
            snapshot,
            uv_lock_path=uv_lock,
            implementation_manifest_path=implementation,
            protocol_config_path=protocol,
        )


def test_live_recapture_rejects_bound_artifact_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uv_lock, implementation, protocol = _inputs(tmp_path)
    monkeypatch.setattr(environment, "collect_live_environment", _live_record)
    snapshot = build_environment_snapshot(
        uv_lock_path=uv_lock,
        implementation_manifest_path=implementation,
        protocol_config_path=protocol,
    )
    uv_lock.write_bytes(b"version = 2\n")

    with pytest.raises(EnvironmentDriftError, match="uv_lock_artifact_sha256"):
        recapture_and_compare_environment_snapshot(
            snapshot,
            uv_lock_path=uv_lock,
            implementation_manifest_path=implementation,
            protocol_config_path=protocol,
        )


def test_exclusive_atomic_publish_roundtrip_and_no_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _snapshot(tmp_path, monkeypatch)
    output = tmp_path / "nested" / "environment.json"
    digest = publish_environment_snapshot(snapshot, output)

    assert digest == hashlib.sha256(output.read_bytes()).hexdigest()
    assert load_environment_snapshot(output) == snapshot
    original = output.read_bytes()
    with pytest.raises(FileExistsError, match="overwrite"):
        publish_environment_snapshot(snapshot, output)
    assert output.read_bytes() == original
    assert not list(output.parent.glob(".safetta-environment-*.tmp"))


def test_publish_rolls_back_target_and_temp_if_link_raises_after_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _snapshot(tmp_path, monkeypatch)
    output = tmp_path / "environment.json"
    real_link = os.link

    def link_then_raise(source: Path, target: Path) -> None:
        real_link(source, target)
        raise OSError("injected publication failure")

    monkeypatch.setattr(environment.os, "link", link_then_raise)
    with pytest.raises(OSError, match="injected"):
        publish_environment_snapshot(snapshot, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".safetta-environment-*.tmp"))


def test_publish_rolls_back_on_exact_byte_verification_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _snapshot(tmp_path, monkeypatch)
    output = tmp_path / "environment.json"
    monkeypatch.setattr(environment, "hash_artifact", lambda _path: "0" * 64)
    with pytest.raises(OSError, match="exact-byte"):
        publish_environment_snapshot(snapshot, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".safetta-environment-*.tmp"))


def test_cli_capture_and_verify_emit_path_free_json(
    tmp_path: Path,
) -> None:
    uv_lock, implementation, protocol = _inputs(tmp_path)
    output = tmp_path / "private-output-name.json"
    common = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "capture_environment.py"),
        "--uv-lock",
        str(uv_lock),
        "--implementation-manifest",
        str(implementation),
        "--protocol-config",
        str(protocol),
    ]
    captured = subprocess.run(
        [*common, "--output", str(output)],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    record = json.loads(captured.stdout)
    assert record["status"] == "environment_snapshot_created"
    assert record["schema_version"] == 2
    assert record["raw_paths_emitted"] is False
    assert str(tmp_path) not in captured.stdout
    assert output.name not in captured.stdout
    assert record["environment_artifact_sha256"] == hash_artifact(output)

    verified = subprocess.run(
        [*common, "--verify-snapshot", str(output)],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    verify_record = json.loads(verified.stdout)
    assert verify_record["status"] == "environment_snapshot_matches_live"
    assert verify_record["environment_artifact_sha256"] == hash_artifact(output)
    assert str(tmp_path) not in verified.stdout


def test_json_schema_declares_the_same_closed_v2_contract() -> None:
    schema_path = PROJECT_ROOT / "schemas" / "environment_snapshot.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["additionalProperties"] is False
    assert schema["properties"]["schema_version"] == {"const": 2}
    assert schema["properties"]["purpose"] == {"const": ENVIRONMENT_PURPOSE}
    assert set(schema["required"]) == {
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
    }
