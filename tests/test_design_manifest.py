from __future__ import annotations

import copy
import hashlib
import itertools
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest

from safetta_mri.design_manifest import (
    build_formal_design_artifacts,
    inspect_test_volume_shapes,
    prepare_formal_design,
    publish_formal_design_artifacts,
)
from safetta_mri.fastmri import derive_volume_id
from safetta_mri.provenance import canonical_config_hash, load_config_file
from safetta_mri.results import _planned_grid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = PROJECT_ROOT / "configs" / "protocol.yaml"
EXPECTED_SCHEMA_PATH = PROJECT_ROOT / "schemas" / "expected_design.schema.json"
CLI_PATH = PROJECT_ROOT / "scripts" / "prepare_formal_design.py"
SALT = "formal-design-test-private-salt"


def _protocol() -> dict[str, object]:
    parsed = load_config_file(PROTOCOL_PATH)
    assert isinstance(parsed, dict)
    return copy.deepcopy(parsed)


def _write_h5(path: Path, *, slices: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("kspace", shape=(slices, 2, 8, 8), dtype=np.complex64)
        handle.create_dataset("reconstruction_rss", shape=(slices, 8, 8), dtype=np.float32)


def _split_manifest(sealed_ids: list[str]) -> dict[str, object]:
    protocol = _protocol()
    data = protocol["data"]
    identifiers = protocol["identifiers"]
    assert isinstance(data, dict)
    assert isinstance(identifiers, dict)
    payload: dict[str, object] = {
        "schema_version": 1,
        "purpose": "formal_volume_roles_v1",
        "dataset_id": data["primary_candidate"],
        "grouping_unit": "acquisition_volume",
        "volume_id_derivation": identifiers["volume_id_derivation"],
        "patient_disjoint_verified": False,
        "source_split": {
            "schema_version": 1,
            "purpose": "source_train_dev_only",
            "grouping_unit": "acquisition_volume",
            "seed": "source-split-test-v1",
            "assignments": [
                {"volume_id": "source-dev-1", "role": "dev"},
                {"volume_id": "source-train-1", "role": "train"},
            ],
        },
        "tta_development_volume_ids": ["tta-dev-1"],
        "sealed_test_volume_ids": sorted(sealed_ids),
    }
    return {**payload, "manifest_sha256": canonical_config_hash(payload)}


def _write_inputs(
    tmp_path: Path,
    *,
    relative_slices: dict[str, int],
    salt: str = SALT,
) -> tuple[Path, Path, Path, list[str]]:
    data_root = tmp_path / "private-test-root"
    for relative, slices in relative_slices.items():
        _write_h5(data_root / relative, slices=slices)
    ids = sorted(
        derive_volume_id(data_root / relative, data_root=data_root, id_salt=salt)
        for relative in relative_slices
    )
    protocol_path = tmp_path / "protocol.json"
    split_path = tmp_path / "data-split.json"
    protocol_path.write_text(json.dumps(_protocol()), encoding="utf-8")
    split_path.write_text(json.dumps(_split_manifest(ids)), encoding="utf-8")
    return protocol_path, split_path, data_root, ids


def _reject_constant(value: str) -> None:
    raise ValueError(f"forbidden JSON constant: {value}")


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _strict_json(path: Path) -> dict[str, object]:
    parsed = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_pairs,
        parse_constant=_reject_constant,
    )
    assert isinstance(parsed, dict)
    return parsed


def test_prepare_is_canonical_path_free_and_matches_strict_expected_schema(tmp_path: Path) -> None:
    protocol_path, split_path, data_root, ids = _write_inputs(
        tmp_path,
        relative_slices={
            "Patient-Jane-Doe/z-last.h5": 11,
            "Patient-Jane-Doe/a-first.hdf5": 9,
        },
    )
    output_dir = tmp_path / "evidence"
    slice_path = output_dir / "slice-roles.json"
    expected_path = output_dir / "expected-design.json"
    artifacts = prepare_formal_design(
        protocol_config_path=protocol_path,
        data_split_manifest_path=split_path,
        data_root=data_root,
        id_salt=SALT,
        slice_role_output=slice_path,
        expected_design_output=expected_path,
    )

    slice_manifest = _strict_json(slice_path)
    expected = _strict_json(expected_path)
    schema = _strict_json(EXPECTED_SCHEMA_PATH)
    assert expected["volume_ids"] == ids == sorted(ids)
    assert expected["condition_ids"] == ["C0", "C1", "C2", "C3"]
    assert expected["method_ids"] == ["B3", "B4", "B5", "P"]
    assert set(expected) == set(schema["required"]) == set(schema["properties"])
    assert expected["schema_version"] == schema["properties"]["schema_version"]["const"]
    cell_fields = set(schema["$defs"]["cell"]["required"])
    assert all(set(cell) == cell_fields for cell in expected["cells"])

    dimensions = (
        expected["volume_ids"],
        expected["condition_ids"],
        expected["mask_seeds"],
        expected["training_seeds"],
        expected["method_ids"],
    )
    expected_keys = list(itertools.product(*dimensions))
    actual_keys = [
        (
            cell["volume_id"],
            cell["condition_id"],
            cell["mask_seed"],
            cell["training_seed"],
            cell["method"],
        )
        for cell in expected["cells"]
    ]
    assert actual_keys == expected_keys
    assert len(actual_keys) == 2 * 4 * 2 * 3 * 4

    slice_digest = hashlib.sha256(slice_path.read_bytes()).hexdigest()
    expected_digest = hashlib.sha256(expected_path.read_bytes()).hexdigest()
    assert expected["slice_role_manifest_sha256"] == slice_digest
    assert artifacts.slice_role_artifact_sha256 == slice_digest
    assert artifacts.expected_design_artifact_sha256 == expected_digest
    payload = dict(slice_manifest)
    internal_hash = payload.pop("manifest_sha256")
    assert internal_hash == canonical_config_hash(payload)
    design_id, cells = _planned_grid(expected, artifact_sha256=expected_digest)
    assert design_id == "safetta_mri_v1_formal_design_v3"
    assert len(cells) == len(actual_keys)

    public_bytes = slice_path.read_bytes() + expected_path.read_bytes()
    assert SALT.encode() not in public_bytes
    assert str(data_root).encode() not in public_bytes
    assert b"Patient-Jane-Doe" not in public_bytes
    assert b"z-last.h5" not in public_bytes
    assert b"a-first.hdf5" not in public_bytes


def test_short_volume_uses_all_eligible_and_preserves_full_primary_endpoint(
    tmp_path: Path,
) -> None:
    _, _, data_root, ids = _write_inputs(tmp_path, relative_slices={"short.h5": 5})
    counts = inspect_test_volume_shapes(data_root=data_root, id_salt=SALT)
    artifacts = build_formal_design_artifacts(
        protocol_config=_protocol(),
        data_split_manifest=_split_manifest(ids),
        volume_slice_counts=counts,
    )
    records = artifacts.slice_role_manifest["volumes"]
    assert isinstance(records, list)
    assert records == [
        {
            "volume_id": ids[0],
            "selector_version": "central_equispaced_position_v1",
            "n_slices": 5,
            "adaptation_indices": [0, 1, 2, 3, 4],
            "non_adaptation_indices": [],
            "primary_evaluation_indices": [0, 1, 2, 3, 4],
            "slice_role_sha256": records[0]["slice_role_sha256"],
        }
    ]


def test_shape_change_changes_slice_and_expected_design_hashes(tmp_path: Path) -> None:
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    _write_h5(first_root / "same-name.h5", slices=8)
    _write_h5(second_root / "same-name.h5", slices=9)
    first_id = derive_volume_id(first_root / "same-name.h5", data_root=first_root, id_salt=SALT)
    second_id = derive_volume_id(second_root / "same-name.h5", data_root=second_root, id_salt=SALT)
    assert first_id == second_id
    split = _split_manifest([first_id])
    first = build_formal_design_artifacts(
        protocol_config=_protocol(),
        data_split_manifest=split,
        volume_slice_counts=inspect_test_volume_shapes(data_root=first_root, id_salt=SALT),
    )
    second = build_formal_design_artifacts(
        protocol_config=_protocol(),
        data_split_manifest=split,
        volume_slice_counts=inspect_test_volume_shapes(data_root=second_root, id_salt=SALT),
    )
    assert first.slice_role_artifact_sha256 != second.slice_role_artifact_sha256
    assert first.expected_design_artifact_sha256 != second.expected_design_artifact_sha256


def test_missing_and_unexpected_test_ids_fail_closed(tmp_path: Path) -> None:
    data_root = tmp_path / "test-root"
    first = data_root / "one.h5"
    second = data_root / "two.h5"
    _write_h5(first, slices=8)
    _write_h5(second, slices=8)
    first_id = derive_volume_id(first, data_root=data_root, id_salt=SALT)
    second_id = derive_volume_id(second, data_root=data_root, id_salt=SALT)
    counts = inspect_test_volume_shapes(data_root=data_root, id_salt=SALT)

    with pytest.raises(ValueError, match="unexpected_count=1"):
        build_formal_design_artifacts(
            protocol_config=_protocol(),
            data_split_manifest=_split_manifest([first_id]),
            volume_slice_counts=counts,
        )
    with pytest.raises(ValueError, match="missing_count=1"):
        build_formal_design_artifacts(
            protocol_config=_protocol(),
            data_split_manifest=_split_manifest([first_id, second_id]),
            volume_slice_counts={first_id: counts[first_id]},
        )


def test_wrong_salt_cannot_match_sealed_test_ids(tmp_path: Path) -> None:
    _, _, data_root, good_ids = _write_inputs(tmp_path, relative_slices={"volume.h5": 8})
    wrong_counts = inspect_test_volume_shapes(
        data_root=data_root, id_salt="different-private-salt-value"
    )
    with pytest.raises(ValueError, match="missing_count=1, unexpected_count=1"):
        build_formal_design_artifacts(
            protocol_config=_protocol(),
            data_split_manifest=_split_manifest(good_ids),
            volume_slice_counts=wrong_counts,
        )


@pytest.mark.parametrize(
    "mutate, message",
    [
        (
            lambda protocol: protocol["adaptation"].__setitem__("slice_selector", "drift-v2"),
            "selector version",
        ),
        (
            lambda protocol: protocol["test_operators"].reverse(),
            "locked C0-C3",
        ),
        (
            lambda protocol: protocol["factorial_methods"][0].__setitem__("tta", True),
            "locked B3/B4/B5/P",
        ),
        (
            lambda protocol: protocol["randomness"].__setitem__(
                "evaluation_mask_seeds", [314159, 314159]
            ),
            "unique seeds",
        ),
    ],
)
def test_protocol_design_drift_fails_closed(
    tmp_path: Path,
    mutate: Callable[[dict[str, object]], None],
    message: str,
) -> None:
    _, _, data_root, ids = _write_inputs(tmp_path, relative_slices={"volume.h5": 8})
    protocol = _protocol()
    mutate(protocol)
    with pytest.raises(ValueError, match=message):
        build_formal_design_artifacts(
            protocol_config=protocol,
            data_split_manifest=_split_manifest(ids),
            volume_slice_counts=inspect_test_volume_shapes(data_root=data_root, id_salt=SALT),
        )


def test_existing_output_is_never_overwritten_and_other_output_is_not_created(
    tmp_path: Path,
) -> None:
    _, _, data_root, ids = _write_inputs(tmp_path, relative_slices={"volume.h5": 8})
    artifacts = build_formal_design_artifacts(
        protocol_config=_protocol(),
        data_split_manifest=_split_manifest(ids),
        volume_slice_counts=inspect_test_volume_shapes(data_root=data_root, id_salt=SALT),
    )
    slice_path = tmp_path / "out" / "slice.json"
    expected_path = tmp_path / "out" / "expected.json"
    expected_path.parent.mkdir()
    expected_path.write_bytes(b"do-not-overwrite")
    with pytest.raises(FileExistsError, match=r"expected\.json"):
        publish_formal_design_artifacts(
            artifacts,
            slice_role_output=slice_path,
            expected_design_output=expected_path,
        )
    assert expected_path.read_bytes() == b"do-not-overwrite"
    assert not slice_path.exists()


def test_second_publication_failure_rolls_back_first_and_temps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, data_root, ids = _write_inputs(tmp_path, relative_slices={"volume.h5": 8})
    artifacts = build_formal_design_artifacts(
        protocol_config=_protocol(),
        data_split_manifest=_split_manifest(ids),
        volume_slice_counts=inspect_test_volume_shapes(data_root=data_root, id_salt=SALT),
    )
    output_dir = tmp_path / "transaction"
    slice_path = output_dir / "slice.json"
    expected_path = output_dir / "expected.json"
    real_link = os.link
    calls = 0

    def fail_second_link(source: Path, destination: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated second publication failure")
        real_link(source, destination)

    monkeypatch.setattr("safetta_mri.design_manifest.os.link", fail_second_link)
    with pytest.raises(OSError, match="simulated second"):
        publish_formal_design_artifacts(
            artifacts,
            slice_role_output=slice_path,
            expected_design_output=expected_path,
        )
    assert not slice_path.exists()
    assert not expected_path.exists()
    assert list(output_dir.glob(".safetta-formal-design-*.tmp")) == []


def test_second_temp_creation_failure_removes_first_temp_and_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, data_root, ids = _write_inputs(tmp_path, relative_slices={"volume.h5": 8})
    artifacts = build_formal_design_artifacts(
        protocol_config=_protocol(),
        data_split_manifest=_split_manifest(ids),
        volume_slice_counts=inspect_test_volume_shapes(data_root=data_root, id_salt=SALT),
    )
    output_dir = tmp_path / "temp-transaction"
    slice_path = output_dir / "slice.json"
    expected_path = output_dir / "expected.json"
    from safetta_mri import design_manifest

    real_write = design_manifest._write_exclusive_temp
    calls = 0

    def fail_second_temp(parent: Path, payload: bytes) -> Path:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated second temporary-file failure")
        return real_write(parent, payload)

    monkeypatch.setattr(design_manifest, "_write_exclusive_temp", fail_second_temp)
    with pytest.raises(OSError, match="simulated second temporary"):
        publish_formal_design_artifacts(
            artifacts,
            slice_role_output=slice_path,
            expected_design_output=expected_path,
        )
    assert not slice_path.exists()
    assert not expected_path.exists()
    assert list(output_dir.glob(".safetta-formal-design-*.tmp")) == []


def test_metadata_inspection_never_indexes_kspace_or_target_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, data_root, ids = _write_inputs(tmp_path, relative_slices={"volume.h5": 8})
    indexed_datasets: list[str] = []

    def forbid_dataset_indexing(dataset: h5py.Dataset, key: object) -> object:
        indexed_datasets.append(dataset.name)
        raise AssertionError("formal design preparation must not read HDF5 values")

    monkeypatch.setattr(h5py.Dataset, "__getitem__", forbid_dataset_indexing)
    assert inspect_test_volume_shapes(data_root=data_root, id_salt=SALT) == {ids[0]: 8}
    assert indexed_datasets == []


def test_cli_has_no_scientific_overrides_and_prints_only_path_free_preseal_summary(
    tmp_path: Path,
) -> None:
    protocol_path, split_path, data_root, _ = _write_inputs(
        tmp_path,
        relative_slices={"private-patient-label/volume.h5": 8},
    )
    output_dir = tmp_path / "cli-output"
    slice_path = output_dir / "slice.json"
    expected_path = output_dir / "expected.json"
    environment = dict(os.environ)
    environment["SAFETTA_ID_SALT"] = SALT
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(PROJECT_ROOT / "src"), environment.get("PYTHONPATH", "")])
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(CLI_PATH),
            "--protocol-config",
            str(protocol_path),
            "--data-split-manifest",
            str(split_path),
            "--data-root",
            str(data_root),
            "--slice-role-output",
            str(slice_path),
            "--expected-design-output",
            str(expected_path),
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(completed.stdout)
    assert summary["artifact_type"] == "formal_design_preseal_summary_v1"
    assert summary["pre_seal"] is True
    assert summary["results_generated"] is False
    assert summary["result_values_accessed"] is False
    assert summary["cell_count"] == 4 * 2 * 3 * 4
    assert str(data_root) not in completed.stdout
    assert SALT not in completed.stdout
    assert "private-patient-label" not in completed.stdout
    assert completed.stderr == ""
    assert slice_path.is_file() and expected_path.is_file()


def test_outputs_must_share_directory(tmp_path: Path) -> None:
    _, _, data_root, ids = _write_inputs(tmp_path, relative_slices={"volume.h5": 8})
    artifacts = build_formal_design_artifacts(
        protocol_config=_protocol(),
        data_split_manifest=_split_manifest(ids),
        volume_slice_counts=inspect_test_volume_shapes(data_root=data_root, id_salt=SALT),
    )
    with pytest.raises(ValueError, match="share one directory"):
        publish_formal_design_artifacts(
            artifacts,
            slice_role_output=tmp_path / "one" / "slice.json",
            expected_design_output=tmp_path / "two" / "expected.json",
        )
