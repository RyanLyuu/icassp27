"""Tests for strict fastMRI source records and volume-level split isolation."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from safetta_mri.fastmri import (
    FastMRIVolumeReader,
    SourceSplitAssignment,
    SourceSplitManifest,
    build_source_split_manifest,
    center_crop_prediction,
    center_crop_reconstruction_rss,
    derive_volume_id,
    source_split_manifest_from_mapping,
)

SALT = "test-fastmri-pseudonym-salt-32-bytes"


def _write_volume(
    path: Path,
    *,
    slices: int = 3,
    coils: int = 2,
    height: int = 10,
    width: int = 12,
    target_height: int = 10,
    target_width: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(17)
    kspace = (
        rng.standard_normal((slices, coils, height, width))
        + 1j * rng.standard_normal((slices, coils, height, width))
    ).astype(np.complex64)
    target = np.arange(slices * target_height * target_width, dtype=np.float32).reshape(
        slices, target_height, target_width
    )
    with h5py.File(path, "w") as handle:
        handle.create_dataset("kspace", data=kspace)
        handle.create_dataset("reconstruction_rss", data=target)
    return kspace, target


def test_reader_returns_path_free_volume_nested_slice_and_official_target_crop(
    tmp_path: Path,
) -> None:
    raw_kspace, raw_target = _write_volume(tmp_path / "released_name.h5")
    reader = FastMRIVolumeReader(tmp_path / "released_name.h5", data_root=tmp_path, id_salt=SALT)

    metadata_json = json.dumps(reader.metadata.to_dict(), sort_keys=True)
    assert str(tmp_path) not in metadata_json
    assert "released_name" not in metadata_json
    assert reader.metadata.evaluation_target == "reconstruction_rss"
    assert reader.metadata.prepared_target_shape == (8, 8)

    sample = reader.read_slice(1)
    assert sample.volume_id == reader.metadata.volume_id
    assert sample.slice_index == 1
    assert sample.kspace.shape == (2, 10, 12)
    assert sample.reconstruction_rss.shape == (8, 8)
    torch.testing.assert_close(sample.kspace, torch.from_numpy(raw_kspace[1]))
    torch.testing.assert_close(
        sample.reconstruction_rss,
        torch.from_numpy(raw_target[1, 1:9, :]),
    )


def test_volume_identity_is_relative_root_derived_or_caller_pseudonym(tmp_path: Path) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    volume = nested / "volume.h5"
    _write_volume(volume)

    first = derive_volume_id(volume, data_root=tmp_path, id_salt=SALT)
    second = derive_volume_id(volume, data_root=tmp_path, id_salt=SALT)
    supplied = derive_volume_id(volume, data_root=tmp_path, pseudonymous_id="siteA-vol0007")

    assert first == second
    assert first.startswith("vol-") and len(first) == 68
    assert supplied == "siteA-vol0007"
    with pytest.raises(ValueError, match="id_salt"):
        derive_volume_id(volume, data_root=tmp_path)
    with pytest.raises(ValueError, match="path-free"):
        derive_volume_id(volume, data_root=tmp_path, pseudonymous_id="raw/folder/volume.h5")
    outside = tmp_path.parent / "outside-fastmri.h5"
    _write_volume(outside)
    try:
        with pytest.raises(ValueError, match="below data_root"):
            derive_volume_id(outside, data_root=tmp_path)
    finally:
        outside.unlink()


@pytest.mark.parametrize("missing", ["kspace", "reconstruction_rss"])
def test_reader_requires_both_kspace_and_reconstruction_rss(tmp_path: Path, missing: str) -> None:
    path = tmp_path / f"missing-{missing}.h5"
    with h5py.File(path, "w") as handle:
        if missing != "kspace":
            handle.create_dataset("kspace", data=np.ones((2, 1, 8, 8), np.complex64))
        if missing != "reconstruction_rss":
            handle.create_dataset("reconstruction_rss", data=np.ones((2, 8, 8), np.float32))

    with pytest.raises(ValueError, match="missing required"):
        FastMRIVolumeReader(path, data_root=tmp_path, id_salt=SALT)


def test_reader_rejects_invalid_structure_and_nonfinite_slice(tmp_path: Path) -> None:
    bad_dtype = tmp_path / "bad-dtype.h5"
    with h5py.File(bad_dtype, "w") as handle:
        handle.create_dataset("kspace", data=np.ones((2, 1, 8, 8), np.float32))
        handle.create_dataset("reconstruction_rss", data=np.ones((2, 8, 8), np.float32))
    with pytest.raises(TypeError, match="complex"):
        FastMRIVolumeReader(bad_dtype, data_root=tmp_path, id_salt=SALT)

    nonfinite = tmp_path / "nonfinite.h5"
    kspace, target = _write_volume(nonfinite)
    kspace[0, 0, 0, 0] = np.nan + 1j
    with h5py.File(nonfinite, "r+") as handle:
        handle["kspace"][:] = kspace
        handle["reconstruction_rss"][:] = target
    reader = FastMRIVolumeReader(nonfinite, data_root=tmp_path, id_salt=SALT)
    with pytest.raises(ValueError, match="NaN or Infinity"):
        reader.read_slice(0)


def test_center_crop_conventions_match_target_width_and_shape() -> None:
    target = torch.arange(10 * 8).reshape(10, 8)
    prepared = center_crop_reconstruction_rss(target)
    prediction = torch.arange(12 * 14).reshape(12, 14)
    cropped_prediction = center_crop_prediction(prediction, prepared)

    torch.testing.assert_close(prepared, target[1:9, :])
    torch.testing.assert_close(cropped_prediction, prediction[2:10, 3:11])
    with pytest.raises(ValueError, match="smaller"):
        center_crop_prediction(torch.ones(7, 8), prepared)


def test_source_split_is_deterministic_volume_disjoint_and_hash_stable() -> None:
    ids = tuple(f"vol-{index}" for index in range(10))
    first = build_source_split_manifest(ids, seed="split-seed", train_fraction=0.7)
    second = build_source_split_manifest(reversed(ids), seed="split-seed", train_fraction=0.7)

    assert first.to_dict() == second.to_dict()
    assert first.semantic_hash == second.semantic_hash
    train = set(first.volume_ids("train"))
    dev = set(first.volume_ids("dev"))
    assert train and dev
    assert train.isdisjoint(dev)
    assert train | dev == set(ids)


def test_source_manifest_rejects_cross_role_duplicates_and_test_roles() -> None:
    with pytest.raises(ValueError, match="more than once"):
        SourceSplitManifest(
            seed="seed",
            assignments=(
                SourceSplitAssignment("vol-a", "train"),
                SourceSplitAssignment("vol-a", "dev"),
            ),
        )

    mapping = {
        "schema_version": 1,
        "purpose": "source_train_dev_only",
        "grouping_unit": "acquisition_volume",
        "seed": "seed",
        "assignments": [
            {"volume_id": "vol-a", "role": "train"},
            {"volume_id": "vol-b", "role": "test"},
        ],
    }
    with pytest.raises(ValueError, match="test roles are forbidden"):
        source_split_manifest_from_mapping(mapping)

    mapping["assignments"][1]["role"] = "dev"
    mapping["sealed_test_locked"] = True
    with pytest.raises(ValueError, match="forbidden/unknown"):
        source_split_manifest_from_mapping(mapping)
