"""Tests for audited fastMRI data access and group-disjoint splitting."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from safetta_mri.data import (
    assign_group_disjoint_splits,
    inspect_fastmri_volume,
    load_fastmri_kspace_slice,
    pseudonymize_identifier,
)
from safetta_mri.fastmri import FastMRIVolumeReader

SALT = "local-test-salt-with-more-than-16-bytes"


def _write_volume(path: Path) -> np.ndarray:
    rng = np.random.default_rng(4)
    real = rng.normal(size=(5, 3, 16, 20))
    imaginary = rng.normal(size=(5, 3, 16, 20))
    kspace = (real + 1j * imaginary).astype(np.complex64)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("kspace", data=kspace)
        handle.create_dataset("reconstruction_rss", data=np.ones((5, 12, 12), np.float32))
        handle.attrs["acquisition"] = "CORPD_FBK"
    return kspace


def test_inspection_returns_structure_without_raw_filename(tmp_path: Path) -> None:
    path = tmp_path / "file1000001.h5"
    _write_volume(path)

    metadata = inspect_fastmri_volume(path, data_root=tmp_path, id_salt=SALT)
    reader = FastMRIVolumeReader(path, data_root=tmp_path, id_salt=SALT)

    assert metadata.number_of_slices == 5
    assert metadata.number_of_coils == 3
    assert (metadata.encoding_height, metadata.encoding_width) == (16, 20)
    assert metadata.reconstruction_shape == (5, 12, 12)
    assert metadata.acquisition == "CORPD_FBK"
    assert metadata.grouping_unit == "acquisition_volume"
    assert metadata.patient_disjointness_verified is False
    assert metadata.pseudonymous_volume_id == reader.metadata.volume_id
    assert "file1000001" not in str(metadata.to_dict())


def test_slice_loader_returns_owned_complex_tensor(tmp_path: Path) -> None:
    path = tmp_path / "volume.h5"
    expected = _write_volume(path)

    loaded = load_fastmri_kspace_slice(path, 2)

    assert loaded.dtype == torch.complex64
    torch.testing.assert_close(loaded, torch.from_numpy(expected[2]))
    loaded[0, 0, 0] = 0
    reread = load_fastmri_kspace_slice(path, 2)
    assert reread[0, 0, 0] != 0


def test_invalid_hdf5_structure_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "invalid.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("kspace", data=np.ones((2, 8, 8), np.complex64))

    with pytest.raises(ValueError, match="slices, coils"):
        inspect_fastmri_volume(path, data_root=tmp_path, id_salt=SALT)


def test_pseudonym_requires_secret_length_and_is_deterministic() -> None:
    first = pseudonymize_identifier("file1000001.h5", salt=SALT)
    assert first == pseudonymize_identifier("file1000001.h5", salt=SALT)
    assert first != pseudonymize_identifier("file1000002.h5", salt=SALT)
    with pytest.raises(ValueError, match="16 bytes"):
        pseudonymize_identifier("file1000001.h5", salt="short")


def test_group_split_is_deterministic_disjoint_and_exhaustive() -> None:
    groups = [f"group-{index:03d}" for index in range(20)]
    ratios = {"source_train": 0.6, "tta_dev": 0.2, "sealed_test": 0.2}

    first = assign_group_disjoint_splits(groups, ratios=ratios, seed="protocol-v1")
    second = assign_group_disjoint_splits(groups, ratios=ratios, seed="protocol-v1")

    assert first == second
    assert set(first) == set(groups)
    assert list(first.values()).count("source_train") == 12
    assert list(first.values()).count("tta_dev") == 4
    assert list(first.values()).count("sealed_test") == 4
    assert first != assign_group_disjoint_splits(groups, ratios=ratios, seed="protocol-v2")


def test_group_split_rejects_duplicates_and_invalid_ratios() -> None:
    with pytest.raises(ValueError, match="unique"):
        assign_group_disjoint_splits(
            ["same", "same"], ratios={"train": 0.8, "test": 0.2}, seed="v1"
        )
    with pytest.raises(ValueError, match="sum to one"):
        assign_group_disjoint_splits(["a", "b"], ratios={"train": 0.9, "test": 0.2}, seed="v1")
