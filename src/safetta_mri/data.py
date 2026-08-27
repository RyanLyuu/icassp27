"""Audited fastMRI HDF5 access and group-disjoint manifest utilities.

The released fastMRI loader documentation states that each HDF5 file contains one MR
acquisition. This module therefore guarantees acquisition-volume/slice isolation. It does not
claim patient-disjointness unless an externally verified patient grouping key is supplied.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import Tensor

from safetta_mri.fastmri import derive_volume_id

__all__ = [
    "FastMRIVolumeMetadata",
    "assign_group_disjoint_splits",
    "inspect_fastmri_volume",
    "load_fastmri_kspace_slice",
    "pseudonymize_identifier",
]


@dataclass(frozen=True, slots=True)
class FastMRIVolumeMetadata:
    """Non-identifying structural metadata for one fastMRI acquisition file."""

    pseudonymous_volume_id: str
    number_of_slices: int
    number_of_coils: int
    encoding_height: int
    encoding_width: int
    complex_dtype: str
    acquisition: str | None
    has_reconstruction_rss: bool
    reconstruction_shape: tuple[int, ...] | None
    grouping_unit: str = "acquisition_volume"
    patient_disjointness_verified: bool = False

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible metadata record."""

        return asdict(self)


def pseudonymize_identifier(identifier: str, *, salt: str | bytes) -> str:
    """Return a stable HMAC-SHA256 pseudonym without exposing a released filename.

    The salt must be stored separately from any public manifest. This function is for stable
    experiment bookkeeping, not a claim that arbitrary identifiers have been anonymized.
    """

    if not isinstance(identifier, str) or not identifier:
        raise ValueError("identifier must be a non-empty string")
    salt_bytes = salt.encode("utf-8") if isinstance(salt, str) else salt
    if not isinstance(salt_bytes, bytes) or len(salt_bytes) < 16:
        raise ValueError("salt must contain at least 16 bytes")
    return hmac.new(salt_bytes, identifier.encode("utf-8"), hashlib.sha256).hexdigest()


def _decode_attribute(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    return str(value)


def inspect_fastmri_volume(
    path: Path | str,
    *,
    data_root: Path | str,
    id_salt: str | bytes,
) -> FastMRIVolumeMetadata:
    """Read only structure/attributes from a candidate multi-coil fastMRI HDF5 file."""

    volume_path = Path(path)
    if volume_path.suffix.lower() not in {".h5", ".hdf5"}:
        raise ValueError("fastMRI volume must use an .h5 or .hdf5 extension")
    if not volume_path.is_file():
        raise FileNotFoundError(volume_path)

    with h5py.File(volume_path, "r") as handle:
        if "kspace" not in handle:
            raise ValueError("HDF5 volume is missing required 'kspace' dataset")
        kspace = handle["kspace"]
        if not isinstance(kspace, h5py.Dataset) or kspace.ndim != 4:
            shape = tuple(kspace.shape) if isinstance(kspace, h5py.Dataset) else None
            raise ValueError(
                f"multi-coil kspace must have shape [slices, coils, height, width]; got {shape}"
            )
        if not np.issubdtype(kspace.dtype, np.complexfloating):
            raise TypeError(f"kspace must have a complex dtype; got {kspace.dtype}")
        if any(dimension <= 0 for dimension in kspace.shape):
            raise ValueError(f"kspace dimensions must be non-empty; got {tuple(kspace.shape)}")

        reconstruction_shape: tuple[int, ...] | None = None
        if "reconstruction_rss" in handle:
            reconstruction = handle["reconstruction_rss"]
            if not isinstance(reconstruction, h5py.Dataset) or reconstruction.ndim != 3:
                raise ValueError("reconstruction_rss must have shape [slices, height, width]")
            if reconstruction.shape[0] != kspace.shape[0]:
                raise ValueError("kspace and reconstruction_rss slice counts must agree")
            reconstruction_shape = tuple(int(value) for value in reconstruction.shape)

        return FastMRIVolumeMetadata(
            pseudonymous_volume_id=derive_volume_id(
                volume_path,
                data_root=data_root,
                id_salt=id_salt,
            ),
            number_of_slices=int(kspace.shape[0]),
            number_of_coils=int(kspace.shape[1]),
            encoding_height=int(kspace.shape[2]),
            encoding_width=int(kspace.shape[3]),
            complex_dtype=str(kspace.dtype),
            acquisition=_decode_attribute(handle.attrs.get("acquisition")),
            has_reconstruction_rss=reconstruction_shape is not None,
            reconstruction_shape=reconstruction_shape,
        )


def load_fastmri_kspace_slice(path: Path | str, slice_index: int) -> Tensor:
    """Load one multi-coil k-space slice into an owned complex PyTorch tensor."""

    if isinstance(slice_index, bool) or not isinstance(slice_index, int):
        raise TypeError("slice_index must be an integer")
    volume_path = Path(path)
    with h5py.File(volume_path, "r") as handle:
        if "kspace" not in handle:
            raise ValueError("HDF5 volume is missing required 'kspace' dataset")
        kspace = handle["kspace"]
        if not isinstance(kspace, h5py.Dataset) or kspace.ndim != 4:
            raise ValueError("multi-coil kspace must have shape [slices, coils, height, width]")
        if not 0 <= slice_index < kspace.shape[0]:
            raise IndexError(f"slice_index {slice_index} is outside [0, {kspace.shape[0]})")
        array = np.array(kspace[slice_index], copy=True)
    if not np.issubdtype(array.dtype, np.complexfloating):
        raise TypeError(f"kspace must have a complex dtype; got {array.dtype}")
    return torch.from_numpy(array)


def assign_group_disjoint_splits(
    group_ids: Sequence[str],
    *,
    ratios: Mapping[str, float],
    seed: str,
) -> dict[str, str]:
    """Assign complete groups to deterministic splits by salted hash ordering.

    ``group_ids`` should be verified patient IDs when available. If only acquisition-volume
    IDs are available, the result proves volume/slice isolation but not patient isolation.
    Counts use the largest-remainder rule and every group appears exactly once.
    """

    unique_groups = list(dict.fromkeys(group_ids))
    if not unique_groups or len(unique_groups) != len(group_ids):
        raise ValueError("group_ids must be non-empty and unique")
    if any(not isinstance(group, str) or not group for group in unique_groups):
        raise ValueError("group_ids must contain non-empty strings")
    if not isinstance(seed, str) or not seed:
        raise ValueError("seed must be a non-empty string")
    if not ratios:
        raise ValueError("ratios must define at least one split")

    split_names = list(ratios)
    values = np.asarray(list(ratios.values()), dtype=np.float64)
    if (
        not np.all(np.isfinite(values))
        or np.any(values <= 0.0)
        or not np.isclose(values.sum(), 1.0, rtol=0.0, atol=1e-12)
    ):
        raise ValueError("split ratios must be finite, positive, and sum to one")

    ordered = sorted(
        unique_groups,
        key=lambda group: hashlib.sha256(f"{seed}\0{group}".encode()).digest(),
    )
    ideal = values * len(ordered)
    counts = np.floor(ideal).astype(np.int64)
    remainder_order = np.argsort(-(ideal - counts), kind="stable")
    counts[remainder_order[: len(ordered) - int(counts.sum())]] += 1

    assignments: dict[str, str] = {}
    offset = 0
    for split_name, count in zip(split_names, counts, strict=True):
        for group in ordered[offset : offset + int(count)]:
            assignments[group] = split_name
        offset += int(count)
    if set(assignments) != set(unique_groups):
        raise RuntimeError("internal error: group assignment is not exhaustive")
    return assignments
