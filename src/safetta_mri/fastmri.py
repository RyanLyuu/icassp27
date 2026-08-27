"""Strict fastMRI multi-coil source-data access and split manifests.

The public sample and metadata records in this module never contain filesystem
paths.  A volume identity is either a caller-supplied, path-free pseudonym or a
SHA-256 pseudonym derived from the file's path *relative to an explicit data
root*.  Slice identity is always represented by ``(volume_id, slice_index)``;
there is no independent slice-level split key.

The fastMRI ``reconstruction_rss`` dataset is the supervised/evaluation target.
Following the official fastMRI evaluator convention, each target is centre
cropped to a square whose side is the stored target width.  Predictions are
centre cropped to that exact target shape before comparison.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import torch
from torch import Tensor

from safetta_mri.provenance import canonical_config_hash, load_config_file

__all__ = [
    "EVALUATION_TARGET",
    "FastMRISlice",
    "FastMRIVolumeMetadata",
    "FastMRIVolumeReader",
    "SourceSplitAssignment",
    "SourceSplitManifest",
    "build_source_split_manifest",
    "center_crop_prediction",
    "center_crop_reconstruction_rss",
    "derive_volume_id",
    "load_source_split_manifest",
    "source_split_manifest_from_mapping",
]

EVALUATION_TARGET = "reconstruction_rss"
SplitRole = Literal["train", "dev"]
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_SOURCE_SPLIT_SCHEMA_VERSION = 1
_SOURCE_SPLIT_PURPOSE = "source_train_dev_only"


def _safe_volume_id(value: object) -> str:
    if not isinstance(value, str) or _SAFE_ID.fullmatch(value) is None:
        raise ValueError(
            "volume_id must be a path-free pseudonymous identifier of at most 128 characters"
        )
    return value


def derive_volume_id(
    path: Path | str,
    *,
    data_root: Path | str,
    pseudonymous_id: str | None = None,
    id_salt: str | bytes | None = None,
) -> str:
    """Return a path-free volume identity without exposing the released filename.

    If ``pseudonymous_id`` is supplied, it is validated and returned unchanged.
    Otherwise, a namespaced HMAC-SHA256 digest of the normalized relative path
    is used. The private salt is mandatory, must contain at least 16 bytes, and
    must remain outside public manifests. The source file must resolve below
    ``data_root``.
    """

    root = Path(data_root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    resolved = Path(path).resolve(strict=True)
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("fastMRI volume must be located below data_root") from exc
    if not relative.parts:
        raise ValueError("fastMRI volume must name a file below data_root")
    if pseudonymous_id is not None:
        return _safe_volume_id(pseudonymous_id)
    normalized = relative.as_posix()
    salt_bytes = id_salt.encode("utf-8") if isinstance(id_salt, str) else id_salt
    if not isinstance(salt_bytes, bytes) or len(salt_bytes) < 16:
        raise ValueError("id_salt must contain at least 16 private bytes")
    digest = hmac.new(
        salt_bytes,
        f"fastmri-volume-v1\0{normalized}".encode(),
        hashlib.sha256,
    ).hexdigest()
    return f"vol-{digest}"


def _center_crop_last_two(tensor: Tensor, shape: tuple[int, int], *, name: str) -> Tensor:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.ndim < 2:
        raise ValueError(f"{name} must have at least two spatial dimensions")
    target_height, target_width = shape
    if target_height <= 0 or target_width <= 0:
        raise ValueError("crop dimensions must be positive")
    height, width = tensor.shape[-2:]
    if height < target_height or width < target_width:
        raise ValueError(
            f"{name} spatial shape {(height, width)} is smaller than crop shape {shape}"
        )
    top = (height - target_height) // 2
    left = (width - target_width) // 2
    return tensor[..., top : top + target_height, left : left + target_width]


def center_crop_reconstruction_rss(target: Tensor) -> Tensor:
    """Centre crop an official ``reconstruction_rss`` target to ``width x width``."""

    if not isinstance(target, Tensor):
        raise TypeError("target must be a torch.Tensor")
    if target.ndim < 2:
        raise ValueError("reconstruction_rss target must have at least two dimensions")
    width = int(target.shape[-1])
    return _center_crop_last_two(target, (width, width), name="reconstruction_rss target")


def center_crop_prediction(prediction: Tensor, target: Tensor) -> Tensor:
    """Centre crop a prediction to the already prepared target spatial shape."""

    if not isinstance(target, Tensor) or target.ndim < 2:
        raise ValueError("target must be a tensor with at least two spatial dimensions")
    shape = (int(target.shape[-2]), int(target.shape[-1]))
    if shape[0] != shape[1]:
        raise ValueError("target must first be square-cropped with reconstruction_rss handling")
    return _center_crop_last_two(prediction, shape, name="prediction")


@dataclass(frozen=True, slots=True)
class FastMRIVolumeMetadata:
    """Path-free structural metadata for one fastMRI acquisition volume."""

    volume_id: str
    number_of_slices: int
    number_of_coils: int
    encoding_height: int
    encoding_width: int
    stored_target_height: int
    stored_target_width: int
    prepared_target_shape: tuple[int, int]
    kspace_dtype: str
    target_dtype: str
    evaluation_target: str = EVALUATION_TARGET
    grouping_unit: str = "acquisition_volume"
    patient_disjointness_verified: bool = False

    def to_dict(self) -> dict[str, object]:
        """Return a path-free JSON-compatible record."""

        return asdict(self)


@dataclass(frozen=True, slots=True)
class FastMRISlice:
    """One source slice nested under its acquisition-volume identity."""

    volume_id: str
    slice_index: int
    kspace: Tensor
    reconstruction_rss: Tensor
    evaluation_target: str = EVALUATION_TARGET

    def __post_init__(self) -> None:
        _safe_volume_id(self.volume_id)
        if isinstance(self.slice_index, bool) or not isinstance(self.slice_index, int):
            raise TypeError("slice_index must be an integer")
        if self.slice_index < 0:
            raise ValueError("slice_index must be non-negative")
        if self.evaluation_target != EVALUATION_TARGET:
            raise ValueError(f"evaluation_target must equal {EVALUATION_TARGET!r}")


def _require_dataset(handle: h5py.File, name: str) -> h5py.Dataset:
    if name not in handle:
        raise ValueError(f"HDF5 volume is missing required {name!r} dataset")
    dataset = handle[name]
    if not isinstance(dataset, h5py.Dataset):
        raise TypeError(f"HDF5 object {name!r} must be a dataset")
    return dataset


def _validate_datasets(handle: h5py.File) -> tuple[h5py.Dataset, h5py.Dataset]:
    kspace = _require_dataset(handle, "kspace")
    target = _require_dataset(handle, EVALUATION_TARGET)
    if kspace.ndim != 4:
        raise ValueError(
            "multi-coil kspace must have shape [slices, coils, height, width]; "
            f"got {tuple(kspace.shape)}"
        )
    if not np.issubdtype(kspace.dtype, np.complexfloating):
        raise TypeError(f"kspace must have a complex dtype; got {kspace.dtype}")
    if any(int(size) <= 0 for size in kspace.shape):
        raise ValueError("kspace dimensions must all be non-empty")
    if target.ndim != 3:
        raise ValueError(
            f"reconstruction_rss must have shape [slices, height, width]; got {tuple(target.shape)}"
        )
    if not np.issubdtype(target.dtype, np.floating):
        raise TypeError(f"reconstruction_rss must have a real floating dtype; got {target.dtype}")
    if any(int(size) <= 0 for size in target.shape):
        raise ValueError("reconstruction_rss dimensions must all be non-empty")
    if int(target.shape[0]) != int(kspace.shape[0]):
        raise ValueError("kspace and reconstruction_rss slice counts must match")
    if int(target.shape[-2]) < int(target.shape[-1]):
        raise ValueError(
            "reconstruction_rss height must be at least its width for official square cropping"
        )
    return kspace, target


class FastMRIVolumeReader:
    """Validated lazy reader for one required-target fastMRI HDF5 volume.

    The reader keeps its filesystem location private for I/O.  Only
    :attr:`metadata` and :meth:`read_slice` cross the public record boundary;
    neither contains a raw or absolute path.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        data_root: Path | str,
        pseudonymous_id: str | None = None,
        id_salt: str | bytes | None = None,
    ) -> None:
        candidate = Path(path)
        if candidate.suffix.lower() not in {".h5", ".hdf5"}:
            raise ValueError("fastMRI volume must use an .h5 or .hdf5 extension")
        if candidate.is_symlink():
            raise ValueError("fastMRI volume symlinks are forbidden")
        resolved = candidate.resolve(strict=True)
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        self._location = resolved
        volume_id = derive_volume_id(
            resolved,
            data_root=data_root,
            pseudonymous_id=pseudonymous_id,
            id_salt=id_salt,
        )

        try:
            with h5py.File(resolved, "r") as handle:
                kspace, target = _validate_datasets(handle)
                target_width = int(target.shape[-1])
                self.metadata = FastMRIVolumeMetadata(
                    volume_id=volume_id,
                    number_of_slices=int(kspace.shape[0]),
                    number_of_coils=int(kspace.shape[1]),
                    encoding_height=int(kspace.shape[2]),
                    encoding_width=int(kspace.shape[3]),
                    stored_target_height=int(target.shape[1]),
                    stored_target_width=target_width,
                    prepared_target_shape=(target_width, target_width),
                    kspace_dtype=str(kspace.dtype),
                    target_dtype=str(target.dtype),
                )
        except OSError as exc:
            raise ValueError("fastMRI volume is not a readable HDF5 file") from exc

    def __len__(self) -> int:
        return self.metadata.number_of_slices

    def read_slice(self, slice_index: int) -> FastMRISlice:
        """Load one owned k-space/target pair nested within this volume."""

        if isinstance(slice_index, bool) or not isinstance(slice_index, int):
            raise TypeError("slice_index must be an integer")
        if not 0 <= slice_index < len(self):
            raise IndexError(f"slice_index {slice_index} is outside [0, {len(self)})")
        try:
            with h5py.File(self._location, "r") as handle:
                kspace_dataset, target_dataset = _validate_datasets(handle)
                kspace_array = np.array(kspace_dataset[slice_index], copy=True)
                target_array = np.array(target_dataset[slice_index], copy=True)
        except OSError as exc:
            raise ValueError("fastMRI volume became unreadable") from exc

        if not np.all(np.isfinite(kspace_array)):
            raise ValueError("kspace slice contains NaN or Infinity")
        if not np.all(np.isfinite(target_array)):
            raise ValueError("reconstruction_rss slice contains NaN or Infinity")
        if np.any(target_array < 0):
            raise ValueError("reconstruction_rss slice must be non-negative")

        kspace = torch.from_numpy(kspace_array)
        target = center_crop_reconstruction_rss(torch.from_numpy(target_array))
        return FastMRISlice(
            volume_id=self.metadata.volume_id,
            slice_index=slice_index,
            kspace=kspace,
            reconstruction_rss=target,
        )


@dataclass(frozen=True, slots=True)
class SourceSplitAssignment:
    """One acquisition-volume assignment to the source train or dev role."""

    volume_id: str
    role: SplitRole

    def __post_init__(self) -> None:
        _safe_volume_id(self.volume_id)
        if self.role not in {"train", "dev"}:
            raise ValueError("source split role must be 'train' or 'dev'; test roles are forbidden")


@dataclass(frozen=True, slots=True)
class SourceSplitManifest:
    """Path-free, volume-disjoint source train/development manifest."""

    seed: str
    assignments: tuple[SourceSplitAssignment, ...]
    schema_version: int = _SOURCE_SPLIT_SCHEMA_VERSION
    purpose: str = _SOURCE_SPLIT_PURPOSE
    grouping_unit: str = "acquisition_volume"

    def __post_init__(self) -> None:
        if not isinstance(self.seed, str) or not self.seed:
            raise ValueError("split seed must be a non-empty string")
        if self.schema_version != _SOURCE_SPLIT_SCHEMA_VERSION:
            raise ValueError(
                f"source split schema_version must equal {_SOURCE_SPLIT_SCHEMA_VERSION}"
            )
        if self.purpose != _SOURCE_SPLIT_PURPOSE:
            raise ValueError(f"source split purpose must equal {_SOURCE_SPLIT_PURPOSE!r}")
        if self.grouping_unit != "acquisition_volume":
            raise ValueError("source split grouping_unit must be 'acquisition_volume'")
        if not self.assignments:
            raise ValueError("source split assignments must not be empty")
        ids = [assignment.volume_id for assignment in self.assignments]
        if len(ids) != len(set(ids)):
            raise ValueError("a volume cannot appear more than once or across source split roles")
        roles = {assignment.role for assignment in self.assignments}
        if roles != {"train", "dev"}:
            raise ValueError("source split manifest must contain both explicit train and dev roles")

    def to_dict(self) -> dict[str, object]:
        """Return a canonical, path-free representation suitable for hashing."""

        ordered = sorted(self.assignments, key=lambda item: item.volume_id)
        return {
            "schema_version": self.schema_version,
            "purpose": self.purpose,
            "grouping_unit": self.grouping_unit,
            "seed": self.seed,
            "assignments": [asdict(assignment) for assignment in ordered],
        }

    @property
    def semantic_hash(self) -> str:
        """SHA-256 hash of the canonical manifest value."""

        return canonical_config_hash(self.to_dict())

    def volume_ids(self, role: SplitRole) -> tuple[str, ...]:
        """Return sorted volume identities for one explicit source role."""

        if role not in {"train", "dev"}:
            raise ValueError("role must be 'train' or 'dev'")
        return tuple(sorted(item.volume_id for item in self.assignments if item.role == role))


def build_source_split_manifest(
    volume_ids: Sequence[str],
    *,
    seed: str,
    train_fraction: float = 0.8,
) -> SourceSplitManifest:
    """Deterministically assign entire volumes to source train and dev roles."""

    ids = [_safe_volume_id(value) for value in volume_ids]
    if len(ids) < 2:
        raise ValueError("at least two source volumes are required for train/dev isolation")
    if len(ids) != len(set(ids)):
        raise ValueError("volume_ids must be unique")
    if not isinstance(seed, str) or not seed:
        raise ValueError("split seed must be a non-empty string")
    fraction = float(train_fraction)
    if not np.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValueError("train_fraction must be finite and lie strictly between zero and one")

    ordered = sorted(
        ids,
        key=lambda volume_id: hashlib.sha256(
            f"source-split-v1\0{seed}\0{volume_id}".encode()
        ).digest(),
    )
    train_count = min(len(ordered) - 1, max(1, int(np.floor(len(ordered) * fraction + 0.5))))
    train_ids = set(ordered[:train_count])
    assignments = tuple(
        SourceSplitAssignment(
            volume_id=volume_id, role="train" if volume_id in train_ids else "dev"
        )
        for volume_id in sorted(ids)
    )
    return SourceSplitManifest(seed=seed, assignments=assignments)


def source_split_manifest_from_mapping(value: object) -> SourceSplitManifest:
    """Parse a strict source-only manifest mapping and reject test/seal material."""

    if not isinstance(value, Mapping):
        raise TypeError("source split manifest root must be a mapping")
    allowed = {"schema_version", "purpose", "grouping_unit", "seed", "assignments"}
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(
            f"source split manifest contains forbidden/unknown fields: {sorted(unknown)}"
        )
    assignments_value = value.get("assignments")
    if not isinstance(assignments_value, Sequence) or isinstance(
        assignments_value, (str, bytes, bytearray)
    ):
        raise TypeError("source split assignments must be a sequence")
    assignments: list[SourceSplitAssignment] = []
    for index, item in enumerate(assignments_value):
        if not isinstance(item, Mapping) or set(item) != {"volume_id", "role"}:
            raise ValueError(
                f"source split assignment {index} must contain only volume_id and role"
            )
        assignments.append(
            SourceSplitAssignment(
                volume_id=_safe_volume_id(item["volume_id"]),
                role=item["role"],  # type: ignore[arg-type]
            )
        )
    return SourceSplitManifest(
        schema_version=value.get("schema_version", _SOURCE_SPLIT_SCHEMA_VERSION),  # type: ignore[arg-type]
        purpose=value.get("purpose", _SOURCE_SPLIT_PURPOSE),  # type: ignore[arg-type]
        grouping_unit=value.get("grouping_unit", "acquisition_volume"),  # type: ignore[arg-type]
        seed=value.get("seed"),  # type: ignore[arg-type]
        assignments=tuple(assignments),
    )


def load_source_split_manifest(path: Path | str) -> SourceSplitManifest:
    """Load and validate a source-only train/dev split manifest file."""

    return source_split_manifest_from_mapping(load_config_file(path))
