"""Strict, path-free access to required-target fastMRI multi-coil volumes."""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import Tensor

__all__ = [
    "EVALUATION_TARGET",
    "FastMRISlice",
    "FastMRIVolumeMetadata",
    "FastMRIVolumeReader",
    "center_crop_prediction",
    "center_crop_reconstruction_rss",
    "derive_volume_id",
]

EVALUATION_TARGET = "reconstruction_rss"
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")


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
    """Derive a stable HMAC pseudonym from a path relative to ``data_root``."""

    root = Path(data_root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    resolved = Path(path).resolve(strict=True)
    try:
        relative = resolved.relative_to(root)
    except ValueError as error:
        raise ValueError("fastMRI volume must be located below data_root") from error
    if not relative.parts:
        raise ValueError("fastMRI volume must name a file below data_root")
    if pseudonymous_id is not None:
        return _safe_volume_id(pseudonymous_id)
    salt = id_salt.encode("utf-8") if isinstance(id_salt, str) else id_salt
    if not isinstance(salt, bytes) or len(salt) < 16:
        raise ValueError("id_salt must contain at least 16 private bytes")
    message = f"fastmri-volume-v1\0{relative.as_posix()}".encode()
    return f"vol-{hmac.new(salt, message, hashlib.sha256).hexdigest()}"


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
    """Match the official evaluator's square crop using the stored target width."""

    if not isinstance(target, Tensor) or target.ndim < 2:
        raise ValueError("reconstruction_rss target must have at least two dimensions")
    width = int(target.shape[-1])
    return _center_crop_last_two(target, (width, width), name="reconstruction_rss target")


def center_crop_prediction(prediction: Tensor, target: Tensor) -> Tensor:
    """Center-crop a prediction to an already prepared target shape."""

    if not isinstance(target, Tensor) or target.ndim < 2:
        raise ValueError("target must be a tensor with at least two spatial dimensions")
    shape = (int(target.shape[-2]), int(target.shape[-1]))
    if shape[0] != shape[1]:
        raise ValueError("target must first be square-cropped")
    return _center_crop_last_two(prediction, shape, name="prediction")


@dataclass(frozen=True, slots=True)
class FastMRIVolumeMetadata:
    """Path-free structural metadata for one acquisition volume."""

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

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FastMRISlice:
    """One slice nested under its acquisition-volume identity."""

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
        raise ValueError("multi-coil kspace must have shape [slices, coils, height, width]")
    if not np.issubdtype(kspace.dtype, np.complexfloating):
        raise TypeError(f"kspace must have a complex dtype; got {kspace.dtype}")
    if target.ndim != 3:
        raise ValueError("reconstruction_rss must have shape [slices, height, width]")
    if not np.issubdtype(target.dtype, np.floating):
        raise TypeError(f"reconstruction_rss must have a real floating dtype; got {target.dtype}")
    if any(int(size) <= 0 for size in (*kspace.shape, *target.shape)):
        raise ValueError("required dataset dimensions must be non-empty")
    if int(kspace.shape[0]) != int(target.shape[0]):
        raise ValueError("kspace and reconstruction_rss slice counts must match")
    if int(target.shape[-2]) < int(target.shape[-1]):
        raise ValueError("reconstruction_rss height must be at least its width")
    return kspace, target


class FastMRIVolumeReader:
    """Validated lazy reader whose public records never expose raw paths."""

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
        except OSError as error:
            raise ValueError("fastMRI volume is not a readable HDF5 file") from error

    def __len__(self) -> int:
        return self.metadata.number_of_slices

    def read_slice(self, slice_index: int) -> FastMRISlice:
        if isinstance(slice_index, bool) or not isinstance(slice_index, int):
            raise TypeError("slice_index must be an integer")
        if not 0 <= slice_index < len(self):
            raise IndexError(f"slice_index {slice_index} is outside [0, {len(self)})")
        try:
            with h5py.File(self._location, "r") as handle:
                kspace_dataset, target_dataset = _validate_datasets(handle)
                kspace_array = np.array(kspace_dataset[slice_index], copy=True)
                target_array = np.array(target_dataset[slice_index], copy=True)
        except OSError as error:
            raise ValueError("fastMRI volume became unreadable") from error
        if not np.all(np.isfinite(kspace_array)):
            raise ValueError("kspace slice contains NaN or Infinity")
        if not np.all(np.isfinite(target_array)):
            raise ValueError("reconstruction_rss slice contains NaN or Infinity")
        if np.any(target_array < 0):
            raise ValueError("reconstruction_rss slice must be non-negative")
        return FastMRISlice(
            volume_id=self.metadata.volume_id,
            slice_index=slice_index,
            kspace=torch.from_numpy(kspace_array),
            reconstruction_rss=center_crop_reconstruction_rss(torch.from_numpy(target_array)),
        )
