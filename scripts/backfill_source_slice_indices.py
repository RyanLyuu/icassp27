"""Recover original central-slice indices for staged five-slice fastMRI volumes."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path

import h5py

from measure_before_adapt_mri.fastmri import derive_volume_id


def _atomic_write(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--staged-root", type=Path, action="append", required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--central-slices", type=int, default=5)
    args = parser.parse_args()
    if args.central_slices <= 0 or args.central_slices % 2 == 0:
        raise ValueError("--central-slices must be a positive odd integer")
    salt = os.environ.get("MBA_MRI_ID_SALT")
    if salt is None or len(salt.encode("utf-8")) < 16:
        raise RuntimeError("MBA_MRI_ID_SALT must contain at least 16 private bytes")

    staged_by_id: dict[str, Path] = {}
    for staged_root in args.staged_root:
        staged_root = staged_root.resolve(strict=True)
        for path in sorted((*staged_root.glob("*.h5"), *staged_root.glob("*.hdf5"))):
            volume_id = derive_volume_id(path, data_root=staged_root, id_salt=salt)
            staged_by_id[volume_id] = path

    for manifest_path in args.manifest:
        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"manifest has no header: {manifest_path}")
            fieldnames = list(reader.fieldnames)
            rows = list(reader)
        for row in rows:
            volume_id = row["volume_id"].strip()
            staged = staged_by_id.get(volume_id)
            if staged is None:
                raise RuntimeError(f"staged data missing manifest volume {volume_id}")
            source = args.source_root / staged.name
            with h5py.File(staged, "r") as staged_handle, h5py.File(source, "r") as source_handle:
                staged_count = int(staged_handle["kspace"].shape[0])
                source_count = int(source_handle["kspace"].shape[0])
            if staged_count != args.central_slices:
                raise ValueError(f"{staged.name} contains {staged_count}, not 5, staged slices")
            center = source_count // 2
            half = args.central_slices // 2
            indices = tuple(range(center - half, center + half + 1))
            row["central_slice_indices"] = ";".join(str(index) for index in indices)
            row["slice_index_status"] = "recovered_from_source_volume"
        _atomic_write(manifest_path, rows, fieldnames)
        print(manifest_path.resolve())


if __name__ == "__main__":
    main()
