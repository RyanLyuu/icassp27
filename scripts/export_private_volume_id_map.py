"""Export an ephemeral filename-to-pseudonym map for a locked formal cohort."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from formal_experiments.io import write_csv
from measure_before_adapt_mri.fastmri import derive_volume_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    salt = os.environ.get("MBA_MRI_ID_SALT")
    if salt is None or len(salt.encode("utf-8")) < 16:
        raise RuntimeError("MBA_MRI_ID_SALT must contain at least 16 private bytes")
    with args.manifest.open("r", encoding="utf-8", newline="") as handle:
        cohort_ids = {row["volume_id"].strip() for row in csv.DictReader(handle)}
    mapped: dict[str, str] = {}
    for data_root in args.data_root:
        root = data_root.resolve(strict=True)
        for path in sorted((*root.glob("*.h5"), *root.glob("*.hdf5"))):
            volume_id = derive_volume_id(path, data_root=root, id_salt=salt)
            if volume_id in cohort_ids:
                mapped[path.name] = volume_id
    missing = cohort_ids - set(mapped.values())
    if missing:
        raise RuntimeError(f"data roots lack {len(missing)} cohort volume IDs")
    rows = [{"filename": name, "volume_id": mapped[name]} for name in sorted(mapped)]
    write_csv(args.output, rows, fieldnames=("filename", "volume_id"))
    print(f"wrote {len(rows)} rows to {args.output.resolve()}")


if __name__ == "__main__":
    main()
