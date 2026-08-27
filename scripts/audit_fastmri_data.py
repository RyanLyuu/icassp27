"""Create a non-identifying structural audit of a locally authorized fastMRI directory."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from safetta_mri.data import inspect_fastmri_volume


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--id-salt-env",
        default="SAFETTA_ID_SALT",
        help="Environment variable containing a private >=16-byte pseudonymization salt.",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    if not data_root.is_dir():
        raise NotADirectoryError(data_root)
    salt = os.environ.get(args.id_salt_env)
    if salt is None:
        raise RuntimeError(
            f"set the private {args.id_salt_env} environment variable before auditing data"
        )
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")

    files = sorted((*data_root.rglob("*.h5"), *data_root.rglob("*.hdf5")))
    if args.limit is not None:
        files = files[: args.limit]
    if not files:
        raise FileNotFoundError(f"no HDF5 volumes found under {data_root}")

    records = [
        inspect_fastmri_volume(path, data_root=data_root, id_salt=salt).to_dict() for path in files
    ]
    identifiers = [record["pseudonymous_volume_id"] for record in records]
    if len(identifiers) != len(set(identifiers)):
        raise RuntimeError("pseudonymous volume IDs are unexpectedly duplicated")

    payload = {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dataset_name": "fastMRI",
        "raw_paths_included": False,
        "grouping_unit": "acquisition_volume",
        "patient_disjointness_verified": False,
        "patient_disjointness_note": (
            "The public loader documentation establishes one MR acquisition per HDF5 file. "
            "No patient grouping key was used, so this audit proves volume/slice isolation "
            "only."
        ),
        "volume_count": len(records),
        "volumes": records,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
