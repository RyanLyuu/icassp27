"""Create deterministic, load-balanced hardlink shards for formal GPU workers."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from measure_before_adapt_mri.fastmri import derive_volume_id


def _jobs_by_volume(path: Path) -> dict[str, int]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"volume_id", "condition"}.issubset(rows[0]):
        raise ValueError("missing-job manifest must contain volume_id and condition")
    jobs: dict[str, int] = {}
    keys: set[tuple[str, str]] = set()
    for row in rows:
        key = (row["volume_id"], row["condition"])
        if key in keys:
            raise ValueError(f"duplicate missing job: {key}")
        keys.add(key)
        jobs[key[0]] = jobs.get(key[0], 0) + 1
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--volume-id-root", type=Path, required=True)
    parser.add_argument("--missing-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    salt = os.environ.get("MBA_MRI_ID_SALT")
    if salt is None or len(salt.encode("utf-8")) < 16:
        raise RuntimeError("MBA_MRI_ID_SALT must contain at least 16 private bytes")
    jobs = _jobs_by_volume(args.missing_manifest)
    id_root = args.volume_id_root.resolve(strict=True)
    paths = sorted((*args.data_root.glob("*.h5"), *args.data_root.glob("*.hdf5")))
    source_by_id: dict[str, Path] = {}
    for path in paths:
        volume_id = derive_volume_id(id_root / path.name, data_root=id_root, id_salt=salt)
        if volume_id in jobs:
            source_by_id[volume_id] = path.resolve(strict=True)
    missing = sorted(set(jobs) - set(source_by_id))
    if missing:
        raise RuntimeError(f"staged data lacks {len(missing)} manifest volumes")

    assignments: list[list[str]] = [[] for _ in range(args.workers)]
    loads = [0] * args.workers
    for volume_id in sorted(jobs, key=lambda item: (-jobs[item], item)):
        worker = min(range(args.workers), key=lambda index: (loads[index], index))
        assignments[worker].append(volume_id)
        loads[worker] += jobs[volume_id]

    args.output_root.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, object]] = []
    for worker, volume_ids in enumerate(assignments):
        directory = args.output_root / f"worker_{worker}"
        directory.mkdir(parents=True, exist_ok=True)
        for volume_id in volume_ids:
            source = source_by_id[volume_id]
            destination = directory / source.name
            if destination.exists():
                if not destination.samefile(source):
                    raise FileExistsError(f"conflicting shard file: {destination}")
                continue
            os.link(source, destination)
        summary.append(
            {
                "worker": worker,
                "volumes": len(volume_ids),
                "volume_condition_jobs": loads[worker],
            }
        )
    summary_path = args.output_root / "shard_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    print(summary_path.resolve())


if __name__ == "__main__":
    main()
