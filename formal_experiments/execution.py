"""Deterministic helpers for privacy-preserving partitioned formal runs."""

from __future__ import annotations

import csv
from pathlib import Path


def load_volume_id_map(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"filename", "volume_id"}.issubset(
            reader.fieldnames
        ):
            raise ValueError("volume ID map must contain filename and volume_id columns")
        result: dict[str, str] = {}
        for row in reader:
            filename = row["filename"].strip()
            volume_id = row["volume_id"].strip()
            if not filename or Path(filename).name != filename:
                raise ValueError("volume ID map filenames must be non-empty basenames")
            if filename in result:
                raise ValueError(f"duplicate filename in volume ID map: {filename}")
            result[filename] = volume_id
    if not result:
        raise ValueError("volume ID map contains no rows")
    return result


def worker_volume_ids(
    manifest_keys: set[tuple[str, str]], *, workers: int, worker_index: int
) -> set[str]:
    jobs: dict[str, int] = {}
    for volume_id, _ in manifest_keys:
        jobs[volume_id] = jobs.get(volume_id, 0) + 1
    assignments: list[set[str]] = [set() for _ in range(workers)]
    loads = [0] * workers
    for volume_id in sorted(jobs, key=lambda item: (-jobs[item], item)):
        worker = min(range(workers), key=lambda index: (loads[index], index))
        assignments[worker].add(volume_id)
        loads[worker] += jobs[volume_id]
    return assignments[worker_index]
