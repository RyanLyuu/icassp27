"""Backfill analysis-only pre-TTA features without running or changing TTA."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from formal_experiments.io import load_csv, write_csv
from measure_before_adapt_mri.fastmri import FastMRIVolumeReader, derive_volume_id
from measure_before_adapt_mri.masks import generate_cartesian_mask
from measure_before_adapt_mri.official_experiment import (
    extract_official_repairability_features,
)
from measure_before_adapt_mri.official_ttt import load_official_knee_varnet
from measure_before_adapt_mri.study import load_study_definition, stable_seed


def _read_kspace(reader: FastMRIVolumeReader, indices: tuple[int, ...]) -> torch.Tensor:
    return torch.stack([reader.read_slice(index).kspace for index in indices])


def _manifest_keys(path: Path) -> set[tuple[str, str]]:
    rows = load_csv(path)
    required = {"volume_id", "condition", "job_status"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("cohort manifest lacks volume_id, condition, or job_status")
    return {
        (row["volume_id"], row["condition"])
        for row in rows
        if row["job_status"] == "completed_reusable"
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--volume-id-root", type=Path, required=True)
    parser.add_argument("--cohort-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--official-repo", type=Path, required=True)
    parser.add_argument("--bart", type=Path, required=True)
    parser.add_argument("--study-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--central-slices", type=int, default=5)
    args = parser.parse_args()
    if args.central_slices != 5:
        raise ValueError("formal repairability backfill requires exactly five central slices")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    salt = os.environ.get("MBA_MRI_ID_SALT")
    if salt is None or len(salt.encode("utf-8")) < 16:
        raise RuntimeError("MBA_MRI_ID_SALT must contain at least 16 private bytes")
    definition = load_study_definition(args.study_config)
    if definition.checkpoint_sha256 is None:
        raise RuntimeError("formal backfill requires the locked checkpoint hash")
    conditions = {item.condition_id: item for item in definition.conditions}
    requested = _manifest_keys(args.cohort_manifest)
    completed: dict[tuple[str, str], dict[str, object]] = {}
    if args.output.exists():
        completed = {
            (row["volume_id"], row["condition"]): dict(row) for row in load_csv(args.output)
        }
    model = load_official_knee_varnet(
        args.checkpoint,
        official_repo=args.official_repo,
        bart_executable=args.bart,
        expected_sha256=definition.checkpoint_sha256,
        device=args.device,
    )
    id_root = args.volume_id_root.resolve(strict=True)
    paths = sorted((*args.data_root.glob("*.h5"), *args.data_root.glob("*.hdf5")))
    found_volumes: set[str] = set()
    for path in paths:
        volume_id = derive_volume_id(id_root / path.name, data_root=id_root, id_salt=salt)
        conditions_for_volume = sorted(
            condition for candidate, condition in requested if candidate == volume_id
        )
        if not conditions_for_volume:
            continue
        found_volumes.add(volume_id)
        reader = FastMRIVolumeReader(
            path,
            data_root=args.data_root,
            pseudonymous_id=volume_id,
            id_salt=salt,
        )
        center = len(reader) // 2
        indices = tuple(range(center - 2, center + 3))
        full_kspace = _read_kspace(reader, indices)
        for condition_id in conditions_for_volume:
            key = (volume_id, condition_id)
            if key in completed:
                continue
            condition = conditions[condition_id]
            mask_seed = stable_seed(definition.acquisition_seed, volume_id, condition_id)
            mask, _ = generate_cartesian_mask(
                full_kspace.shape[-1],
                effective_acceleration=condition.effective_acceleration,
                acs_fraction=condition.acs_fraction,
                seed=mask_seed,
                family=condition.mask_family,
            )
            features = extract_official_repairability_features(
                source_model=model,
                full_kspace=full_kspace,
                acquired_mask=mask,
            )
            completed[key] = {
                "volume_id": volume_id,
                "condition": condition_id,
                "mask_seed": mask_seed,
                "checkpoint_sha256": definition.checkpoint_sha256,
                **features,
            }
            write_csv(args.output, [completed[item] for item in sorted(completed)])
            print(f"completed {volume_id} {condition_id}", flush=True)
    missing_volumes = {volume_id for volume_id, _ in requested} - found_volumes
    if missing_volumes:
        raise RuntimeError(f"data root lacks {len(missing_volumes)} requested volumes")


if __name__ == "__main__":
    main()
