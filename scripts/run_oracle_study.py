"""Run the locked ICML 2022 No-TTA/TTA baseline and write the oracle ledger."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch

from formal_experiments.execution import load_volume_id_map, worker_volume_ids
from measure_before_adapt_mri.benefit import load_benefit_ledger, write_benefit_ledger
from measure_before_adapt_mri.fastmri import FastMRIVolumeReader, derive_volume_id
from measure_before_adapt_mri.masks import generate_cartesian_mask
from measure_before_adapt_mri.official_experiment import run_official_oracle_volume
from measure_before_adapt_mri.official_ttt import OfficialTTTConfig, load_official_knee_varnet
from measure_before_adapt_mri.study import (
    assign_predictor_roles,
    load_study_definition,
    select_probe_mask,
    stable_seed,
)


def _read_volume(
    reader: FastMRIVolumeReader, slice_indices: tuple[int, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    if not slice_indices:
        raise ValueError("at least one slice index is required")
    if any(index < 0 or index >= len(reader) for index in slice_indices):
        raise ValueError("central slice index is outside the volume")
    first = reader.read_slice(slice_indices[0])
    metadata = reader.metadata
    kspace = torch.empty(
        (
            len(slice_indices),
            metadata.number_of_coils,
            metadata.encoding_height,
            metadata.encoding_width,
        ),
        dtype=first.kspace.dtype,
    )
    target = torch.empty(
        (len(slice_indices), *metadata.prepared_target_shape),
        dtype=first.reconstruction_rss.dtype,
    )
    kspace[0].copy_(first.kspace)
    target[0].copy_(first.reconstruction_rss)
    for output_index, slice_index in enumerate(slice_indices[1:], start=1):
        item = reader.read_slice(slice_index)
        kspace[output_index].copy_(item.kspace)
        target[output_index].copy_(item.reconstruction_rss)
    return kspace, target


def _load_cohort_manifest(
    path: Path,
) -> tuple[set[tuple[str, str]], tuple[str, ...], dict[str, tuple[int, ...]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"volume_id", "condition"}.issubset(reader.fieldnames):
            raise ValueError("cohort manifest must contain volume_id and condition columns")
        rows = list(reader)
        keys = {
            (row["volume_id"].strip(), row["condition"].strip())
            for row in rows
            if row["volume_id"].strip() and row["condition"].strip()
        }
    if not keys:
        raise ValueError("cohort manifest contains no volume-condition jobs")
    source_indices: dict[str, tuple[int, ...]] = {}
    for row in rows:
        volume_id = row["volume_id"].strip()
        value = row.get("central_slice_indices", "").strip()
        if not volume_id or not value:
            continue
        try:
            indices = tuple(int(item) for item in value.split(";"))
        except ValueError as error:
            raise ValueError("central_slice_indices must be semicolon-separated integers") from error
        if any(index < 0 for index in indices) or len(indices) != len(set(indices)):
            raise ValueError("central_slice_indices must be unique non-negative integers")
        previous = source_indices.setdefault(volume_id, indices)
        if previous != indices:
            raise ValueError(f"inconsistent central_slice_indices for {volume_id}")
    return keys, tuple(sorted({volume_id for volume_id, _ in keys})), source_indices


def _git_commit(repository: Path) -> str | None:
    try:
        status = subprocess.run(
            ["git", "-C", str(repository), "status", "--porcelain", "--untracked-files=no"],
            check=True,
            capture_output=True,
            text=True,
        )
        result = subprocess.run(
            ["git", "-C", str(repository), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    if status.stdout.strip():
        raise RuntimeError("formal runs require a clean tracked git checkout")
    value = result.stdout.strip().lower()
    return value if 7 <= len(value) <= 64 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--volume-id-root",
        type=Path,
        help="original root used to derive stable IDs when data-root is a worker subset",
    )
    parser.add_argument(
        "--volume-id-map",
        type=Path,
        help="private execution CSV mapping H5 basenames to existing pseudonymous volume IDs",
    )
    parser.add_argument(
        "--partitioned-run",
        action="store_true",
        help="allow a formal condition to be split across multiple worker processes",
    )
    parser.add_argument("--worker-count", type=int, default=1)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--study-config", type=Path, required=True)
    parser.add_argument(
        "--cohort-manifest",
        type=Path,
        help="locked CSV restricting formal jobs by volume_id and condition",
    )
    parser.add_argument(
        "--experiment-code-commit",
        help="git commit to record when the execution copy does not contain .git metadata",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--maximum-volumes", type=int)
    parser.add_argument(
        "--central-slices",
        type=int,
        default=5,
        help="fixed odd number of central slices aggregated as one volume (default: 5)",
    )
    parser.add_argument(
        "--condition-id",
        action="append",
        help="pilot-only condition filter; repeat to select multiple conditions",
    )
    parser.add_argument("--official-repo", type=Path, required=True)
    parser.add_argument("--bart", type=Path, help="BART executable providing ecalib")
    parser.add_argument("--ttt-max-epochs", type=int)
    parser.add_argument("--ttt-window-size", type=int)
    parser.add_argument(
        "--allow-pilot",
        action="store_true",
        help="allow fewer than four volumes, shortened TTT, or RSS sensitivity fallback",
    )
    args = parser.parse_args()
    if args.maximum_volumes is not None and args.maximum_volumes <= 0:
        raise ValueError("--maximum-volumes must be positive")
    if args.central_slices <= 0 or args.central_slices % 2 == 0:
        raise ValueError("--central-slices must be a positive odd integer")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.worker_count <= 0 or not 0 <= args.worker_index < args.worker_count:
        raise ValueError("worker index must lie in [0, worker count)")
    if args.worker_count > 1 and not args.partitioned_run:
        raise ValueError("multiple workers require --partitioned-run")
    volume_id_map = load_volume_id_map(args.volume_id_map) if args.volume_id_map else None
    salt = os.environ.get("MBA_MRI_ID_SALT")
    if volume_id_map is None and (salt is None or len(salt.encode("utf-8")) < 16):
        raise RuntimeError("MBA_MRI_ID_SALT must contain at least 16 private bytes")
    definition = load_study_definition(args.study_config)
    if definition.checkpoint_sha256 is None:
        raise RuntimeError("study checkpoint_sha256 is unlocked; set it before a real-data run")
    if definition.public_tta_reference is None:
        raise RuntimeError("public_tta_reference is unlocked")
    if (
        args.ttt_max_epochs is not None or args.ttt_window_size is not None
    ) and not args.allow_pilot:
        raise RuntimeError("TTT overrides require --allow-pilot and are ineligible for Stage I")
    # A staged formal run may select one locked condition (for example,
    # random_r4) while retaining the full TTT recipe and volume threshold.
    if (
        args.maximum_volumes is not None
        and args.maximum_volumes < 30
        and not args.allow_pilot
        and not args.partitioned_run
    ):
        raise RuntimeError("formal Stage I requires at least 30 volumes per condition")
    paths = sorted((*args.data_root.glob("*.h5"), *args.data_root.glob("*.hdf5")))
    if not paths:
        raise ValueError("data root contains no .h5 or .hdf5 volumes")
    if args.maximum_volumes is not None:
        paths = paths[: args.maximum_volumes]
    readers: list[FastMRIVolumeReader] = []
    id_root = args.volume_id_root or args.data_root
    id_root = id_root.resolve(strict=True)
    for path in paths:
        try:
            if volume_id_map is None:
                stable_id = derive_volume_id(
                    id_root / path.name,
                    data_root=id_root,
                    id_salt=salt,
                )
            else:
                stable_id = volume_id_map.get(path.name)
                if stable_id is None:
                    raise ValueError("volume is absent from the private volume ID map")
            readers.append(
                FastMRIVolumeReader(
                    path,
                    data_root=args.data_root,
                    pseudonymous_id=stable_id,
                    id_salt=salt,
                )
            )
        except (OSError, TypeError, ValueError) as error:
            print(f"excluded unreadable volume {path.name}: {error}", flush=True)
    if not readers:
        raise RuntimeError("no readable fastMRI volumes remain")
    if len(readers) < 30 and not args.allow_pilot and not args.partitioned_run:
        raise RuntimeError("formal Stage I requires at least 30 readable volumes")
    volume_ids = [reader.metadata.volume_id for reader in readers]
    manifest_keys: set[tuple[str, str]] | None = None
    manifest_volume_ids: tuple[str, ...] | None = None
    manifest_source_indices: dict[str, tuple[int, ...]] = {}
    if args.cohort_manifest is not None:
        manifest_keys, manifest_volume_ids, manifest_source_indices = _load_cohort_manifest(
            args.cohort_manifest
        )
        readers = [reader for reader in readers if reader.metadata.volume_id in manifest_volume_ids]
        volume_ids = [reader.metadata.volume_id for reader in readers]
        if not readers:
            raise RuntimeError("this data shard contains no volumes from the cohort manifest")
        if args.worker_count > 1:
            selected_ids = worker_volume_ids(
                manifest_keys, workers=args.worker_count, worker_index=args.worker_index
            )
            readers = [reader for reader in readers if reader.metadata.volume_id in selected_ids]
            volume_ids = [reader.metadata.volume_id for reader in readers]
            if not readers:
                raise RuntimeError("worker partition contains no cohort volumes")
    if len(volume_ids) < 4 and args.allow_pilot:
        roles = {volume_id: "predictor_train" for volume_id in volume_ids}
    else:
        roles = assign_predictor_roles(
            manifest_volume_ids or tuple(volume_ids),
            seed=definition.split_seed,
            test_fraction=definition.predictor_test_fraction,
        )
    if "MLI-lab/ttt_for_deep_learning_cs" not in definition.public_tta_reference:
        raise RuntimeError("study does not reference the locked ICML 2022 repository")
    model = load_official_knee_varnet(
        args.checkpoint,
        official_repo=args.official_repo,
        bart_executable=args.bart,
        allow_sensitivity_fallback=args.allow_pilot,
        expected_sha256=definition.checkpoint_sha256,
        device=args.device,
    )
    locked = definition.official_tta
    selected_max_epochs = args.ttt_max_epochs or locked.max_epochs
    selected_window_size = args.ttt_window_size or locked.window_size
    pilot_suffix = (
        f"_pilot_e{selected_max_epochs}_w{selected_window_size}"
        if args.ttt_max_epochs is not None or args.ttt_window_size is not None
        else ""
    )
    sensitivity_suffix = "_rss_sensitivity" if args.bart is None else ""
    official_config = OfficialTTTConfig(
        procedure_id=f"{locked.procedure_id}{pilot_suffix}{sensitivity_suffix}",
        learning_rate=locked.learning_rate,
        max_epochs=selected_max_epochs,
        window_size=selected_window_size,
        validation_fraction=locked.validation_fraction,
        seed=locked.seed,
    )
    completed = list(load_benefit_ledger(args.output)) if args.output.exists() else []
    completed_keys = {(row.volume_id, row.condition_id) for row in completed}
    conditions = definition.conditions
    if args.condition_id is not None:
        requested = set(args.condition_id)
        conditions = tuple(item for item in conditions if item.condition_id in requested)
        missing = requested - {item.condition_id for item in conditions}
        if missing:
            raise ValueError(f"unknown condition IDs: {sorted(missing)}")
    effective_config = {
        "study_config_sha256": hashlib.sha256(args.study_config.read_bytes()).hexdigest(),
        "cohort_manifest_sha256": (
            hashlib.sha256(args.cohort_manifest.read_bytes()).hexdigest()
            if args.cohort_manifest is not None
            else None
        ),
        "volume_id_map_sha256": (
            hashlib.sha256(args.volume_id_map.read_bytes()).hexdigest()
            if args.volume_id_map is not None
            else None
        ),
        "worker_count": args.worker_count,
        "central_slices": args.central_slices,
        "condition_ids": [item.condition_id for item in conditions],
        "official_tta": {
            "procedure_id": official_config.procedure_id,
            "learning_rate": official_config.learning_rate,
            "max_epochs": official_config.max_epochs,
            "window_size": official_config.window_size,
            "validation_fraction": official_config.validation_fraction,
            "seed": official_config.seed,
        },
    }
    config_sha256 = hashlib.sha256(
        json.dumps(effective_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    experiment_commit = args.experiment_code_commit or _git_commit(
        Path(__file__).resolve().parents[1]
    )
    official_commit = definition.public_tta_reference.rsplit("@", 1)[-1]
    if not args.allow_pilot and experiment_commit is None:
        raise RuntimeError(
            "formal runs require git provenance; use --experiment-code-commit on exported copies"
        )
    for reader in readers:
        if args.central_slices > len(reader):
            raise ValueError(
                f"volume {reader.metadata.volume_id} has only {len(reader)} slices; "
                f"cannot select {args.central_slices} central slices"
            )
        center = len(reader) // 2
        half = args.central_slices // 2
        read_indices = tuple(range(center - half, center + half + 1))
        source_indices = manifest_source_indices.get(reader.metadata.volume_id, read_indices)
        if len(source_indices) != args.central_slices:
            raise ValueError(
                f"manifest has {len(source_indices)} central slice indices for "
                f"{reader.metadata.volume_id}; expected {args.central_slices}"
            )
        if all(index < len(reader) for index in source_indices):
            read_indices = source_indices
        elif len(reader) != args.central_slices:
            raise ValueError(
                "manifest source slice indices exceed a dataset that is not a staged central-slice "
                "volume"
            )
        full_kspace, target = _read_volume(reader, read_indices)
        width = full_kspace.shape[-1]
        for condition in conditions:
            key = (reader.metadata.volume_id, condition.condition_id)
            if manifest_keys is not None and key not in manifest_keys:
                continue
            if key in completed_keys:
                continue
            mask_seed = stable_seed(
                definition.acquisition_seed,
                reader.metadata.volume_id,
                condition.condition_id,
            )
            acquired, metadata = generate_cartesian_mask(
                width,
                effective_acceleration=condition.effective_acceleration,
                acs_fraction=condition.acs_fraction,
                seed=mask_seed,
                family=condition.mask_family,
            )
            probe = select_probe_mask(
                acquired,
                acs_start=metadata.acs_start,
                acs_stop=metadata.acs_stop,
                fraction=definition.probe_fraction,
                minimum_lines=definition.minimum_probe_lines,
                seed=stable_seed(mask_seed, "probe"),
            )
            common = dict(
                source_model=model,
                full_kspace=full_kspace,
                target_magnitude=target,
                acquired_mask=acquired,
                probe_mask=probe,
                effective_acceleration=metadata.actual_effective_acceleration,
                acs_fraction=metadata.acs_count / width,
                volume_id=reader.metadata.volume_id,
                condition_id=condition.condition_id,
                shift_family=condition.shift_family,
                predictor_role=roles[reader.metadata.volume_id],  # type: ignore[arg-type]
                backbone_id=f"{definition.backbone_id}:{definition.checkpoint_sha256}",
                mask_seed=mask_seed,
                central_slice_indices=source_indices,
                checkpoint_sha256=definition.checkpoint_sha256,
                official_code_commit=official_commit,
                experiment_code_commit=experiment_commit,
                experiment_config_sha256=config_sha256,
            )
            row = run_official_oracle_volume(
                **common,
                tta_config=official_config,
                seed=stable_seed(
                    definition.acquisition_seed,
                    reader.metadata.volume_id,
                    condition.condition_id,
                ),
            )
            completed.append(row)
            completed_keys.add(key)
            write_benefit_ledger(args.output, completed)
            print(f"completed {reader.metadata.volume_id} {condition.condition_id}", flush=True)


if __name__ == "__main__":
    main()
