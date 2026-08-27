#!/usr/bin/env python
"""Train the source-only SafeTTA-MRI reconstruction system.

The command deliberately accepts an isolated source configuration and a
source train/dev manifest.  It has no argument for a test-operator table,
protocol seal, or sealed-test manifest.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from safetta_mri.fastmri import FastMRIVolumeReader, load_source_split_manifest
from safetta_mri.provenance import canonical_config_hash, load_config_file
from safetta_mri.system import ConditionedReconstructionSystem
from safetta_mri.training import (
    SourceCheckpointMetadata,
    SourceTrainingConfig,
    build_source_checkpoint_identity,
    build_source_system_from_mapping,
    compute_source_supervised_loss,
    deterministic_training_item_order,
    save_source_checkpoint,
    source_operator_protocol_from_mapping,
    source_training_config_from_mapping,
    source_training_step,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate or train from fastMRI multicoil source volumes without accessing "
            "test conditions or a sealed-test manifest."
        )
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--source-config",
        type=Path,
        required=True,
        help="isolated YAML/JSON containing source_operators (not the full protocol)",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        required=True,
        help="path-free source_train_dev_only manifest",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--initializer-kind",
        choices=("spatial_encoder", "fixed_descriptor_encoder", "r_acs_only_encoder"),
        required=True,
        help=(
            "spatial checkpoint is shared by B5/P; fixed-descriptor checkpoint by B3/B4; "
            "R/ACS-only checkpoint by R0/RT in the draft baseline extension"
        ),
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--id-salt-env",
        default="SAFETTA_ID_SALT",
        help="environment variable containing the private >=16-byte volume-ID salt",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate inputs and print a path-free summary without training or writing a checkpoint",
    )
    return parser


def _require_inputs(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if not args.data_root.is_dir():
        parser.error(f"--data-root is missing or not a directory: {args.data_root}")
    for option, path in (
        ("--source-config", args.source_config),
        ("--split-manifest", args.split_manifest),
    ):
        if not path.is_file():
            parser.error(f"{option} is missing or not a file: {path}")
    if args.checkpoint.exists() and args.checkpoint.is_dir():
        parser.error("--checkpoint must identify a file, not a directory")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda was requested but CUDA is unavailable")


def _discover_readers(
    data_root: Path,
    *,
    id_salt: str,
) -> dict[str, FastMRIVolumeReader]:
    candidates = sorted(
        path
        for path in data_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".h5", ".hdf5"}
    )
    if not candidates:
        raise ValueError("data root contains no .h5 or .hdf5 fastMRI volumes")
    readers: dict[str, FastMRIVolumeReader] = {}
    for path in candidates:
        reader = FastMRIVolumeReader(path, data_root=data_root, id_salt=id_salt)
        volume_id = reader.metadata.volume_id
        if volume_id in readers:
            raise ValueError("derived duplicate volume identity in data root")
        readers[volume_id] = reader
    return readers


def _device(selection: str) -> torch.device:
    if selection == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(selection)


def _build_optimizer(
    system: ConditionedReconstructionSystem,
    training: SourceTrainingConfig,
) -> torch.optim.Optimizer:
    if training.optimizer != "adam":
        raise ValueError("unsupported frozen optimizer")
    return torch.optim.Adam(
        system.parameters(),
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
    )


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    _require_inputs(args, parser)
    try:
        source_config = load_config_file(args.source_config)
        protocol = source_operator_protocol_from_mapping(source_config)
        training = source_training_config_from_mapping(source_config)
        split_manifest = load_source_split_manifest(args.split_manifest)
        id_salt = os.environ.get(args.id_salt_env)
        if id_salt is None:
            raise ValueError(f"private pseudonymization salt is missing from {args.id_salt_env}")
        readers = _discover_readers(args.data_root, id_salt=id_salt)
        expected_ids = set(split_manifest.volume_ids("train")) | set(
            split_manifest.volume_ids("dev")
        )
        discovered_ids = set(readers)
        if expected_ids != discovered_ids:
            missing = len(expected_ids - discovered_ids)
            unassigned = len(discovered_ids - expected_ids)
            raise ValueError(
                "source manifest/data-root volume sets differ "
                f"(missing={missing}, unassigned={unassigned})"
            )
        config_hash = canonical_config_hash(source_config)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        device = _device(args.device)
        amp_enabled = training.amp_enabled(device)
        system = build_source_system_from_mapping(
            source_config,
            initializer_kind=args.initializer_kind,
        ).to(device)
        identity = build_source_checkpoint_identity(
            system,
            config_hash=config_hash,
            split_manifest_hash=split_manifest.semantic_hash,
            seed=args.seed,
            initializer_kind=args.initializer_kind,
        )
        summary = {
            "status": "validated_dry_run" if args.dry_run else "source_training_complete",
            "config_hash": config_hash,
            "split_manifest_hash": split_manifest.semantic_hash,
            "checkpoint_group_id": identity.checkpoint_group_id,
            "initializer_kind": identity.initializer_kind,
            "checkpoint_consumers": {
                "spatial_encoder": ["B5", "P"],
                "fixed_descriptor_encoder": ["B3", "B4"],
                "r_acs_only_encoder": ["R0", "RT"],
            }[identity.initializer_kind],
            "model_architecture_id": identity.model_architecture_id,
            "model_architecture_signature": identity.model_architecture_signature,
            "training_objective_version": identity.training_objective_version,
            "mask_generator_version": identity.mask_generator_version,
            "sensitivity_estimator_id": identity.sensitivity_estimator_id,
            "amp_enabled_for_selected_device": amp_enabled,
            "training_choices_source": "source_config_only",
            "train_volumes": len(split_manifest.volume_ids("train")),
            "dev_volumes": len(split_manifest.volume_ids("dev")),
            "source_conditions": len(protocol.conditions),
            "evaluation_target": "reconstruction_rss",
            "raw_paths_emitted": False,
            "test_or_seal_material_accessed": False,
        }
        if args.dry_run:
            print(json.dumps(summary, sort_keys=True))
            return 0

        optimizer = _build_optimizer(system, training)
        grad_scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        condition_by_id = {condition.condition_id: condition for condition in protocol.conditions}
        train_slice_counts = {
            volume_id: len(readers[volume_id]) for volume_id in split_manifest.volume_ids("train")
        }
        step = 0
        best_value: float | None = None
        best_epoch: int | None = None
        non_improving_epochs = 0
        for epoch in range(training.epochs):
            train_order = deterministic_training_item_order(
                train_slice_counts,
                protocol.conditions,
                seed=args.seed,
                epoch=epoch,
            )
            reached_max_steps = False
            for item in train_order:
                sample = readers[item.volume_id].read_slice(item.slice_index)
                source_training_step(
                    system,
                    optimizer,
                    sample,
                    condition_by_id[item.condition_id],
                    mask_seed=args.seed,
                    augmentation_seed=args.seed,
                    epoch=epoch,
                    training_config=training,
                    grad_scaler=grad_scaler,
                )
                step += 1
                if training.max_steps and step >= training.max_steps:
                    reached_max_steps = True
                    break

            # Development masks remain fixed at epoch zero, making epoch
            # selection comparable. Development never updates parameters.
            system.eval()
            dev_losses: list[float] = []
            with torch.no_grad():
                for volume_id in split_manifest.volume_ids("dev"):
                    reader = readers[volume_id]
                    for slice_index in range(len(reader)):
                        sample = reader.read_slice(slice_index)
                        for condition in protocol.conditions:
                            output = compute_source_supervised_loss(
                                system,
                                sample,
                                condition,
                                mask_seed=args.seed,
                                augmentation_seed=args.seed,
                                epoch=0,
                                enable_augmentation=False,
                                training_config=training,
                            )
                            dev_losses.append(float(output.loss.item()))
            if not dev_losses:
                raise RuntimeError("source development role produced no slices")
            development_value = sum(dev_losses) / len(dev_losses)
            improved = best_value is None or development_value < best_value
            if improved:
                best_value = development_value
                best_epoch = epoch
                non_improving_epochs = 0
                metadata = SourceCheckpointMetadata(
                    identity=identity,
                    epoch=epoch,
                    step=step,
                    selection_metric=training.checkpoint_selection_metric,
                    selection_direction=training.checkpoint_selection_direction,
                    selection_value=development_value,
                )
                save_source_checkpoint(args.checkpoint, system, optimizer, metadata)
            else:
                non_improving_epochs += 1
            if reached_max_steps:
                break
            if (
                training.early_stopping_patience is not None
                and non_improving_epochs >= training.early_stopping_patience
            ):
                break
        if best_epoch is None or best_value is None:
            raise RuntimeError("development-best checkpoint selection did not complete")
        summary["optimizer_steps"] = step
        summary["selected_best_epoch"] = best_epoch
        summary["checkpoint_selection_metric"] = training.checkpoint_selection_metric
        summary["checkpoint_selection_direction"] = training.checkpoint_selection_direction
        summary["numeric_training_diagnostics_emitted"] = False
        summary["manuscript_evidence_allowed"] = False
        print(json.dumps(summary, sort_keys=True))
        return 0
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
