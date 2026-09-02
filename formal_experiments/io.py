"""Manifest, ledger flattening, and atomic machine-readable outputs."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from formal_experiments.config import FormalConfig
from measure_before_adapt_mri.benefit import BenefitObservation, load_benefit_ledger
from measure_before_adapt_mri.study import StudyDefinition, stable_seed


def write_csv(
    path: Path | str,
    rows: Iterable[Mapping[str, object]],
    *,
    fieldnames: Sequence[str] | None = None,
) -> None:
    values = list(rows)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    columns = list(fieldnames or ())
    for row in values:
        for name in row:
            if name not in columns:
                columns.append(name)
    if not columns:
        raise ValueError("cannot write an empty CSV without a schema")
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = handle.name
            writer = csv.DictWriter(
                handle,
                fieldnames=columns,
                extrasaction="raise",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(values)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None and Path(temporary).exists():
            Path(temporary).unlink()


def write_json(path: Path | str, value: object) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_csv(path: Path | str) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_master_records(
    path: Path | str, *, config: FormalConfig, allow_incomplete: bool = False
) -> list[dict[str, str]]:
    rows = load_csv(path)
    rows = [row for row in rows if row.get("condition") in config.formal_conditions]
    keys = [(row.get("volume_id", ""), row.get("condition", "")) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("master ledger contains duplicate volume-condition records")
    volumes = {volume_id for volume_id, _ in keys}
    expected_records = config.expected_unique_volumes * len(config.formal_conditions)
    complete = len(rows) == expected_records and len(volumes) == config.expected_unique_volumes
    condition_counts = {
        condition: sum(row["condition"] == condition for row in rows)
        for condition in config.formal_conditions
    }
    complete = complete and all(
        count == config.expected_unique_volumes for count in condition_counts.values()
    )
    if not complete and not allow_incomplete:
        raise RuntimeError(
            "formal master ledger is incomplete: "
            f"records={len(rows)}/{expected_records}, volumes={len(volumes)}/"
            f"{config.expected_unique_volumes}, conditions={condition_counts}"
        )
    return sorted(rows, key=lambda row: (row["volume_id"], row["condition"]))


def _slice_diagnostic_columns(row: BenefitObservation, central_slices: int) -> dict[str, object]:
    values: dict[str, object] = {}
    by_position = list(row.slice_tta_diagnostics)
    for position in range(central_slices):
        diagnostic = by_position[position] if position < len(by_position) else {}
        values[f"slice_{position}_stopped_epoch"] = diagnostic.get("stopped_epoch", "")
        values[f"slice_{position}_final_validation_loss"] = diagnostic.get("validation_final", "")
    return values


def _total_epochs(row: BenefitObservation, central_slices: int) -> tuple[float | str, str]:
    if row.slice_tta_diagnostics:
        return (
            sum(item["stopped_epoch"] for item in row.slice_tta_diagnostics),
            "exact_slice_sum",
        )
    mean = row.tta_diagnostics.get("ttt_stopped_epoch_mean")
    if mean is None:
        return "", "unavailable"
    return mean * central_slices, "legacy_reconstructed_from_mean"


def flatten_observation(
    row: BenefitObservation,
    *,
    config: FormalConfig,
    study: StudyDefinition,
) -> dict[str, object]:
    conditions = {item.condition_id: item for item in study.conditions}
    condition = conditions[row.condition_id]
    total_epochs, epoch_source = _total_epochs(row, config.central_slices)
    recorded_backbone_digest = row.backbone_id.rsplit(":", 1)[-1]
    if len(recorded_backbone_digest) != 64:
        recorded_backbone_digest = ""
    value: dict[str, object] = {
        "volume_id": row.volume_id,
        "condition": row.condition_id,
        "record_status": "complete",
        "schema_version": row.schema_version,
        "backbone_id": row.backbone_id,
        "fixed_tta_id": row.fixed_tta_id,
        "feature_protocol_id": row.feature_protocol_id,
        "mask_seed": row.mask_seed
        if row.mask_seed is not None
        else stable_seed(study.acquisition_seed, row.volume_id, row.condition_id),
        "mask_seed_source": "recorded" if row.mask_seed is not None else "deterministic_recovery",
        "mask_family": condition.mask_family,
        "acceleration": condition.effective_acceleration,
        "acs_fraction": condition.acs_fraction,
        "central_slice_indices": ";".join(str(item) for item in row.central_slice_indices),
        "slice_index_status": "recorded" if row.central_slice_indices else "legacy_unavailable",
        "no_tta_psnr": row.baseline.psnr_db,
        "no_tta_ssim": row.baseline.ssim,
        "no_tta_nmse": row.baseline.nmse,
        "tta_psnr": row.adapted.psnr_db,
        "tta_ssim": row.adapted.ssim,
        "tta_nmse": row.adapted.nmse,
        "delta_psnr_db": row.delta_psnr_db,
        "delta_ssim": row.delta_ssim,
        "delta_nmse": row.delta_nmse,
        "tta_wall_clock_seconds": row.adaptation_seconds,
        "tta_total_epochs": total_epochs,
        "tta_total_epochs_source": epoch_source,
        "checkpoint_sha256": row.checkpoint_sha256 or recorded_backbone_digest,
        "checkpoint_sha256_source": (
            "schema_v2_provenance"
            if row.checkpoint_sha256
            else "recorded_backbone_id"
            if recorded_backbone_digest
            else "unavailable"
        ),
        "official_code_commit": row.official_code_commit or "",
        "experiment_code_commit": row.experiment_code_commit or "",
        "experiment_config_sha256": row.experiment_config_sha256 or "",
        "legacy_predictor_role": row.predictor_role,
    }
    value.update(_slice_diagnostic_columns(row, config.central_slices))
    value.update(row.features)
    value.update(row.analysis_features)
    value.update(row.tta_diagnostics)
    return value


def build_formal_records(
    ledgers: Sequence[Path | str],
    *,
    config: FormalConfig,
    study: StudyDefinition,
) -> tuple[list[dict[str, object]], dict[tuple[str, str], BenefitObservation]]:
    observations: dict[tuple[str, str], BenefitObservation] = {}
    for path in ledgers:
        for row in load_benefit_ledger(path):
            if row.condition_id not in config.formal_conditions:
                continue
            key = (row.volume_id, row.condition_id)
            if key in observations:
                raise ValueError(f"duplicate formal record across ledgers: {key}")
            observations[key] = row
    records = [
        flatten_observation(row, config=config, study=study)
        for _, row in sorted(observations.items())
    ]
    return records, observations


def merge_analysis_sidecars(
    records: list[dict[str, object]], sidecars: Sequence[Path | str]
) -> list[dict[str, object]]:
    by_key = {(str(row["volume_id"]), str(row["condition"])): row for row in records}
    seen: set[tuple[str, str, str]] = set()
    for path in sidecars:
        for item in load_csv(path):
            key = (item["volume_id"], item["condition"])
            if key not in by_key:
                raise ValueError(f"analysis sidecar references an unknown formal record: {key}")
            for name, raw_value in item.items():
                if not name.startswith("repair_") or raw_value == "":
                    continue
                identity = (*key, name)
                value = float(raw_value)
                if identity in seen:
                    raise ValueError(f"duplicate analysis sidecar value: {identity}")
                existing = by_key[key].get(name, "")
                if existing != "" and not np.isclose(float(existing), value, rtol=1e-7, atol=1e-12):
                    raise ValueError(f"analysis sidecar conflicts with ledger value: {identity}")
                by_key[key][name] = value
                seen.add(identity)
    return records


def expected_manifest_rows(
    observations: Mapping[tuple[str, str], BenefitObservation],
    *,
    config: FormalConfig,
    study: StudyDefinition,
) -> list[dict[str, object]]:
    anchor_ids = sorted(
        volume_id for volume_id, condition in observations if condition == config.anchor_condition
    )
    if len(anchor_ids) != config.expected_unique_volumes:
        raise ValueError(
            f"anchor condition has {len(anchor_ids)} unique volumes; "
            f"expected {config.expected_unique_volumes}"
        )
    conditions = {item.condition_id: item for item in study.conditions}
    rows: list[dict[str, object]] = []
    for volume_id in anchor_ids:
        for condition_id in config.formal_conditions:
            condition = conditions[condition_id]
            observation = observations.get((volume_id, condition_id))
            rows.append(
                {
                    "volume_id": volume_id,
                    "condition": condition_id,
                    "job_status": "completed_reusable" if observation else "missing_ttt_job",
                    "mask_seed": stable_seed(study.acquisition_seed, volume_id, condition_id),
                    "mask_family": condition.mask_family,
                    "acceleration": condition.effective_acceleration,
                    "acs_fraction": condition.acs_fraction,
                    "central_slices": config.central_slices,
                    "central_slice_indices": (
                        ";".join(str(item) for item in observation.central_slice_indices)
                        if observation is not None and observation.central_slice_indices
                        else ""
                    ),
                    "slice_index_status": (
                        "recorded"
                        if observation is not None and observation.central_slice_indices
                        else "legacy_or_pending"
                    ),
                }
            )
    return rows
