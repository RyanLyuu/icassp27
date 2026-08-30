"""Locked study definitions, predictor roles, and MRI probe splits."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import Tensor

from measure_before_adapt_mri.official_ttt import OfficialTTTConfig

__all__ = [
    "StudyCondition",
    "StudyDefinition",
    "assign_predictor_roles",
    "load_study_definition",
    "select_probe_mask",
    "stable_seed",
]


@dataclass(frozen=True, slots=True)
class StudyCondition:
    condition_id: str
    shift_family: str
    mask_family: str
    effective_acceleration: float
    acs_fraction: float

    def __post_init__(self) -> None:
        if not self.condition_id or not self.shift_family:
            raise ValueError("condition_id and shift_family must be non-empty")
        if self.mask_family not in {"variable_density_random", "jittered_equispaced"}:
            raise ValueError("unsupported mask_family")
        if not math.isfinite(self.effective_acceleration) or self.effective_acceleration < 1.0:
            raise ValueError("effective_acceleration must be finite and at least one")
        if not math.isfinite(self.acs_fraction) or not 0.0 < self.acs_fraction < 1.0:
            raise ValueError("acs_fraction must lie in (0, 1)")


@dataclass(frozen=True, slots=True)
class StudyDefinition:
    study_id: str
    backbone_id: str
    checkpoint_sha256: str | None
    public_tta_reference: str | None
    split_seed: str
    predictor_test_fraction: float
    acquisition_seed: int
    probe_fraction: float
    minimum_probe_lines: int
    conditions: tuple[StudyCondition, ...]
    official_tta: OfficialTTTConfig

    def __post_init__(self) -> None:
        if not self.study_id or not self.backbone_id or not self.split_seed:
            raise ValueError("study, backbone, and split identifiers must be non-empty")
        if self.checkpoint_sha256 is not None and (
            len(self.checkpoint_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.checkpoint_sha256)
        ):
            raise ValueError("checkpoint_sha256 must be a lowercase 64-character digest or null")
        if self.public_tta_reference is not None and not self.public_tta_reference.strip():
            raise ValueError("public_tta_reference must be non-empty or null")
        if not 0.0 < self.predictor_test_fraction < 1.0:
            raise ValueError("predictor_test_fraction must lie in (0, 1)")
        if not 0.0 < self.probe_fraction < 1.0:
            raise ValueError("probe_fraction must lie in (0, 1)")
        if self.minimum_probe_lines < 1:
            raise ValueError("minimum_probe_lines must be positive")
        if len(self.conditions) < 3:
            raise ValueError("LOSO study requires at least three conditions")
        if len({item.condition_id for item in self.conditions}) != len(self.conditions):
            raise ValueError("condition identifiers must be unique")
        if len({item.shift_family for item in self.conditions}) < 2:
            raise ValueError("LOSO study requires at least two shift families")


def stable_seed(base_seed: int, *parts: str) -> int:
    payload = "\0".join((str(base_seed), *parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63)


def assign_predictor_roles(
    volume_ids: list[str] | tuple[str, ...], *, seed: str, test_fraction: float
) -> dict[str, str]:
    ids = tuple(volume_ids)
    if len(ids) < 4 or len(ids) != len(set(ids)):
        raise ValueError("at least four unique volume IDs are required")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must lie in (0, 1)")
    ordered = sorted(
        ids, key=lambda item: hashlib.sha256(f"{seed}\0{item}".encode()).digest()
    )
    test_count = min(len(ids) - 1, max(1, round(len(ids) * test_fraction)))
    test_ids = set(ordered[:test_count])
    return {
        volume_id: "predictor_test" if volume_id in test_ids else "predictor_train"
        for volume_id in ids
    }


def select_probe_mask(
    acquired_mask: Tensor,
    *,
    acs_start: int,
    acs_stop: int,
    fraction: float,
    minimum_lines: int,
    seed: int,
) -> Tensor:
    """Select non-ACS acquired lines across four frequency bands."""

    if not isinstance(acquired_mask, Tensor) or acquired_mask.ndim != 1:
        raise ValueError("acquired_mask must be one-dimensional")
    if not bool(torch.all((acquired_mask == 0) | (acquired_mask == 1)).item()):
        raise ValueError("acquired_mask must be binary")
    acquired = acquired_mask.to(torch.bool).cpu()
    width = acquired.numel()
    if not 0 <= acs_start < acs_stop <= width:
        raise ValueError("invalid ACS interval")
    candidates = acquired.clone()
    candidates[acs_start:acs_stop] = False
    candidate_indices = torch.nonzero(candidates, as_tuple=False).flatten().numpy()
    desired = max(minimum_lines, round(len(candidate_indices) * fraction))
    if desired >= len(candidate_indices):
        raise ValueError("probe request leaves no non-ACS input measurements")
    coordinates = np.abs(np.linspace(-1.0, 1.0, width))
    bands = np.minimum((coordinates * 4).astype(np.int64), 3)
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for band in range(4):
        members = candidate_indices[bands[candidate_indices] == band]
        if len(members) == 0:
            continue
        count = min(len(members), max(1, round(desired * len(members) / len(candidate_indices))))
        selected.extend(rng.choice(members, size=count, replace=False).tolist())
    if len(selected) > desired:
        selected = rng.choice(np.asarray(selected), size=desired, replace=False).tolist()
    elif len(selected) < desired:
        remaining = np.asarray(sorted(set(candidate_indices.tolist()) - set(selected)))
        selected.extend(rng.choice(remaining, size=desired - len(selected), replace=False).tolist())
    probe = torch.zeros(width, dtype=torch.bool)
    probe[selected] = True
    return probe.to(acquired_mask.device)


def load_study_definition(path: Path | str) -> StudyDefinition:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("study config must be a schema_version 1 mapping")
    expected = {
        "schema_version",
        "study_id",
        "backbone_id",
        "checkpoint_sha256",
        "public_tta_reference",
        "split",
        "acquisition_seed",
        "probe",
        "conditions",
        "official_tta",
    }
    if set(value) != expected:
        raise ValueError("study config has missing or unsupported fields")
    split = value["split"]
    probe = value["probe"]
    official = value["official_tta"]
    if not isinstance(split, dict) or not isinstance(probe, dict) or not isinstance(official, dict):
        raise TypeError("split, probe, and official_tta must be mappings")
    if set(official) != {
        "procedure_id",
        "learning_rate",
        "max_epochs",
        "window_size",
        "validation_fraction",
        "seed",
    }:
        raise ValueError("official_tta has missing or unsupported fields")
    condition_values = value["conditions"]
    if not isinstance(condition_values, list):
        raise TypeError("conditions must be a list")
    conditions = tuple(
        StudyCondition(
            condition_id=str(item["id"]),
            shift_family=str(item["shift_family"]),
            mask_family=str(item["mask_family"]),
            effective_acceleration=float(item["effective_acceleration"]),
            acs_fraction=float(item["acs_fraction"]),
        )
        for item in condition_values
    )
    return StudyDefinition(
        study_id=str(value["study_id"]),
        backbone_id=str(value["backbone_id"]),
        checkpoint_sha256=(
            None if value["checkpoint_sha256"] is None else str(value["checkpoint_sha256"])
        ),
        public_tta_reference=(
            None
            if value["public_tta_reference"] is None
            else str(value["public_tta_reference"])
        ),
        split_seed=str(split["seed"]),
        predictor_test_fraction=float(split["predictor_test_fraction"]),
        acquisition_seed=int(value["acquisition_seed"]),
        probe_fraction=float(probe["fraction"]),
        minimum_probe_lines=int(probe["minimum_lines"]),
        conditions=conditions,
        official_tta=OfficialTTTConfig(
            procedure_id=str(official["procedure_id"]),
            learning_rate=float(official["learning_rate"]),
            max_epochs=int(official["max_epochs"]),
            window_size=int(official["window_size"]),
            validation_fraction=float(official["validation_fraction"]),
            seed=int(official["seed"]),
        ),
    )
