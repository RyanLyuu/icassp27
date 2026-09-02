"""Strict configuration contract for the formal experiment suite."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True, slots=True)
class FormalConfig:
    study_config: Path
    formal_conditions: tuple[str, ...]
    anchor_condition: str
    expected_unique_volumes: int
    central_slices: int
    target: str
    beneficial_threshold_db: float
    harmful_threshold_db: float
    ridge_penalty: float
    n_splits: int
    prediction_seed: int
    bootstrap_replicates: int
    bootstrap_seed: int
    random_repetitions: int
    selective_seed: int
    selective_thresholds_db: tuple[float, ...]
    exploratory_reference_ledger: Path
    output_root: Path

    def __post_init__(self) -> None:
        if len(self.formal_conditions) != 3 or len(set(self.formal_conditions)) != 3:
            raise ValueError("formal_conditions must contain exactly three unique conditions")
        if self.anchor_condition not in self.formal_conditions:
            raise ValueError("anchor_condition must be one of formal_conditions")
        if self.expected_unique_volumes < self.n_splits:
            raise ValueError("expected_unique_volumes must be at least n_splits")
        if self.central_slices != 5:
            raise ValueError("formal protocol locks exactly five central slices")
        if self.target != "delta_psnr_db":
            raise ValueError("formal primary target must be delta_psnr_db")
        if self.harmful_threshold_db >= self.beneficial_threshold_db:
            raise ValueError("harmful threshold must be below beneficial threshold")
        if self.ridge_penalty != 1.0:
            raise ValueError("formal Ridge L2 penalty is locked to 1.0")
        if self.n_splits != 5:
            raise ValueError("formal prediction protocol requires five folds")
        if self.bootstrap_replicates != 5000:
            raise ValueError("formal confidence intervals require 5000 bootstrap replicates")
        if self.random_repetitions < 1000:
            raise ValueError("selective random baseline requires at least 1000 repetitions")


def _path(root: Path, value: object, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty path")
    candidate = Path(value)
    return candidate if candidate.is_absolute() else root / candidate


def load_formal_config(path: Path | str) -> FormalConfig:
    source = Path(path).resolve(strict=True)
    value = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("formal config must be a schema_version 1 mapping")
    expected = {
        "schema_version",
        "study_config",
        "formal_conditions",
        "anchor_condition",
        "expected_unique_volumes",
        "central_slices",
        "target",
        "beneficial_threshold_db",
        "harmful_threshold_db",
        "prediction",
        "bootstrap",
        "selective_tta",
        "exploratory_reference_ledger",
        "output_root",
    }
    if set(value) != expected:
        raise ValueError("formal config has missing or unsupported fields")
    prediction = value["prediction"]
    bootstrap = value["bootstrap"]
    selective = value["selective_tta"]
    if not all(isinstance(item, dict) for item in (prediction, bootstrap, selective)):
        raise TypeError("prediction, bootstrap, and selective_tta must be mappings")
    if prediction.get("model") != "ridge":
        raise ValueError("formal prediction model must be ridge")
    repository = source.parents[1]
    return FormalConfig(
        study_config=_path(repository, value["study_config"], "study_config"),
        formal_conditions=tuple(str(item) for item in value["formal_conditions"]),
        anchor_condition=str(value["anchor_condition"]),
        expected_unique_volumes=int(value["expected_unique_volumes"]),
        central_slices=int(value["central_slices"]),
        target=str(value["target"]),
        beneficial_threshold_db=float(value["beneficial_threshold_db"]),
        harmful_threshold_db=float(value["harmful_threshold_db"]),
        ridge_penalty=float(prediction["l2_penalty"]),
        n_splits=int(prediction["n_splits"]),
        prediction_seed=int(prediction["seed"]),
        bootstrap_replicates=int(bootstrap["replicates"]),
        bootstrap_seed=int(bootstrap["seed"]),
        random_repetitions=int(selective["random_repetitions"]),
        selective_seed=int(selective["seed"]),
        selective_thresholds_db=tuple(float(item) for item in selective["thresholds_db"]),
        exploratory_reference_ledger=_path(
            repository,
            value["exploratory_reference_ledger"],
            "exploratory_reference_ledger",
        ),
        output_root=_path(repository, value["output_root"], "output_root"),
    )
