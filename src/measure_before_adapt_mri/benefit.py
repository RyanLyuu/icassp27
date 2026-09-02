"""Volume-level data contract for pre-adaptation benefit prediction.

The ledger deliberately separates test-time observable features from oracle
outcomes.  Features are computed before fixed TTA runs; fully sampled targets
enter only when baseline and adapted metrics are attached offline.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Literal

__all__ = [
    "BenefitObservation",
    "ReconstructionMetrics",
    "load_benefit_ledger",
    "validate_benefit_observations",
    "write_benefit_ledger",
]

PredictorRole = Literal["predictor_train", "predictor_test"]

_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_FEATURE_NAME = re.compile(r"[a-z][a-z0-9_]{0,95}")


def _identifier(value: object, field: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"{field} must be a path-free identifier")
    return value


def _finite(value: object, field: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{field} must be a finite real number")
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise TypeError(f"{field} must be a finite real number") from error
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise ValueError(f"{field} must be finite and at least {minimum}")
    return result


def _optional_digest(value: object, field: str) -> str | None:
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest or null")
    return value


def _optional_commit(value: object, field: str) -> str | None:
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or not 7 <= len(value) <= 64
        or any(character not in "0123456789abcdef" for character in value.lower())
    ):
        raise ValueError(f"{field} must be a hexadecimal git commit or null")
    return value.lower()


@dataclass(frozen=True, slots=True)
class ReconstructionMetrics:
    """Oracle volume metrics, unavailable to the deployed predictor."""

    nmse: float
    psnr_db: float
    ssim: float

    def __post_init__(self) -> None:
        nmse = _finite(self.nmse, "nmse", minimum=0.0)
        if nmse <= 0.0:
            raise ValueError("nmse must be strictly positive for relative-benefit analysis")
        _finite(self.psnr_db, "psnr_db")
        ssim = _finite(self.ssim, "ssim")
        if not -1.0 <= ssim <= 1.0:
            raise ValueError("ssim must lie in [-1, 1]")

    @classmethod
    def from_mapping(cls, value: object, field: str) -> ReconstructionMetrics:
        if not isinstance(value, Mapping) or set(value) != {"nmse", "psnr_db", "ssim"}:
            raise ValueError(f"{field} must contain exactly nmse, psnr_db, and ssim")
        return cls(
            nmse=_finite(value["nmse"], f"{field}.nmse"),
            psnr_db=_finite(value["psnr_db"], f"{field}.psnr_db"),
            ssim=_finite(value["ssim"], f"{field}.ssim"),
        )


@dataclass(frozen=True, slots=True)
class BenefitObservation:
    """One volume under one shift after repetitions have been aggregated.

    Positive ``relative_nmse_benefit`` means that fixed TTA improved NMSE.
    The predictor may consume only ``features`` and the declared acquisition
    identifiers; baseline/adapted metrics are oracle labels used offline.
    """

    volume_id: str
    condition_id: str
    shift_family: str
    predictor_role: PredictorRole
    backbone_id: str
    fixed_tta_id: str
    feature_protocol_id: str
    features: Mapping[str, float]
    baseline: ReconstructionMetrics
    adapted: ReconstructionMetrics
    adaptation_seconds: float
    tta_diagnostics: Mapping[str, float] = dataclass_field(default_factory=dict)
    mask_seed: int | None = None
    central_slice_indices: tuple[int, ...] = ()
    checkpoint_sha256: str | None = None
    official_code_commit: str | None = None
    experiment_code_commit: str | None = None
    experiment_config_sha256: str | None = None
    slice_tta_diagnostics: tuple[Mapping[str, float], ...] = ()
    analysis_features: Mapping[str, float] = dataclass_field(default_factory=dict)
    schema_version: int = 2

    def __post_init__(self) -> None:
        for value, field in (
            (self.volume_id, "volume_id"),
            (self.condition_id, "condition_id"),
            (self.shift_family, "shift_family"),
            (self.backbone_id, "backbone_id"),
            (self.fixed_tta_id, "fixed_tta_id"),
            (self.feature_protocol_id, "feature_protocol_id"),
        ):
            _identifier(value, field)
        if self.predictor_role not in ("predictor_train", "predictor_test"):
            raise ValueError("predictor_role must be predictor_train or predictor_test")
        if not isinstance(self.features, Mapping) or not self.features:
            raise ValueError("features must be a non-empty mapping")
        normalized: dict[str, float] = {}
        for name, value in self.features.items():
            if not isinstance(name, str) or _FEATURE_NAME.fullmatch(name) is None:
                raise ValueError(f"invalid feature name: {name!r}")
            normalized[name] = _finite(value, f"features.{name}")
        object.__setattr__(self, "features", normalized)
        if not isinstance(self.baseline, ReconstructionMetrics):
            raise TypeError("baseline must be ReconstructionMetrics")
        if not isinstance(self.adapted, ReconstructionMetrics):
            raise TypeError("adapted must be ReconstructionMetrics")
        _finite(self.adaptation_seconds, "adaptation_seconds", minimum=0.0)
        diagnostics: dict[str, float] = {}
        for name, value in self.tta_diagnostics.items():
            if not isinstance(name, str) or _FEATURE_NAME.fullmatch(name) is None:
                raise ValueError(f"invalid TTA diagnostic name: {name!r}")
            diagnostics[name] = _finite(value, f"tta_diagnostics.{name}")
        object.__setattr__(self, "tta_diagnostics", diagnostics)
        if self.schema_version not in (1, 2):
            raise ValueError("schema_version must be 1 or 2")
        if self.mask_seed is not None and (
            isinstance(self.mask_seed, bool)
            or not isinstance(self.mask_seed, int)
            or self.mask_seed < 0
        ):
            raise ValueError("mask_seed must be a non-negative integer or null")
        indices = tuple(self.central_slice_indices)
        if any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in indices
        ):
            raise ValueError("central_slice_indices must contain non-negative integers")
        if indices and len(indices) != len(set(indices)):
            raise ValueError("central_slice_indices must be unique")
        object.__setattr__(self, "central_slice_indices", indices)
        object.__setattr__(
            self, "checkpoint_sha256", _optional_digest(self.checkpoint_sha256, "checkpoint_sha256")
        )
        for field in ("official_code_commit", "experiment_code_commit"):
            object.__setattr__(self, field, _optional_commit(getattr(self, field), field))
        object.__setattr__(
            self,
            "experiment_config_sha256",
            _optional_digest(self.experiment_config_sha256, "experiment_config_sha256"),
        )
        slice_diagnostics: list[dict[str, float]] = []
        for slice_index, values in enumerate(self.slice_tta_diagnostics):
            if not isinstance(values, Mapping):
                raise TypeError("slice_tta_diagnostics entries must be mappings")
            normalized_slice: dict[str, float] = {}
            for name, value in values.items():
                if not isinstance(name, str) or _FEATURE_NAME.fullmatch(name) is None:
                    raise ValueError(f"invalid slice TTA diagnostic name: {name!r}")
                normalized_slice[name] = _finite(
                    value, f"slice_tta_diagnostics[{slice_index}].{name}"
                )
            slice_diagnostics.append(normalized_slice)
        if slice_diagnostics and indices and len(slice_diagnostics) != len(indices):
            raise ValueError("slice diagnostics must align with central_slice_indices")
        object.__setattr__(self, "slice_tta_diagnostics", tuple(slice_diagnostics))
        analysis_features: dict[str, float] = {}
        for name, value in self.analysis_features.items():
            if not isinstance(name, str) or _FEATURE_NAME.fullmatch(name) is None:
                raise ValueError(f"invalid analysis feature name: {name!r}")
            analysis_features[name] = _finite(value, f"analysis_features.{name}")
        object.__setattr__(self, "analysis_features", analysis_features)
        if self.schema_version == 1 and any(
            (
                self.mask_seed is not None,
                bool(indices),
                self.checkpoint_sha256 is not None,
                self.official_code_commit is not None,
                self.experiment_code_commit is not None,
                self.experiment_config_sha256 is not None,
                bool(slice_diagnostics),
                bool(analysis_features),
            )
        ):
            raise ValueError("schema_version 1 cannot carry schema_version 2 provenance")

    @property
    def relative_nmse_benefit(self) -> float:
        """Return ``(NMSE_baseline - NMSE_adapted) / NMSE_baseline``."""

        return (self.baseline.nmse - self.adapted.nmse) / self.baseline.nmse

    @property
    def delta_psnr_db(self) -> float:
        return self.adapted.psnr_db - self.baseline.psnr_db

    @property
    def delta_ssim(self) -> float:
        return self.adapted.ssim - self.baseline.ssim

    @property
    def delta_nmse(self) -> float:
        """Return ``NMSE_TTA - NMSE_No-TTA``; negative values are improvements."""

        return self.adapted.nmse - self.baseline.nmse

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": self.schema_version,
            "volume_id": self.volume_id,
            "condition_id": self.condition_id,
            "shift_family": self.shift_family,
            "predictor_role": self.predictor_role,
            "backbone_id": self.backbone_id,
            "fixed_tta_id": self.fixed_tta_id,
            "feature_protocol_id": self.feature_protocol_id,
            "features": dict(sorted(self.features.items())),
            "baseline": asdict(self.baseline),
            "adapted": asdict(self.adapted),
            "adaptation_seconds": float(self.adaptation_seconds),
            "tta_diagnostics": dict(sorted(self.tta_diagnostics.items())),
            "oracle_targets": {
                "relative_nmse_benefit": self.relative_nmse_benefit,
                "delta_nmse": self.delta_nmse,
                "delta_psnr_db": self.delta_psnr_db,
                "delta_ssim": self.delta_ssim,
            },
        }
        if self.schema_version == 2:
            payload.update(
                {
                    "mask_seed": self.mask_seed,
                    "central_slice_indices": list(self.central_slice_indices),
                    "checkpoint_sha256": self.checkpoint_sha256,
                    "official_code_commit": self.official_code_commit,
                    "experiment_code_commit": self.experiment_code_commit,
                    "experiment_config_sha256": self.experiment_config_sha256,
                    "slice_tta_diagnostics": [
                        dict(sorted(values.items())) for values in self.slice_tta_diagnostics
                    ],
                    "analysis_features": dict(sorted(self.analysis_features.items())),
                }
            )
        return payload

    @classmethod
    def from_mapping(cls, value: object) -> BenefitObservation:
        if not isinstance(value, Mapping):
            raise TypeError("benefit ledger row must be a mapping")
        expected_v1 = {
            "schema_version",
            "volume_id",
            "condition_id",
            "shift_family",
            "predictor_role",
            "backbone_id",
            "fixed_tta_id",
            "feature_protocol_id",
            "features",
            "baseline",
            "adapted",
            "adaptation_seconds",
            "tta_diagnostics",
            "oracle_targets",
        }
        schema_version = value.get("schema_version")
        expected_v2 = expected_v1 | {
            "mask_seed",
            "central_slice_indices",
            "checkpoint_sha256",
            "official_code_commit",
            "experiment_code_commit",
            "experiment_config_sha256",
            "slice_tta_diagnostics",
            "analysis_features",
        }
        expected = expected_v1 if schema_version == 1 else expected_v2
        if schema_version not in (1, 2) or set(value) != expected:
            raise ValueError("benefit ledger row has unsupported schema fields or version")
        features = value["features"]
        if not isinstance(features, Mapping):
            raise TypeError("features must be a mapping")
        diagnostics = value["tta_diagnostics"]
        if not isinstance(diagnostics, Mapping):
            raise TypeError("tta_diagnostics must be a mapping")
        row = cls(
            volume_id=value["volume_id"],  # type: ignore[arg-type]
            condition_id=value["condition_id"],  # type: ignore[arg-type]
            shift_family=value["shift_family"],  # type: ignore[arg-type]
            predictor_role=value["predictor_role"],  # type: ignore[arg-type]
            backbone_id=value["backbone_id"],  # type: ignore[arg-type]
            fixed_tta_id=value["fixed_tta_id"],  # type: ignore[arg-type]
            feature_protocol_id=value["feature_protocol_id"],  # type: ignore[arg-type]
            features={name: _finite(item, f"features.{name}") for name, item in features.items()},  # type: ignore[misc]
            baseline=ReconstructionMetrics.from_mapping(value["baseline"], "baseline"),
            adapted=ReconstructionMetrics.from_mapping(value["adapted"], "adapted"),
            adaptation_seconds=_finite(value["adaptation_seconds"], "adaptation_seconds"),
            tta_diagnostics={
                name: _finite(item, f"tta_diagnostics.{name}") for name, item in diagnostics.items()
            },
            mask_seed=value.get("mask_seed"),  # type: ignore[arg-type]
            central_slice_indices=tuple(value.get("central_slice_indices", ())),  # type: ignore[arg-type]
            checkpoint_sha256=value.get("checkpoint_sha256"),  # type: ignore[arg-type]
            official_code_commit=value.get("official_code_commit"),  # type: ignore[arg-type]
            experiment_code_commit=value.get("experiment_code_commit"),  # type: ignore[arg-type]
            experiment_config_sha256=value.get("experiment_config_sha256"),  # type: ignore[arg-type]
            slice_tta_diagnostics=tuple(value.get("slice_tta_diagnostics", ())),  # type: ignore[arg-type]
            analysis_features=value.get("analysis_features", {}),  # type: ignore[arg-type]
            schema_version=int(schema_version),
        )
        targets = value["oracle_targets"]
        if not isinstance(targets, Mapping):
            raise TypeError("oracle_targets must be a mapping")
        expected_targets = {
            "relative_nmse_benefit": row.relative_nmse_benefit,
            "delta_nmse": row.delta_nmse,
            "delta_psnr_db": row.delta_psnr_db,
            "delta_ssim": row.delta_ssim,
        }
        if set(targets) != set(expected_targets):
            raise ValueError("oracle_targets has unsupported fields")
        for name, expected_value in expected_targets.items():
            actual = _finite(targets[name], f"oracle_targets.{name}")
            if not math.isclose(actual, expected_value, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"oracle_targets.{name} is inconsistent with metrics")
        return row


def validate_benefit_observations(
    observations: Iterable[BenefitObservation],
) -> tuple[BenefitObservation, ...]:
    """Validate one coherent, volume-level benefit study."""

    rows = tuple(observations)
    if not rows:
        raise ValueError("benefit study must contain at least one observation")
    if any(not isinstance(row, BenefitObservation) for row in rows):
        raise TypeError("all benefit study rows must be BenefitObservation")
    identities = [(row.volume_id, row.condition_id, row.predictor_role) for row in rows]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate volume/condition/predictor-role observations are forbidden")
    feature_sets = {tuple(sorted(row.features)) for row in rows}
    if len(feature_sets) != 1:
        raise ValueError("every observation must use the same feature schema")
    for field in ("backbone_id", "fixed_tta_id", "feature_protocol_id"):
        values = {getattr(row, field) for row in rows}
        if len(values) != 1:
            raise ValueError(f"all observations must use one fixed {field}")
    return rows


def write_benefit_ledger(path: Path | str, observations: Iterable[BenefitObservation]) -> None:
    rows = validate_benefit_observations(observations)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(row.to_dict(), sort_keys=True, allow_nan=False) + "\n" for row in rows
    )
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    finally:
        if temporary_name is not None and Path(temporary_name).exists():
            Path(temporary_name).unlink()


def load_benefit_ledger(path: Path | str) -> tuple[BenefitObservation, ...]:
    source = Path(path)
    rows: list[BenefitObservation] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
            rows.append(BenefitObservation.from_mapping(value))
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError(
                f"invalid benefit ledger row at line {line_number}: {error}"
            ) from error
    return validate_benefit_observations(rows)
