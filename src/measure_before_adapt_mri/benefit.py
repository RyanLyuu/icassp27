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
        return {
            "schema_version": 1,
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

    @classmethod
    def from_mapping(cls, value: object) -> BenefitObservation:
        if not isinstance(value, Mapping):
            raise TypeError("benefit ledger row must be a mapping")
        expected = {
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
        if set(value) != expected or value.get("schema_version") != 1:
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
                name: _finite(item, f"tta_diagnostics.{name}")
                for name, item in diagnostics.items()
            },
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
            raise ValueError(f"invalid benefit ledger row at line {line_number}: {error}") from error
    return validate_benefit_observations(rows)
