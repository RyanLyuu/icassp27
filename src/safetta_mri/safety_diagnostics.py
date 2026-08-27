"""Development-only diagnostics for the SafeTTA held-out measurement guard."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from math import isclose, isfinite
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator
from scipy.stats import spearmanr

__all__ = [
    "DIAGNOSTIC_COLUMNS",
    "SafetyDiagnosticRow",
    "build_safety_diagnostic_artifact",
    "publish_safety_diagnostics",
    "render_diagnostic_csv",
    "render_diagnostic_json",
    "summarize_safety_diagnostics",
    "validate_diagnostic_margins",
    "validate_diagnostic_rows",
    "validate_safety_diagnostic_artifact",
]

DIAGNOSTIC_COLUMNS = (
    "volume_id",
    "condition_id",
    "step",
    "guard_loss",
    "guard_score",
    "nmse",
    "psnr",
    "nmse_harm_delta",
    "raw_harm",
    "material_harm",
    "accepted",
)
_ARTIFACT_TYPE = "safetta_mri_safety_diagnostic_summary_v1"
_PHASE = "development_target_evaluation"
_SAFE_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")


@dataclass(frozen=True, slots=True)
class SafetyDiagnosticRow:
    """One baseline or candidate checkpoint evaluated against a development target."""

    volume_id: str
    condition_id: str
    step: int
    guard_loss: float
    guard_score: float
    nmse: float
    psnr: float
    nmse_harm_delta: float
    raw_harm: bool
    material_harm: bool
    accepted: bool


def _finite_real(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite real number")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a finite real number") from error
    if not isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    return normalized


def validate_diagnostic_margins(
    *,
    acceptance_margin: float,
    material_harm_margin: float,
    epsilon: float = 1e-12,
) -> tuple[float, float, float]:
    """Validate and normalize precommitted diagnostic thresholds."""

    acceptance = _finite_real(acceptance_margin, "acceptance_margin")
    material_harm = _finite_real(material_harm_margin, "material_harm_margin")
    denominator_epsilon = _finite_real(epsilon, "epsilon")
    if not 0.0 <= acceptance < 1.0:
        raise ValueError("acceptance_margin must be in [0, 1)")
    if material_harm < 0.0:
        raise ValueError("material_harm_margin must be nonnegative")
    if denominator_epsilon <= 0.0:
        raise ValueError("epsilon must be strictly positive")
    return acceptance, material_harm, denominator_epsilon


def _same_float(actual: float, expected: float) -> bool:
    return isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)


def validate_diagnostic_rows(
    rows: Sequence[SafetyDiagnosticRow],
    *,
    acceptance_margin: float,
    material_harm_margin: float,
    epsilon: float = 1e-12,
) -> tuple[SafetyDiagnosticRow, ...]:
    """Fail closed on malformed or internally inconsistent checkpoint rows."""

    acceptance, material_harm, denominator_epsilon = validate_diagnostic_margins(
        acceptance_margin=acceptance_margin,
        material_harm_margin=material_harm_margin,
        epsilon=epsilon,
    )
    normalized = tuple(rows)
    if not normalized:
        raise ValueError("diagnostic rows must not be empty")

    grouped: dict[tuple[str, str], list[SafetyDiagnosticRow]] = defaultdict(list)
    identities: set[tuple[str, str, int]] = set()
    for row in normalized:
        if not isinstance(row, SafetyDiagnosticRow):
            raise TypeError("every diagnostic row must be SafetyDiagnosticRow")
        if not isinstance(row.volume_id, str) or not row.volume_id.strip():
            raise ValueError("volume_id must be a non-empty string")
        if not isinstance(row.condition_id, str) or not row.condition_id.strip():
            raise ValueError("condition_id must be a non-empty string")
        if isinstance(row.step, bool) or not isinstance(row.step, int) or row.step < 0:
            raise ValueError("step must be a nonnegative integer")
        identity = (row.volume_id, row.condition_id, row.step)
        if identity in identities:
            raise ValueError(f"duplicate diagnostic row: {identity!r}")
        identities.add(identity)

        for name in ("guard_loss", "guard_score", "nmse", "psnr", "nmse_harm_delta"):
            _finite_real(getattr(row, name), name)
        if row.guard_loss < 0.0:
            raise ValueError("guard_loss must be nonnegative")
        if row.nmse < 0.0:
            raise ValueError("nmse must be nonnegative")
        for name in ("raw_harm", "material_harm", "accepted"):
            if not isinstance(getattr(row, name), bool):
                raise TypeError(f"{name} must be a boolean")
        grouped[(row.volume_id, row.condition_id)].append(row)

    for case, case_rows in grouped.items():
        steps = [row.step for row in case_rows]
        if steps != sorted(steps):
            raise ValueError(f"checkpoint steps must be monotonic for case {case!r}")
        baselines = [row for row in case_rows if row.step == 0]
        if len(baselines) != 1:
            raise ValueError(f"case {case!r} must contain exactly one step-zero baseline")
        if len(case_rows) < 2:
            raise ValueError(f"case {case!r} must contain at least one candidate checkpoint")
        baseline = baselines[0]
        if not _same_float(baseline.guard_score, 0.0):
            raise ValueError("step-zero guard_score must be zero")
        if not _same_float(baseline.nmse_harm_delta, 0.0):
            raise ValueError("step-zero nmse_harm_delta must be zero")
        if baseline.raw_harm or baseline.material_harm or baseline.accepted:
            raise ValueError("step-zero harm and acceptance flags must be false")

        for row in case_rows:
            if row.step == 0:
                continue
            expected_score = (baseline.guard_loss - row.guard_loss) / max(
                baseline.guard_loss,
                denominator_epsilon,
            )
            if not _same_float(row.guard_score, expected_score):
                raise ValueError("guard_score is inconsistent with the step-zero baseline")
            expected_delta = (row.nmse - baseline.nmse) / max(
                baseline.nmse,
                denominator_epsilon,
            )
            if not _same_float(row.nmse_harm_delta, expected_delta):
                raise ValueError("nmse_harm_delta is inconsistent with the step-zero baseline")
            expected_raw_harm = row.nmse > baseline.nmse
            if row.raw_harm is not expected_raw_harm:
                raise ValueError("raw_harm is inconsistent with baseline NMSE")
            expected_material_harm = row.nmse > baseline.nmse * (1.0 + material_harm)
            if row.material_harm is not expected_material_harm:
                raise ValueError("material_harm is inconsistent with baseline NMSE")
            expected_acceptance = row.guard_loss < baseline.guard_loss * (1.0 - acceptance)
            if row.accepted is not expected_acceptance:
                raise ValueError("accepted is inconsistent with the strict guard threshold")
    return normalized


def _spearman(candidates: Sequence[SafetyDiagnosticRow]) -> dict[str, Any]:
    n_candidates = len(candidates)
    scores = np.asarray([row.guard_score for row in candidates], dtype=np.float64)
    quality_changes = np.asarray(
        [-row.nmse_harm_delta for row in candidates],
        dtype=np.float64,
    )
    if n_candidates < 2:
        return {"value": None, "reason": "insufficient_candidates", "n": n_candidates}
    if np.unique(scores).size < 2:
        return {"value": None, "reason": "constant_guard_score", "n": n_candidates}
    if np.unique(quality_changes).size < 2:
        return {"value": None, "reason": "constant_true_quality_change", "n": n_candidates}
    statistic = float(spearmanr(scores, quality_changes).statistic)
    if not isfinite(statistic):
        raise RuntimeError("Spearman correlation unexpectedly produced a non-finite value")
    return {"value": statistic, "reason": None, "n": n_candidates}


def _midranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = average_rank
        start = end
    return ranks


def _harm_detection(candidates: Sequence[SafetyDiagnosticRow]) -> dict[str, Any]:
    safe = [not row.material_harm for row in candidates]
    safe_count = sum(safe)
    harm_count = len(candidates) - safe_count
    if safe_count == 0 or harm_count == 0:
        return {
            "auroc": None,
            "reason": "requires_safe_and_material_harm_classes",
            "safe_count": safe_count,
            "material_harm_count": harm_count,
        }
    ranks = _midranks([row.guard_score for row in candidates])
    positive_rank_sum = sum(rank for rank, is_safe in zip(ranks, safe, strict=True) if is_safe)
    auroc = (
        positive_rank_sum - safe_count * (safe_count + 1) / 2.0
    ) / (safe_count * harm_count)
    return {
        "auroc": float(auroc),
        "reason": None,
        "safe_count": safe_count,
        "material_harm_count": harm_count,
    }


def _acceptance(candidates: Sequence[SafetyDiagnosticRow]) -> dict[str, Any]:
    accepted = [row for row in candidates if row.accepted]
    rejected = [row for row in candidates if not row.accepted]
    false_acceptance_count = sum(row.material_harm for row in accepted)
    false_rejection_count = sum(not row.material_harm for row in rejected)
    false_acceptance = (
        false_acceptance_count / len(accepted) if accepted else None
    )
    false_rejection = (
        false_rejection_count / len(rejected) if rejected else None
    )
    return {
        "accepted_fraction": len(accepted) / len(candidates),
        "false_acceptance_numerator": false_acceptance_count,
        "false_acceptance_denominator": len(accepted),
        "false_acceptance_rate": false_acceptance,
        "false_acceptance_reason": None if accepted else "no_accepted_candidates",
        "false_rejection_numerator": false_rejection_count,
        "false_rejection_denominator": len(rejected),
        "false_rejection_rate": false_rejection,
        "false_rejection_reason": None if rejected else "no_rejected_candidates",
    }


def _utility(candidates: Sequence[SafetyDiagnosticRow]) -> dict[str, Any]:
    accepted_gains = [-row.nmse_harm_delta for row in candidates if row.accepted]
    all_positive_gain = sum(max(-row.nmse_harm_delta, 0.0) for row in candidates)
    retained_gain = (
        sum(max(gain, 0.0) for gain in accepted_gains) / all_positive_gain
        if all_positive_gain > 0.0
        else None
    )
    return {
        "mean_accepted_nmse_gain": (
            sum(accepted_gains) / len(accepted_gains) if accepted_gains else None
        ),
        "mean_accepted_nmse_gain_reason": None if accepted_gains else "no_accepted_candidates",
        "retained_positive_gain": retained_gain,
        "retained_positive_gain_reason": (
            None if all_positive_gain > 0.0 else "no_positive_candidate_gain"
        ),
    }


def _risk_coverage_curve(candidates: Sequence[SafetyDiagnosticRow]) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    for threshold in sorted({row.guard_score for row in candidates}, reverse=True):
        accepted = [row for row in candidates if row.guard_score >= threshold]
        points.append(
            {
                "threshold": threshold,
                "accepted": len(accepted),
                "coverage": len(accepted) / len(candidates),
                "material_harm_risk": sum(row.material_harm for row in accepted)
                / len(accepted),
                "mean_nmse_gain": sum(-row.nmse_harm_delta for row in accepted)
                / len(accepted),
            }
        )
    return points


def _aggregate(candidates: Sequence[SafetyDiagnosticRow]) -> dict[str, Any]:
    case_ids = {(row.volume_id, row.condition_id) for row in candidates}
    return {
        "counts": {
            "volumes": len({row.volume_id for row in candidates}),
            "cases": len(case_ids),
            "candidates": len(candidates),
            "accepted": sum(row.accepted for row in candidates),
            "rejected": sum(not row.accepted for row in candidates),
            "material_harm": sum(row.material_harm for row in candidates),
        },
        "association": {"spearman": _spearman(candidates)},
        "harm_detection": _harm_detection(candidates),
        "acceptance": _acceptance(candidates),
        "utility": _utility(candidates),
        "risk_coverage": _risk_coverage_curve(candidates),
    }


def summarize_safety_diagnostics(
    rows: Sequence[SafetyDiagnosticRow],
    *,
    acceptance_margin: float,
    material_harm_margin: float = 0.10,
    epsilon: float = 1e-12,
) -> dict[str, Any]:
    """Summarize candidate-level guard validity overall and by condition."""

    validated = validate_diagnostic_rows(
        rows,
        acceptance_margin=acceptance_margin,
        material_harm_margin=material_harm_margin,
        epsilon=epsilon,
    )
    candidates = tuple(row for row in validated if row.step != 0)
    summary = _aggregate(candidates)
    summary["by_condition"] = {
        condition: _aggregate(
            tuple(row for row in candidates if row.condition_id == condition)
        )
        for condition in sorted({row.condition_id for row in candidates})
    }
    return summary


def render_diagnostic_csv(rows: Sequence[SafetyDiagnosticRow]) -> bytes:
    """Render rows in canonical identity order with a fixed header."""

    ordered = sorted(rows, key=lambda row: (row.volume_id, row.condition_id, row.step))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=DIAGNOSTIC_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(asdict(row) for row in ordered)
    return output.getvalue().encode("utf-8")


def render_diagnostic_json(artifact: Mapping[str, object]) -> bytes:
    """Render deterministic finite JSON bytes."""

    try:
        rendered = json.dumps(
            artifact,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("diagnostic artifact must contain only finite JSON values") from error
    return (rendered + "\n").encode("utf-8")


def _utc_timestamp(value: datetime) -> str:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError("created_at_utc must be a timezone-aware datetime")
    if value.utcoffset() != UTC.utcoffset(value):
        raise ValueError("created_at_utc must use UTC")
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def build_safety_diagnostic_artifact(
    rows: Sequence[SafetyDiagnosticRow],
    *,
    analysis_id: str,
    created_at_utc: datetime,
    acceptance_margin: float,
    material_harm_margin: float = 0.10,
    epsilon: float = 1e-12,
) -> dict[str, object]:
    """Build a self-bound development diagnostic summary artifact."""

    if not isinstance(analysis_id, str) or _SAFE_IDENTIFIER.fullmatch(analysis_id) is None:
        raise ValueError("analysis_id must be a safe non-empty identifier")
    acceptance, material_harm, denominator_epsilon = validate_diagnostic_margins(
        acceptance_margin=acceptance_margin,
        material_harm_margin=material_harm_margin,
        epsilon=epsilon,
    )
    validated = validate_diagnostic_rows(
        rows,
        acceptance_margin=acceptance,
        material_harm_margin=material_harm,
        epsilon=denominator_epsilon,
    )
    rows_bytes = render_diagnostic_csv(validated)
    return {
        "schema_version": 1,
        "artifact_type": _ARTIFACT_TYPE,
        "analysis_id": analysis_id,
        "created_at_utc": _utc_timestamp(created_at_utc),
        "phase": _PHASE,
        "acceptance_margin": acceptance,
        "material_harm_margin": material_harm,
        "epsilon": denominator_epsilon,
        "input": {
            "rows_sha256": hashlib.sha256(rows_bytes).hexdigest(),
            "row_count": len(validated),
        },
        "summary": summarize_safety_diagnostics(
            validated,
            acceptance_margin=acceptance,
            material_harm_margin=material_harm,
            epsilon=denominator_epsilon,
        ),
    }


def _default_schema_path() -> Path:
    return Path(__file__).resolve().parents[2] / "schemas" / "safety_diagnostic_summary.schema.json"


def validate_safety_diagnostic_artifact(
    artifact: Mapping[str, object],
    *,
    rows: Sequence[SafetyDiagnosticRow] | None = None,
    schema_path: Path | str | None = None,
) -> None:
    """Validate schema and, when available, recompute every row-derived binding."""

    if not isinstance(artifact, Mapping):
        raise TypeError("artifact must be a mapping")
    render_diagnostic_json(artifact)
    resolved_schema = _default_schema_path() if schema_path is None else Path(schema_path)
    schema = json.loads(resolved_schema.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(artifact)

    try:
        created_at = datetime.fromisoformat(str(artifact["created_at_utc"]))
    except ValueError as error:
        raise ValueError("created_at_utc must be valid ISO-8601") from error
    if created_at.tzinfo is None or created_at.utcoffset() != UTC.utcoffset(created_at):
        raise ValueError("created_at_utc must use UTC")

    if rows is None:
        return
    acceptance = float(artifact["acceptance_margin"])
    material_harm = float(artifact["material_harm_margin"])
    denominator_epsilon = float(artifact["epsilon"])
    validated = validate_diagnostic_rows(
        rows,
        acceptance_margin=acceptance,
        material_harm_margin=material_harm,
        epsilon=denominator_epsilon,
    )
    input_binding = artifact["input"]
    if not isinstance(input_binding, Mapping):
        raise ValueError("input binding must be a mapping")
    rows_bytes = render_diagnostic_csv(validated)
    if input_binding.get("row_count") != len(validated):
        raise ValueError("artifact row_count does not match diagnostic rows")
    if input_binding.get("rows_sha256") != hashlib.sha256(rows_bytes).hexdigest():
        raise ValueError("artifact rows_sha256 does not match diagnostic rows")
    expected_summary = summarize_safety_diagnostics(
        validated,
        acceptance_margin=acceptance,
        material_harm_margin=material_harm,
        epsilon=denominator_epsilon,
    )
    if artifact.get("summary") != expected_summary:
        raise ValueError("artifact summary does not match recomputed diagnostic statistics")


def _write_temp(path: Path, payload: bytes) -> Path:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def publish_safety_diagnostics(
    artifact: Mapping[str, object],
    *,
    rows: Sequence[SafetyDiagnosticRow],
    summary_path: Path | str,
    rows_path: Path | str,
    schema_path: Path | str | None = None,
) -> None:
    """Validate and exclusively publish a bound JSON/CSV pair."""

    summary_target = Path(summary_path)
    rows_target = Path(rows_path)
    if summary_target == rows_target:
        raise ValueError("summary_path and rows_path must be distinct")
    for target in (summary_target, rows_target):
        if not target.parent.is_dir():
            raise FileNotFoundError(target.parent)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)

    validate_safety_diagnostic_artifact(artifact, rows=rows, schema_path=schema_path)
    payloads = (
        (summary_target, render_diagnostic_json(artifact)),
        (rows_target, render_diagnostic_csv(rows)),
    )
    temporaries: list[Path] = []
    published: list[Path] = []
    try:
        temporaries = [_write_temp(target, payload) for target, payload in payloads]
        for temporary, (target, _payload) in zip(temporaries, payloads, strict=True):
            os.link(temporary, target)
            published.append(target)
        for target, payload in payloads:
            if target.read_bytes() != payload:
                raise OSError(f"published diagnostic artifact failed byte verification: {target.name}")
    except Exception:
        for target in reversed(published):
            target.unlink(missing_ok=True)
        raise
    finally:
        for temporary in temporaries:
            temporary.unlink(missing_ok=True)
