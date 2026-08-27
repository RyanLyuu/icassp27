"""Post-adaptation development evaluation for SafeTTA checkpoint traces."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from itertools import pairwise
from math import isclose, isfinite

import torch
from torch import Tensor

from safetta_mri.adaptation import GuardedAdaptationResult
from safetta_mri.metrics import nmse, psnr
from safetta_mri.safety_diagnostics import (
    SafetyDiagnosticRow,
    validate_diagnostic_margins,
    validate_diagnostic_rows,
)

__all__ = [
    "DiagnosticPhase",
    "diagnostic_rows_from_observations",
    "evaluate_completed_adaptation",
    "validate_adaptation_trace",
]

ReconstructionCallback = Callable[[Tensor], Tensor]
_OBSERVATION_FIELDS = frozenset(
    {
        "phase",
        "volume_id",
        "condition_id",
        "step",
        "guard_loss",
        "nmse",
        "psnr",
    }
)


class DiagnosticPhase(StrEnum):
    """Explicit boundary for target-bearing development evaluation."""

    DEVELOPMENT_TARGET_EVALUATION = "development_target_evaluation"


def _same_float(actual: float, expected: float) -> bool:
    return isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)


def _validate_base_latent(base_latent: Tensor) -> None:
    if not isinstance(base_latent, Tensor) or base_latent.ndim != 1:
        raise ValueError("base_latent must be a one-dimensional tensor")
    if not base_latent.dtype.is_floating_point:
        raise TypeError("base_latent must contain real floating-point values")
    if not bool(torch.isfinite(base_latent).all().item()):
        raise ValueError("base_latent must contain only finite values")


def validate_adaptation_trace(
    result: GuardedAdaptationResult,
    *,
    base_latent: Tensor,
) -> None:
    """Verify tensor checkpoints agree exactly with the JSON-safe scalar history."""

    if not isinstance(result, GuardedAdaptationResult):
        raise TypeError("result must be GuardedAdaptationResult")
    _validate_base_latent(base_latent)
    if not result.checkpoints:
        raise ValueError("adaptation trace must contain checkpoints")

    steps = [checkpoint.step for checkpoint in result.checkpoints]
    if steps[0] != 0 or any(right <= left for left, right in pairwise(steps)):
        raise ValueError("adaptation checkpoint steps must start at zero and increase strictly")
    if steps[-1] > result.steps_completed:
        raise ValueError("adaptation checkpoint step exceeds steps_completed")

    scalar_checkpoints = tuple(record for record in result.history if record.guard_loss is not None)
    if len(scalar_checkpoints) != len(result.checkpoints):
        raise ValueError("checkpoint trace does not match scalar history length")
    for checkpoint, record in zip(result.checkpoints, scalar_checkpoints, strict=True):
        if checkpoint.step != record.step:
            raise ValueError("checkpoint step does not match scalar history")
        if record.guard_loss is None or not _same_float(checkpoint.guard_loss, record.guard_loss):
            raise ValueError("checkpoint guard loss does not match scalar history")
        if checkpoint.accepted_checkpoint is not record.accepted_checkpoint:
            raise ValueError("checkpoint acceptance does not match scalar history")
        if not isfinite(checkpoint.guard_loss) or checkpoint.guard_loss < 0.0:
            raise ValueError("checkpoint guard loss must be finite and nonnegative")
        residual = checkpoint.residual
        if not isinstance(residual, Tensor) or residual.shape != base_latent.shape:
            raise ValueError("checkpoint residual shape must match base_latent")
        if residual.dtype != base_latent.dtype or residual.device != base_latent.device:
            raise ValueError("checkpoint residual dtype and device must match base_latent")
        if residual.requires_grad or residual.grad_fn is not None:
            raise ValueError("checkpoint residual must be detached")
        if not bool(torch.isfinite(residual).all().item()):
            raise ValueError("checkpoint residual must contain only finite values")

    baseline = result.checkpoints[0]
    if not torch.equal(baseline.residual, torch.zeros_like(base_latent)):
        raise ValueError("step-zero checkpoint residual must be zero")
    if not _same_float(baseline.guard_loss, result.baseline_guard_loss):
        raise ValueError("step-zero guard loss must match result baseline_guard_loss")

    selected = next(
        (checkpoint for checkpoint in result.checkpoints if checkpoint.step == result.selected_step),
        None,
    )
    if selected is None:
        raise ValueError("selected_step must identify a retained checkpoint")
    if not torch.equal(selected.residual, result.selected_residual):
        raise ValueError("selected residual must match the retained selected checkpoint")
    if not torch.equal(base_latent + result.selected_residual, result.selected_latent):
        raise ValueError("selected_latent must equal base_latent plus selected_residual")


def _validate_target(target: Tensor) -> None:
    if not isinstance(target, Tensor) or target.ndim != 3:
        raise ValueError("target must be one explicit (S, H, W) volume tensor")
    if target.numel() == 0:
        raise ValueError("target volume must not be empty")
    if not (target.dtype.is_floating_point or target.dtype.is_complex):
        raise TypeError("target must contain real or complex floating-point values")
    if not bool(torch.isfinite(target).all().item()):
        raise ValueError("target must contain only finite values")


def _validate_reconstruction(reconstruction: Tensor, target: Tensor) -> None:
    if not isinstance(reconstruction, Tensor):
        raise TypeError("reconstruction callback must return a tensor")
    if reconstruction.shape != target.shape:
        raise ValueError("reconstruction shape must exactly match the target volume")
    if reconstruction.device != target.device:
        raise ValueError("reconstruction and target must be on the same device")
    if not (reconstruction.dtype.is_floating_point or reconstruction.dtype.is_complex):
        raise TypeError("reconstruction must contain real or complex floating-point values")
    if not bool(torch.isfinite(reconstruction).all().item()):
        raise ValueError("reconstruction must contain only finite values")


def _observation_float(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"observation {name} must be a finite real number")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"observation {name} must be a finite real number") from error
    if not isfinite(normalized):
        raise ValueError(f"observation {name} must be finite")
    return normalized


def diagnostic_rows_from_observations(
    observations: Sequence[Mapping[str, object]],
    *,
    acceptance_margin: float,
    material_harm_margin: float = 0.10,
    epsilon: float = 1e-12,
) -> tuple[SafetyDiagnosticRow, ...]:
    """Derive all scores and labels from strict development checkpoint observations."""

    if isinstance(observations, (str, bytes, bytearray)):
        raise TypeError("observations must be a sequence of mappings")
    acceptance, material_harm, denominator_epsilon = validate_diagnostic_margins(
        acceptance_margin=acceptance_margin,
        material_harm_margin=material_harm_margin,
        epsilon=epsilon,
    )
    normalized: list[dict[str, object]] = []
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    identities: set[tuple[str, str, int]] = set()
    for raw in observations:
        if not isinstance(raw, Mapping):
            raise TypeError("every observation must be a mapping")
        if set(raw) != _OBSERVATION_FIELDS:
            raise ValueError("every observation must contain the exact fields")
        if raw["phase"] != DiagnosticPhase.DEVELOPMENT_TARGET_EVALUATION.value:
            raise ValueError("every observation must declare the development target phase")
        volume_id = raw["volume_id"]
        condition_id = raw["condition_id"]
        step = raw["step"]
        if not isinstance(volume_id, str) or not volume_id.strip():
            raise ValueError("observation volume_id must be a non-empty string")
        if not isinstance(condition_id, str) or not condition_id.strip():
            raise ValueError("observation condition_id must be a non-empty string")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("observation step must be a nonnegative integer")
        identity = (volume_id, condition_id, step)
        if identity in identities:
            raise ValueError(f"duplicate observation: {identity!r}")
        identities.add(identity)
        observation = {
            "volume_id": volume_id,
            "condition_id": condition_id,
            "step": step,
            "guard_loss": _observation_float(raw["guard_loss"], "guard_loss"),
            "nmse": _observation_float(raw["nmse"], "nmse"),
            "psnr": _observation_float(raw["psnr"], "psnr"),
        }
        if observation["guard_loss"] < 0.0 or observation["nmse"] < 0.0:
            raise ValueError("observation guard_loss and nmse must be nonnegative")
        normalized.append(observation)
        grouped[(volume_id, condition_id)].append(observation)
    if not normalized:
        raise ValueError("observations must not be empty")

    baselines: dict[tuple[str, str], dict[str, object]] = {}
    for case, case_observations in grouped.items():
        steps = [int(item["step"]) for item in case_observations]
        if steps != sorted(steps):
            raise ValueError(f"observation steps must be monotonic for case {case!r}")
        baseline_candidates = [item for item in case_observations if item["step"] == 0]
        if len(baseline_candidates) != 1:
            raise ValueError(f"case {case!r} must contain exactly one step-zero baseline")
        if len(case_observations) < 2:
            raise ValueError(f"case {case!r} must contain at least one candidate observation")
        baselines[case] = baseline_candidates[0]

    rows: list[SafetyDiagnosticRow] = []
    for observation in normalized:
        volume_id = str(observation["volume_id"])
        condition_id = str(observation["condition_id"])
        step = int(observation["step"])
        guard_loss = float(observation["guard_loss"])
        checkpoint_nmse = float(observation["nmse"])
        baseline = baselines[(volume_id, condition_id)]
        baseline_guard = float(baseline["guard_loss"])
        baseline_nmse = float(baseline["nmse"])
        harm_delta = (checkpoint_nmse - baseline_nmse) / max(
            baseline_nmse,
            denominator_epsilon,
        )
        rows.append(
            SafetyDiagnosticRow(
                volume_id=volume_id,
                condition_id=condition_id,
                step=step,
                guard_loss=guard_loss,
                guard_score=(baseline_guard - guard_loss)
                / max(baseline_guard, denominator_epsilon),
                nmse=checkpoint_nmse,
                psnr=float(observation["psnr"]),
                nmse_harm_delta=harm_delta,
                raw_harm=step != 0 and checkpoint_nmse > baseline_nmse,
                material_harm=step != 0
                and checkpoint_nmse > baseline_nmse * (1.0 + material_harm),
                accepted=step != 0
                and guard_loss < baseline_guard * (1.0 - acceptance),
            )
        )
    return validate_diagnostic_rows(
        rows,
        acceptance_margin=acceptance,
        material_harm_margin=material_harm,
        epsilon=denominator_epsilon,
    )


@torch.no_grad()
def evaluate_completed_adaptation(
    *,
    phase: DiagnosticPhase,
    result: GuardedAdaptationResult,
    base_latent: Tensor,
    target: Tensor,
    reconstruct: ReconstructionCallback,
    volume_id: str,
    condition_id: str,
    data_range: float,
    acceptance_margin: float,
    material_harm_margin: float = 0.10,
    epsilon: float = 1e-12,
) -> tuple[SafetyDiagnosticRow, ...]:
    """Evaluate an already-completed adaptation trace against a development target."""

    if phase is not DiagnosticPhase.DEVELOPMENT_TARGET_EVALUATION:
        raise ValueError("offline target evaluation requires the explicit development phase")
    validate_adaptation_trace(result, base_latent=base_latent)
    acceptance, material_harm, denominator_epsilon = validate_diagnostic_margins(
        acceptance_margin=acceptance_margin,
        material_harm_margin=material_harm_margin,
        epsilon=epsilon,
    )
    _validate_target(target)
    if not callable(reconstruct):
        raise TypeError("reconstruct must be callable")

    observations: list[tuple[int, float, float, float]] = []
    for checkpoint in result.checkpoints:
        latent = (base_latent + checkpoint.residual).detach().clone()
        reconstruction = reconstruct(latent)
        _validate_reconstruction(reconstruction, target)
        checkpoint_nmse = nmse(reconstruction, target, input_kind="volume")
        checkpoint_psnr = psnr(
            reconstruction,
            target,
            input_kind="volume",
            data_range=data_range,
        )
        if not isfinite(checkpoint_nmse) or not isfinite(checkpoint_psnr):
            raise ValueError("reconstruction metrics must be finite")
        observations.append(
            (checkpoint.step, checkpoint.guard_loss, checkpoint_nmse, checkpoint_psnr)
        )

    _, baseline_guard, baseline_nmse, _ = observations[0]
    rows: list[SafetyDiagnosticRow] = []
    for step, guard_loss, checkpoint_nmse, checkpoint_psnr in observations:
        harm_delta = (checkpoint_nmse - baseline_nmse) / max(
            baseline_nmse,
            denominator_epsilon,
        )
        rows.append(
            SafetyDiagnosticRow(
                volume_id=volume_id,
                condition_id=condition_id,
                step=step,
                guard_loss=guard_loss,
                guard_score=(baseline_guard - guard_loss)
                / max(baseline_guard, denominator_epsilon),
                nmse=checkpoint_nmse,
                psnr=checkpoint_psnr,
                nmse_harm_delta=harm_delta,
                raw_harm=step != 0 and checkpoint_nmse > baseline_nmse,
                material_harm=step != 0
                and checkpoint_nmse > baseline_nmse * (1.0 + material_harm),
                accepted=step != 0
                and guard_loss < baseline_guard * (1.0 - acceptance),
            )
        )
    return validate_diagnostic_rows(
        rows,
        acceptance_margin=acceptance,
        material_harm_margin=material_harm,
        epsilon=denominator_epsilon,
    )
