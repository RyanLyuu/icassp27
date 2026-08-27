"""Leakage-controlled residual-latent test-time adaptation.

The interfaces in this module make the measurement boundary explicit.  During
adaptation a reconstructor is called with only ``y_theta``, ``theta_mask``, the
measurement-free ``full_mask`` metadata, ACS-derived ``sensitivity`` maps, and
the latent.  Lambda measurements are consumed only by the optimization loss;
gamma measurements are consumed only by a detached, no-gradient checkpoint
guard.  A separate phase-gated function is required for the final pass that
uses all acquired measurements.

The guard is an empirical measured-k-space proxy.  It is not a certificate of
unmeasured image accuracy, diagnostic quality, or clinical reliability.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from safetta_mri.operators import multi_coil_forward

__all__ = [
    "AdaptationCheckpoint",
    "AdaptationLosses",
    "AdaptationRecord",
    "GuardedAdaptationConfig",
    "GuardedAdaptationResult",
    "LatentReconstructor",
    "MeasurementOperator",
    "OptimizerFactory",
    "ReconstructionPhase",
    "assert_frozen_reconstructor",
    "evaluate_guard_loss",
    "freeze_reconstructor",
    "guarded_latent_adaptation",
    "latent_adaptation_objective",
    "normalized_complex_heldout_loss",
    "reconstruct_final_full_measurements",
    "validate_measurement_partition",
]


@runtime_checkable
class LatentReconstructor(Protocol):
    """Callable boundary for an adaptation-time reconstruction network.

    Lambda and gamma measurements are deliberately absent from this protocol.
    Implementations should return a complex image tensor.
    """

    def __call__(
        self,
        *,
        y_theta: Tensor,
        theta_mask: Tensor,
        full_mask: Tensor,
        sensitivity: Tensor,
        latent: Tensor,
    ) -> Tensor: ...


@runtime_checkable
class MeasurementOperator(Protocol):
    """Map a complex image to masked multi-coil measurements."""

    def __call__(
        self,
        image: Tensor,
        sensitivity: Tensor,
        mask: Tensor,
    ) -> Tensor: ...


@runtime_checkable
class OptimizerFactory(Protocol):
    """Construct an optimizer over the supplied residual-latent parameter."""

    def __call__(self, parameters: Iterable[nn.Parameter]) -> Optimizer: ...


class ReconstructionPhase(StrEnum):
    """Execution phases with different measurement-access permissions."""

    ADAPTATION = "adaptation"
    FINAL_FULL_MEASUREMENTS = "final_full_measurements"


@dataclass(frozen=True)
class GuardedAdaptationConfig:
    """Precommitted optimization and guard-selection settings.

    Defaults match the development starting point in the project protocol.
    They must be selected on development data and kept fixed for sealed tests.
    """

    max_steps: int = 20
    learning_rate: float = 1e-2
    latent_l2: float = 1e-3
    gradient_clip_norm: float | None = 1.0
    guard_check_every: int = 2
    guard_patience_checks: int = 3
    minimum_relative_guard_improvement: float = 1e-3
    rollback_if_guard_not_improved: bool = True
    epsilon: float = 1e-8

    def __post_init__(self) -> None:
        _positive_integer(self.max_steps, "max_steps")
        _positive_integer(self.guard_check_every, "guard_check_every")
        _positive_integer(self.guard_patience_checks, "guard_patience_checks")
        _positive_finite(self.learning_rate, "learning_rate")
        _nonnegative_finite(self.latent_l2, "latent_l2")
        _nonnegative_finite(
            self.minimum_relative_guard_improvement,
            "minimum_relative_guard_improvement",
        )
        _positive_finite(self.epsilon, "epsilon")
        if self.gradient_clip_norm is not None:
            _positive_finite(self.gradient_clip_norm, "gradient_clip_norm")
        if not isinstance(self.rollback_if_guard_not_improved, bool):
            raise TypeError("rollback_if_guard_not_improved must be Boolean.")
        if not self.rollback_if_guard_not_improved:
            raise ValueError(
                "rollback_if_guard_not_improved must be True: the baseline-relative "
                "guard is a mandatory deployment boundary."
            )

    @property
    def guard_interval(self) -> int:
        """Alias using the terminology common in early-stopping APIs."""

        return self.guard_check_every

    @property
    def patience(self) -> int:
        """Number of consecutive non-improving guard checks before stopping."""

        return self.guard_patience_checks


@dataclass(frozen=True)
class AdaptationLosses:
    """Differentiable lambda objective and its two components."""

    total: Tensor
    heldout: Tensor
    latent_l2: Tensor


@dataclass(frozen=True)
class AdaptationRecord:
    """One auditable optimization/checkpoint event.

    ``accepted_checkpoint`` means that the checkpoint established a new
    *strict* running minimum of the detached gamma-guard loss.  It does not
    mean that the adapted result passed the final baseline-relative acceptance
    gate; that decision is recorded on :class:`GuardedAdaptationResult`.
    """

    step: int
    total_loss: float | None
    lambda_loss: float | None
    latent_l2: float | None
    gradient_norm: float | None
    guard_loss: float | None
    accepted_checkpoint: bool


@dataclass(frozen=True)
class AdaptationCheckpoint:
    """One reached guard checkpoint with an in-memory residual snapshot."""

    step: int
    residual: Tensor
    guard_loss: float
    accepted_checkpoint: bool


@dataclass(frozen=True)
class GuardedAdaptationResult:
    """Selected residual latent plus optimization and rollback provenance.

    ``best_*`` describes the global minimum over every guard checkpoint that
    was actually reached. ``selected_*`` describes the checkpoint deployed
    after applying the baseline-relative acceptance gate.  Consequently,
    ``best_step`` can be nonzero while ``selected_step`` is zero when a small
    guard improvement does not meet the precommitted margin.
    """

    selected_residual: Tensor
    selected_latent: Tensor
    last_residual: Tensor
    best_step: int
    best_guard_loss: float
    selected_step: int
    steps_completed: int
    baseline_guard_loss: float
    selected_guard_loss: float
    acceptance_gate_passed: bool
    stopped_early: bool
    rolled_back: bool
    stop_reason: str
    history: tuple[AdaptationRecord, ...]
    checkpoints: tuple[AdaptationCheckpoint, ...]

    @property
    def residual(self) -> Tensor:
        """Short alias for the guard-selected residual."""

        return self.selected_residual

    @property
    def latent(self) -> Tensor:
        """Short alias for ``base_latent + selected_residual``."""

        return self.selected_latent


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")


def _positive_finite(value: float, name: str) -> None:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive finite real number.")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a positive finite real number.") from error
    if not isfinite(normalized) or normalized <= 0.0:
        raise ValueError(f"{name} must be a positive finite real number.")


def _nonnegative_finite(value: float, name: str) -> None:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a nonnegative finite real number.")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a nonnegative finite real number.") from error
    if not isfinite(normalized) or normalized < 0.0:
        raise ValueError(f"{name} must be a nonnegative finite real number.")


def _validate_binary_mask(mask: Tensor, name: str) -> Tensor:
    if not isinstance(mask, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if mask.ndim < 1 or mask.numel() == 0:
        raise ValueError(f"{name} must be a non-empty tensor with at least one dimension.")
    if mask.is_complex():
        raise TypeError(f"{name} must be real-valued.")
    if mask.dtype.is_floating_point and not bool(torch.isfinite(mask).all().item()):
        raise ValueError(f"{name} must contain only finite values.")
    binary = (mask == 0) | (mask == 1)
    if not bool(binary.all().item()):
        raise ValueError(f"{name} must be binary and contain only zeros and ones.")
    return mask.detach().to(dtype=torch.bool)


def validate_measurement_partition(
    *,
    theta_mask: Tensor,
    lambda_mask: Tensor,
    gamma_mask: Tensor,
    full_mask: Tensor,
) -> None:
    """Validate that theta/lambda/gamma exactly partition the acquired mask."""

    masks = {
        "theta_mask": _validate_binary_mask(theta_mask, "theta_mask"),
        "lambda_mask": _validate_binary_mask(lambda_mask, "lambda_mask"),
        "gamma_mask": _validate_binary_mask(gamma_mask, "gamma_mask"),
        "full_mask": _validate_binary_mask(full_mask, "full_mask"),
    }
    reference = masks["full_mask"]
    for name, mask in masks.items():
        if tuple(mask.shape) != tuple(reference.shape):
            raise ValueError(
                f"{name} shape {tuple(mask.shape)} must match full_mask shape "
                f"{tuple(reference.shape)}."
            )
        if mask.device != reference.device:
            raise ValueError(f"{name} and full_mask must be on the same device.")

    theta = masks["theta_mask"]
    lambda_opt = masks["lambda_mask"]
    gamma = masks["gamma_mask"]
    if bool((theta & lambda_opt).any().item()):
        raise ValueError("theta_mask and lambda_mask must be disjoint.")
    if bool((theta & gamma).any().item()):
        raise ValueError("theta_mask and gamma_mask must be disjoint.")
    if bool((lambda_opt & gamma).any().item()):
        raise ValueError("lambda_mask and gamma_mask must be disjoint.")
    if not torch.equal(theta | lambda_opt | gamma, reference):
        raise ValueError("theta/lambda/gamma masks must exactly cover full_mask.")
    for name in ("theta_mask", "lambda_mask", "gamma_mask"):
        if not bool(masks[name].any().item()):
            raise ValueError(f"{name} must select at least one acquired sample.")


def _broadcast_mask(mask: Tensor, target: Tensor, name: str) -> Tensor:
    binary = _validate_binary_mask(mask, name)
    if binary.device != target.device:
        raise ValueError(f"{name} and the measurement tensor must share a device.")

    prepared = binary
    # Image-aligned masks omit the coil axis in (..., C, H, W).
    image_shape = (*target.shape[:-3], *target.shape[-2:]) if target.ndim >= 3 else ()
    if image_shape and tuple(binary.shape) == tuple(image_shape):
        prepared = binary.unsqueeze(-3)
    try:
        return torch.broadcast_to(prepared, target.shape)
    except RuntimeError as error:
        raise ValueError(
            f"{name} shape {tuple(mask.shape)} is not broadcastable to measurement "
            f"shape {tuple(target.shape)}."
        ) from error


def _validate_complex_measurements(tensor: Tensor, name: str) -> None:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if tensor.ndim < 3:
        raise ValueError(f"{name} must have shape (..., coils, height, width).")
    if not tensor.is_complex():
        raise TypeError(f"{name} must be complex-valued.")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must not be empty.")
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} must contain only finite values.")


def _validate_theta_support(y_theta: Tensor, theta_mask: Tensor) -> None:
    _validate_complex_measurements(y_theta, "y_theta")
    support = _broadcast_mask(theta_mask, y_theta, "theta_mask")
    if bool((y_theta.detach()[~support] != 0).any().item()):
        raise ValueError(
            "y_theta must be zero outside theta_mask; held-out measurement values "
            "cannot enter the reconstruction input."
        )


def _validate_latents(base_latent: Tensor, residual: Tensor) -> None:
    if not isinstance(base_latent, Tensor) or not isinstance(residual, Tensor):
        raise TypeError("base_latent and residual must be torch.Tensor objects.")
    if base_latent.ndim != 1:
        raise ValueError(
            "base_latent must be one-dimensional so one residual is shared by the volume."
        )
    if tuple(residual.shape) != tuple(base_latent.shape):
        raise ValueError("residual must have exactly the same shape as base_latent.")
    if not base_latent.dtype.is_floating_point or not residual.dtype.is_floating_point:
        raise TypeError("base_latent and residual must be real floating-point tensors.")
    if base_latent.dtype != residual.dtype or base_latent.device != residual.device:
        raise ValueError("base_latent and residual must share dtype and device.")
    if not bool(torch.isfinite(base_latent).all().item()):
        raise ValueError("base_latent must contain only finite values.")


def _module_from_callable(callable_object: object) -> nn.Module | None:
    return callable_object if isinstance(callable_object, nn.Module) else None


def assert_frozen_reconstructor(reconstructor: LatentReconstructor) -> None:
    """Reject trainable or state-updating ``nn.Module`` reconstructors.

    Plain callables are supported for lightweight tests, but their captured
    state cannot be inspected.  Production reconstructors should be modules.
    """

    module = _module_from_callable(reconstructor)
    if module is None:
        return
    trainable = [name for name, parameter in module.named_parameters() if parameter.requires_grad]
    if trainable:
        names = ", ".join(trainable[:5])
        raise ValueError(f"reconstructor must be frozen; trainable parameters: {names}.")
    if module.training:
        raise ValueError(
            "reconstructor must be in eval mode so normalization/dropout state cannot update."
        )


def freeze_reconstructor(reconstructor: nn.Module) -> nn.Module:
    """Put a reconstruction module in eval mode and freeze every parameter."""

    if not isinstance(reconstructor, nn.Module):
        raise TypeError("reconstructor must be a torch.nn.Module.")
    reconstructor.requires_grad_(False)
    reconstructor.eval()
    return reconstructor


def _assert_frozen_measurement_operator(operator: MeasurementOperator) -> None:
    module = _module_from_callable(operator)
    if module is None:
        return
    trainable = [name for name, parameter in module.named_parameters() if parameter.requires_grad]
    if trainable:
        raise ValueError("measurement_operator must not contain trainable parameters.")
    if module.training:
        raise ValueError("measurement_operator modules must be in eval mode.")


def _call_reconstructor(
    reconstructor: LatentReconstructor,
    *,
    y_theta: Tensor,
    theta_mask: Tensor,
    full_mask: Tensor,
    sensitivity: Tensor,
    latent: Tensor,
) -> Tensor:
    """Call the only adaptation-time forward boundary in one auditable place."""

    reconstruction = reconstructor(
        y_theta=y_theta,
        theta_mask=theta_mask,
        full_mask=full_mask,
        sensitivity=sensitivity,
        latent=latent,
    )
    if not isinstance(reconstruction, Tensor):
        raise TypeError("reconstructor must return a torch.Tensor.")
    if not reconstruction.is_complex():
        raise TypeError("reconstructor must return a complex-valued image tensor.")
    if not bool(torch.isfinite(reconstruction).all().item()):
        raise RuntimeError("reconstructor produced non-finite values.")
    return reconstruction


def normalized_complex_heldout_loss(
    prediction: Tensor,
    target: Tensor,
    holdout_mask: Tensor,
    *,
    epsilon: float = 1e-8,
) -> Tensor:
    r"""Return mean per-image normalized complex squared error.

    For measurements shaped ``(..., C, H, W)``, the numerator and denominator
    are summed over the final coil and two spatial axes, then ratios are
    averaged over all leading axes:

    ``mean(||M (prediction-target)||_2^2 / (||M target||_2^2 + epsilon))``.

    Masking both arguments ensures values outside the declared holdout subset
    have no effect, even if a caller retains them in ``target`` for storage.
    """

    _positive_finite(epsilon, "epsilon")
    _validate_complex_measurements(prediction, "prediction")
    _validate_complex_measurements(target, "target")
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target shapes must match; got {tuple(prediction.shape)} "
            f"and {tuple(target.shape)}."
        )
    if prediction.dtype != target.dtype or prediction.device != target.device:
        raise ValueError("prediction and target must share dtype and device.")

    mask = _broadcast_mask(holdout_mask, target, "holdout_mask")
    masked_prediction = prediction * mask
    masked_target = target * mask
    reduction_dims = (-3, -2, -1)
    numerator = (masked_prediction - masked_target).abs().square().sum(dim=reduction_dims)
    denominator = masked_target.abs().square().sum(dim=reduction_dims)
    ratios = numerator / (denominator + float(epsilon))
    return ratios.mean()


def latent_adaptation_objective(
    *,
    reconstructor: LatentReconstructor,
    y_theta: Tensor,
    theta_mask: Tensor,
    full_mask: Tensor,
    sensitivity: Tensor,
    base_latent: Tensor,
    residual: Tensor,
    y_lambda: Tensor,
    lambda_mask: Tensor,
    latent_l2_weight: float,
    measurement_operator: MeasurementOperator = multi_coil_forward,
    epsilon: float = 1e-8,
) -> AdaptationLosses:
    """Build the differentiable lambda objective without any gamma input."""

    _nonnegative_finite(latent_l2_weight, "latent_l2_weight")
    _positive_finite(epsilon, "epsilon")
    _validate_latents(base_latent, residual)
    if not residual.requires_grad:
        raise ValueError("residual must require gradients during adaptation.")
    _validate_theta_support(y_theta, theta_mask)
    _validate_complex_measurements(y_lambda, "y_lambda")
    assert_frozen_reconstructor(reconstructor)
    _assert_frozen_measurement_operator(measurement_operator)

    # All non-residual inputs are detached at the boundary.  Autograd can thus
    # traverse the frozen reconstructor only toward this volume-level vector.
    fixed_y_theta = y_theta.detach()
    fixed_theta_mask = theta_mask.detach()
    fixed_full_mask = full_mask.detach()
    fixed_sensitivity = sensitivity.detach()
    latent = base_latent.detach() + residual
    reconstruction = _call_reconstructor(
        reconstructor,
        y_theta=fixed_y_theta,
        theta_mask=fixed_theta_mask,
        full_mask=fixed_full_mask,
        sensitivity=fixed_sensitivity,
        latent=latent,
    )
    prediction_lambda = measurement_operator(
        reconstruction,
        fixed_sensitivity,
        lambda_mask.detach(),
    )
    heldout = normalized_complex_heldout_loss(
        prediction_lambda,
        y_lambda.detach(),
        lambda_mask.detach(),
        epsilon=epsilon,
    )
    # Protocol equation: lambda_u * ||u||_2^2 / latent_dim.
    latent_l2 = residual.square().mean()
    total = heldout + float(latent_l2_weight) * latent_l2
    return AdaptationLosses(total=total, heldout=heldout, latent_l2=latent_l2)


@torch.no_grad()
def evaluate_guard_loss(
    *,
    reconstructor: LatentReconstructor,
    y_theta: Tensor,
    theta_mask: Tensor,
    full_mask: Tensor,
    sensitivity: Tensor,
    base_latent: Tensor,
    residual: Tensor,
    y_gamma: Tensor,
    gamma_mask: Tensor,
    measurement_operator: MeasurementOperator = multi_coil_forward,
    epsilon: float = 1e-8,
) -> Tensor:
    """Evaluate detached gamma loss for checkpoint selection only."""

    _positive_finite(epsilon, "epsilon")
    _validate_latents(base_latent, residual)
    _validate_theta_support(y_theta, theta_mask)
    _validate_complex_measurements(y_gamma, "y_gamma")
    assert_frozen_reconstructor(reconstructor)
    _assert_frozen_measurement_operator(measurement_operator)

    reconstruction = _call_reconstructor(
        reconstructor,
        y_theta=y_theta.detach(),
        theta_mask=theta_mask.detach(),
        full_mask=full_mask.detach(),
        sensitivity=sensitivity.detach(),
        latent=(base_latent.detach() + residual.detach()).detach(),
    )
    prediction_gamma = measurement_operator(
        reconstruction,
        sensitivity.detach(),
        gamma_mask.detach(),
    )
    return normalized_complex_heldout_loss(
        prediction_gamma,
        y_gamma.detach(),
        gamma_mask.detach(),
        epsilon=epsilon,
    ).detach()


def _default_optimizer(
    residual: nn.Parameter,
    config: GuardedAdaptationConfig,
) -> Optimizer:
    return torch.optim.Adam([residual], lr=config.learning_rate)


def _validate_optimizer_scope(optimizer: Optimizer, residual: nn.Parameter) -> None:
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if len(parameters) != 1 or parameters[0] is not residual:
        raise ValueError(
            "optimizer must update exactly the volume residual latent and nothing else."
        )


def _is_new_global_guard_minimum(candidate: float, best: float) -> bool:
    """Return whether ``candidate`` is a finite, strict new global minimum."""

    return isfinite(candidate) and candidate < best


def _passes_baseline_acceptance_gate(
    candidate: float,
    baseline: float,
    *,
    minimum_relative_improvement: float,
) -> bool:
    """Apply the margin once, relative to the unadapted baseline.

    Guard losses are nonnegative normalized squared errors.  The precommitted
    acceptance rule is therefore the literal threshold
    ``candidate < baseline * (1 - margin)``.  A tie at the threshold is not an
    acceptance.
    """

    threshold = baseline * (1.0 - minimum_relative_improvement)
    return isfinite(candidate) and candidate < threshold


def guarded_latent_adaptation(
    *,
    reconstructor: LatentReconstructor,
    y_theta: Tensor,
    theta_mask: Tensor,
    full_mask: Tensor,
    sensitivity: Tensor,
    base_latent: Tensor,
    y_lambda: Tensor,
    lambda_mask: Tensor,
    y_gamma: Tensor,
    gamma_mask: Tensor,
    config: GuardedAdaptationConfig | None = None,
    measurement_operator: MeasurementOperator = multi_coil_forward,
    optimizer_factory: OptimizerFactory | None = None,
) -> GuardedAdaptationResult:
    """Optimize one shared residual latent and restore the guard-selected checkpoint.

    The checkpoint set contains ``u=0``, every precommitted guard interval, and
    the final step.  Every reached checkpoint is compared with the strict
    running global minimum, and patience counts only consecutive checks with no
    new global minimum.  Gamma loss never enters ``backward``.  After
    optimization, the global-minimum checkpoint is deployed only if it is
    strictly below ``baseline * (1 - minimum_relative_guard_improvement)``;
    otherwise the function deterministically restores ``u=0``.
    """

    settings = config or GuardedAdaptationConfig()
    validate_measurement_partition(
        theta_mask=theta_mask,
        lambda_mask=lambda_mask,
        gamma_mask=gamma_mask,
        full_mask=full_mask,
    )
    _validate_theta_support(y_theta, theta_mask)
    assert_frozen_reconstructor(reconstructor)
    _assert_frozen_measurement_operator(measurement_operator)
    if not isinstance(base_latent, Tensor) or base_latent.ndim != 1:
        raise ValueError("base_latent must be a one-dimensional volume-level vector.")
    if not base_latent.dtype.is_floating_point:
        raise TypeError("base_latent must be real floating-point data.")

    fixed_base = base_latent.detach().clone()
    residual = nn.Parameter(torch.zeros_like(fixed_base), requires_grad=True)
    _validate_latents(fixed_base, residual)
    optimizer = (
        optimizer_factory([residual])
        if optimizer_factory is not None
        else _default_optimizer(residual, settings)
    )
    if not isinstance(optimizer, Optimizer):
        raise TypeError("optimizer_factory must return torch.optim.Optimizer.")
    _validate_optimizer_scope(optimizer, residual)

    baseline_guard_tensor = evaluate_guard_loss(
        reconstructor=reconstructor,
        y_theta=y_theta,
        theta_mask=theta_mask,
        full_mask=full_mask,
        sensitivity=sensitivity,
        base_latent=fixed_base,
        residual=residual,
        y_gamma=y_gamma,
        gamma_mask=gamma_mask,
        measurement_operator=measurement_operator,
        epsilon=settings.epsilon,
    )
    baseline_guard = float(baseline_guard_tensor.item())
    if not isfinite(baseline_guard):
        raise RuntimeError("the unadapted gamma guard loss is non-finite.")

    best_guard = baseline_guard
    best_step = 0
    best_residual = residual.detach().clone()
    history: list[AdaptationRecord] = [
        AdaptationRecord(
            step=0,
            total_loss=None,
            lambda_loss=None,
            latent_l2=None,
            gradient_norm=None,
            guard_loss=baseline_guard,
            accepted_checkpoint=True,
        )
    ]
    checkpoints: list[AdaptationCheckpoint] = [
        AdaptationCheckpoint(
            step=0,
            residual=residual.detach().clone(),
            guard_loss=baseline_guard,
            accepted_checkpoint=True,
        )
    ]
    no_improvement_checks = 0
    steps_completed = 0
    stopped_early = False
    stop_reason = "max_steps"

    for step in range(1, settings.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        losses = latent_adaptation_objective(
            reconstructor=reconstructor,
            y_theta=y_theta,
            theta_mask=theta_mask,
            full_mask=full_mask,
            sensitivity=sensitivity,
            base_latent=fixed_base,
            residual=residual,
            y_lambda=y_lambda,
            lambda_mask=lambda_mask,
            latent_l2_weight=settings.latent_l2,
            measurement_operator=measurement_operator,
            epsilon=settings.epsilon,
        )
        total_value = float(losses.total.detach().item())
        lambda_value = float(losses.heldout.detach().item())
        l2_value = float(losses.latent_l2.detach().item())
        if not all(isfinite(value) for value in (total_value, lambda_value, l2_value)):
            stopped_early = True
            stop_reason = "nonfinite_optimization_loss"
            break

        losses.total.backward()
        if residual.grad is None:
            raise RuntimeError("the lambda objective produced no residual-latent gradient.")
        if not bool(torch.isfinite(residual.grad).all().item()):
            stopped_early = True
            stop_reason = "nonfinite_gradient"
            break
        gradient_norm = float(torch.linalg.vector_norm(residual.grad.detach()).item())
        if settings.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_([residual], settings.gradient_clip_norm)
        optimizer.step()
        steps_completed = step

        should_check_guard = step % settings.guard_check_every == 0 or step == settings.max_steps
        guard_value: float | None = None
        accepted = False
        if should_check_guard:
            guard_tensor = evaluate_guard_loss(
                reconstructor=reconstructor,
                y_theta=y_theta,
                theta_mask=theta_mask,
                full_mask=full_mask,
                sensitivity=sensitivity,
                base_latent=fixed_base,
                residual=residual,
                y_gamma=y_gamma,
                gamma_mask=gamma_mask,
                measurement_operator=measurement_operator,
                epsilon=settings.epsilon,
            )
            guard_value = float(guard_tensor.item())
            accepted = _is_new_global_guard_minimum(guard_value, best_guard)
            if accepted:
                best_guard = guard_value
                best_step = step
                best_residual = residual.detach().clone()
                no_improvement_checks = 0
            else:
                no_improvement_checks += 1
            checkpoints.append(
                AdaptationCheckpoint(
                    step=step,
                    residual=residual.detach().clone(),
                    guard_loss=guard_value,
                    accepted_checkpoint=accepted,
                )
            )

        history.append(
            AdaptationRecord(
                step=step,
                total_loss=total_value,
                lambda_loss=lambda_value,
                latent_l2=l2_value,
                gradient_norm=gradient_norm,
                guard_loss=guard_value,
                accepted_checkpoint=accepted,
            )
        )
        if should_check_guard and no_improvement_checks >= settings.guard_patience_checks:
            stopped_early = True
            stop_reason = "guard_patience"
            break

    last_residual = residual.detach().clone()
    acceptance_gate_passed = _passes_baseline_acceptance_gate(
        best_guard,
        baseline_guard,
        minimum_relative_improvement=settings.minimum_relative_guard_improvement,
    )
    if acceptance_gate_passed:
        selected_residual = best_residual
        selected_guard = best_guard
        selected_step = best_step
    else:
        # The baseline-relative gate is the protocol's final deployment boundary.
        selected_residual = torch.zeros_like(fixed_base)
        selected_guard = baseline_guard
        selected_step = 0

    rolled_back = selected_step != steps_completed or not torch.equal(
        selected_residual, last_residual
    )
    return GuardedAdaptationResult(
        selected_residual=selected_residual.detach().clone(),
        selected_latent=(fixed_base + selected_residual).detach().clone(),
        last_residual=last_residual,
        best_step=best_step,
        best_guard_loss=float(best_guard),
        selected_step=selected_step,
        steps_completed=steps_completed,
        baseline_guard_loss=baseline_guard,
        selected_guard_loss=float(selected_guard),
        acceptance_gate_passed=acceptance_gate_passed,
        stopped_early=stopped_early,
        rolled_back=rolled_back,
        stop_reason=stop_reason,
        history=tuple(history),
        checkpoints=tuple(checkpoints),
    )


@torch.no_grad()
def reconstruct_final_full_measurements(
    *,
    phase: ReconstructionPhase,
    reconstructor: LatentReconstructor,
    y_full: Tensor,
    full_mask: Tensor,
    sensitivity: Tensor,
    latent: Tensor,
) -> Tensor:
    """Run the explicit post-selection reconstruction using all acquired data.

    ``phase`` has no default: callers must deliberately cross the measurement
    boundary after latent selection.  This function is not used by the
    adaptation objective or guard.
    """

    if phase is not ReconstructionPhase.FINAL_FULL_MEASUREMENTS:
        raise PermissionError(
            "full measurements are available only in FINAL_FULL_MEASUREMENTS phase."
        )
    assert_frozen_reconstructor(reconstructor)
    _validate_complex_measurements(y_full, "y_full")
    _validate_theta_support(y_full, full_mask)
    if not isinstance(latent, Tensor) or latent.ndim != 1:
        raise ValueError("latent must be a one-dimensional volume-level vector.")
    return _call_reconstructor(
        reconstructor,
        y_theta=y_full.detach(),
        theta_mask=full_mask.detach(),
        full_mask=full_mask.detach(),
        sensitivity=sensitivity.detach(),
        latent=latent.detach(),
    ).detach()
