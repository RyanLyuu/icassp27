"""Leakage-bounded classical MRI baselines for engineering evaluation.

The implementations in this module are deliberately modest engineering
candidates.  They provide a normalized zero-filled SENSE adjoint and a
deterministic, smoothed complex-TV SENSE objective using the same acquired
mask, theta-only per-slice normalization, and ACS sensitivity estimator as the
main method.  They are not claimed to reproduce a particular published
CS-SENSE package or to represent a state-of-the-art classical reconstruction.

No public reconstruction function accepts a reference target.  Hyperparameters
are loaded from a strict development-only configuration, and the returned
records are explicitly barred from manuscript evidence or the sealed analysis
path.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

import torch
import yaml
from torch import Tensor

from safetta_mri.operators import multi_coil_adjoint, multi_coil_forward
from safetta_mri.preprocessing import (
    ACS_SENSITIVITY_ESTIMATOR_ID,
    ThetaPreprocessing,
    preprocess_theta_kspace_per_slice,
    unscale_complex_image,
)

__all__ = [
    "CLASSICAL_BASELINE_CONFIG_SCHEMA_VERSION",
    "TV_SENSE_OBJECTIVE_ID",
    "BaselineDiagnostics",
    "BaselineExecutionError",
    "BaselineResult",
    "ClassicalBaselinesConfig",
    "SharedPreprocessingConfig",
    "TVSenseConfig",
    "ZeroFilledSenseConfig",
    "classical_baseline_config_sha256",
    "load_classical_baselines_config",
    "parse_classical_baselines_config",
    "run_classical_baseline",
    "run_complex_tv_sense",
    "run_zero_filled_sense",
]

CLASSICAL_BASELINE_CONFIG_SCHEMA_VERSION = 1
TV_SENSE_OBJECTIVE_ID = "complex-smoothed-tv-sense-penalized-least-squares-v1"
_ZERO_FILLED_METHOD_ID = "zero-filled-normalized-sense-adjoint-engineering-v1"
_TV_METHOD_ID = "complex-tv-sense-engineering-v1"
_NORMALIZATION_UNIT = "theta_per_slice_rms_then_full_acquired"
_MASK_ROLE = "full_acquired_mask"
_COMPLEX_DTYPES = (torch.complex64, torch.complex128)
_FORBIDDEN_FIELD_TOKENS = frozenset({"test", "seal", "sealed"})


class BaselineExecutionError(RuntimeError):
    """A classified baseline failure with no patient data in its message."""

    def __init__(self, failure_code: str) -> None:
        self.failure_code = failure_code
        super().__init__(failure_code)


@dataclass(frozen=True, slots=True)
class SharedPreprocessingConfig:
    """Exact preprocessing identity shared with the primary reconstruction."""

    sensitivity_estimator_id: str
    normalization_unit: str
    measurement_mask_role: str

    def __post_init__(self) -> None:
        if self.sensitivity_estimator_id != ACS_SENSITIVITY_ESTIMATOR_ID:
            raise ValueError(
                "classical baselines must use the project's exact ACS sensitivity estimator"
            )
        if self.normalization_unit != _NORMALIZATION_UNIT:
            raise ValueError("classical baselines must use theta-only per-slice normalization")
        if self.measurement_mask_role != _MASK_ROLE:
            raise ValueError("classical baselines must reconstruct from the full acquired mask")


@dataclass(frozen=True, slots=True)
class ZeroFilledSenseConfig:
    """Locked identity of the normalized-adjoint engineering candidate."""

    enabled: bool
    method_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("zero_filled_sense.enabled must be Boolean")
        if not self.enabled:
            raise ValueError("zero-filled SENSE must remain enabled in this candidate config")
        if self.method_id != _ZERO_FILLED_METHOD_ID:
            raise ValueError("zero_filled_sense.method_id is not the locked implementation")


@dataclass(frozen=True, slots=True)
class TVSenseConfig:
    """Explicit deterministic controls for the smoothed complex-TV objective."""

    enabled: bool
    method_id: str
    objective_id: str
    maximum_iterations: int
    regularization_lambda: float
    initial_step_size: float
    minimum_step_size: float
    backtracking_factor: float
    maximum_backtracking_steps: int
    armijo_coefficient: float
    data_fidelity_nonincrease_tolerance: float
    gradient_tolerance: float
    relative_objective_tolerance: float
    smoothing_epsilon: float

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("tv_sense.enabled must be Boolean")
        if not self.enabled:
            raise ValueError("complex TV-SENSE must remain enabled in this candidate config")
        if self.method_id != _TV_METHOD_ID:
            raise ValueError("tv_sense.method_id is not the locked implementation")
        if self.objective_id != TV_SENSE_OBJECTIVE_ID:
            raise ValueError("tv_sense.objective_id is not the implemented fixed objective")
        _require_positive_int(self.maximum_iterations, "maximum_iterations", maximum=100_000)
        _require_nonnegative_finite(self.regularization_lambda, "regularization_lambda")
        _require_positive_finite(self.initial_step_size, "initial_step_size")
        _require_positive_finite(self.minimum_step_size, "minimum_step_size")
        if self.minimum_step_size > self.initial_step_size:
            raise ValueError("minimum_step_size cannot exceed initial_step_size")
        factor = _require_positive_finite(self.backtracking_factor, "backtracking_factor")
        if factor >= 1.0:
            raise ValueError("backtracking_factor must lie in (0, 1)")
        _require_nonnegative_int(
            self.maximum_backtracking_steps,
            "maximum_backtracking_steps",
            maximum=1_000,
        )
        armijo = _require_positive_finite(self.armijo_coefficient, "armijo_coefficient")
        if armijo >= 1.0:
            raise ValueError("armijo_coefficient must lie in (0, 1)")
        _require_nonnegative_finite(
            self.data_fidelity_nonincrease_tolerance,
            "data_fidelity_nonincrease_tolerance",
        )
        _require_nonnegative_finite(self.gradient_tolerance, "gradient_tolerance")
        _require_nonnegative_finite(
            self.relative_objective_tolerance,
            "relative_objective_tolerance",
        )
        _require_positive_finite(self.smoothing_epsilon, "smoothing_epsilon")


@dataclass(frozen=True, slots=True)
class ClassicalBaselinesConfig:
    """Strict, development-only configuration for both classical candidates."""

    schema_version: int
    engineering_candidate_only: bool
    tuning_scope: str
    shared_preprocessing: SharedPreprocessingConfig
    zero_filled_sense: ZeroFilledSenseConfig
    tv_sense: TVSenseConfig

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != CLASSICAL_BASELINE_CONFIG_SCHEMA_VERSION
        ):
            raise ValueError("unsupported classical baseline config schema_version")
        if self.engineering_candidate_only is not True:
            raise ValueError("engineering_candidate_only must be true")
        if self.tuning_scope != "development_only":
            raise ValueError(
                "classical baseline hyperparameters may be selected on development only"
            )
        if not isinstance(self.shared_preprocessing, SharedPreprocessingConfig):
            raise TypeError("shared_preprocessing has the wrong type")
        if not isinstance(self.zero_filled_sense, ZeroFilledSenseConfig):
            raise TypeError("zero_filled_sense has the wrong type")
        if not isinstance(self.tv_sense, TVSenseConfig):
            raise TypeError("tv_sense has the wrong type")


@dataclass(frozen=True, slots=True)
class BaselineDiagnostics:
    """Path-free execution and measurement-residual diagnostics."""

    method_id: str
    objective_id: str | None
    iterations_completed: int
    converged: bool
    stop_reason: str
    objective_initial: float | None
    objective_final: float | None
    data_fidelity_initial: float
    data_fidelity_final: float
    relative_acquired_residual_final: float
    tv_penalty_final: float | None
    elapsed_seconds: float
    peak_gpu_memory_bytes: int | None
    acquired_line_count: int
    config_semantic_sha256: str
    sensitivity_estimator_id: str = ACS_SENSITIVITY_ESTIMATOR_ID
    normalization_unit: str = _NORMALIZATION_UNIT
    measurement_mask_role: str = _MASK_ROLE
    tuning_scope: str = "development_only"
    engineering_candidate_only: bool = True
    manuscript_evidence_allowed: bool = False
    sealed_analysis_compatible: bool = False
    timing_scope: str = "preprocessing_reconstruction_and_data_fidelity_diagnostics"
    memory_scope: str = "end_to_end_baseline_peak_gpu_allocated_bytes"

    def to_dict(self) -> dict[str, bool | float | int | str | None]:
        """Return a finite, JSON-compatible diagnostic mapping."""

        payload = {item.name: getattr(self, item.name) for item in fields(self)}
        for name, value in payload.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise RuntimeError(f"diagnostic {name} is not finite")
        return payload


@dataclass(frozen=True, slots=True)
class BaselineResult:
    """One reconstructed volume and its engineering-only diagnostics."""

    reconstruction: Tensor = field(repr=False)
    diagnostics: BaselineDiagnostics

    def __post_init__(self) -> None:
        if not isinstance(self.reconstruction, Tensor) or self.reconstruction.ndim != 3:
            raise ValueError("reconstruction must have shape [slices, height, width]")
        if self.reconstruction.dtype not in _COMPLEX_DTYPES:
            raise TypeError("reconstruction must be complex64 or complex128")
        if not bool(torch.isfinite(self.reconstruction).all().item()):
            raise BaselineExecutionError("nonfinite_reconstruction")
        if not isinstance(self.diagnostics, BaselineDiagnostics):
            raise TypeError("diagnostics must be BaselineDiagnostics")


@dataclass(frozen=True, slots=True)
class _PreparedInputs:
    preprocessing: ThetaPreprocessing
    normalized_y_full: Tensor
    full_mask: Tensor


@dataclass(frozen=True, slots=True)
class _TVState:
    reconstruction: Tensor
    iterations_completed: int
    converged: bool
    stop_reason: str
    objective_initial: float
    objective_final: float
    data_fidelity_initial: float
    data_fidelity_final: float
    tv_penalty_final: float


def _require_positive_int(value: object, name: str, *, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= maximum:
        raise ValueError(f"{name} must be an integer in [1, {maximum}]")
    return value


def _require_nonnegative_int(value: object, name: str, *, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [0, {maximum}]")
    return value


def _require_positive_finite(value: object, name: str) -> float:
    normalized = _require_nonnegative_finite(value, name)
    if normalized <= 0.0:
        raise ValueError(f"{name} must be strictly positive")
    return normalized


def _require_nonnegative_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be real numeric data")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return normalized


def _require_mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise TypeError(f"{name} keys must be strings")
    return value  # type: ignore[return-value]


def _require_exact_keys(
    mapping: Mapping[str, object],
    expected: set[str],
    name: str,
) -> None:
    actual = set(mapping)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing={','.join(missing)}")
        if unknown:
            details.append(f"unknown={','.join(unknown)}")
        raise ValueError(f"{name} must have exactly the locked fields ({'; '.join(details)})")


def _field_tokens(key: str) -> set[str]:
    normalized = key.lower().replace("-", "_").replace(".", "_")
    return {token for token in normalized.split("_") if token}


def _reject_forbidden_fields(value: object, *, location: str = "$") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(f"configuration key at {location} must be a string")
            if _field_tokens(key) & _FORBIDDEN_FIELD_TOKENS:
                raise ValueError(f"forbidden evaluation/sealing field at {location}.{key}")
            _reject_forbidden_fields(child, location=f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_forbidden_fields(child, location=f"{location}[{index}]")


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{name} must be a non-empty string")
    return value


def parse_classical_baselines_config(raw: Mapping[str, object]) -> ClassicalBaselinesConfig:
    """Parse an exact config mapping and reject evaluation/seal material.

    The parser rejects unknown fields at every level.  Field names containing
    ``test`` or ``seal`` tokens are rejected before ordinary schema validation,
    preventing a future caller from smuggling evaluation choices into this
    development-only hyperparameter file.
    """

    mapping = _require_mapping(raw, "config")
    _reject_forbidden_fields(mapping)
    _require_exact_keys(
        mapping,
        {
            "schema_version",
            "engineering_candidate_only",
            "tuning_scope",
            "shared_preprocessing",
            "zero_filled_sense",
            "tv_sense",
        },
        "config",
    )
    shared = _require_mapping(mapping["shared_preprocessing"], "shared_preprocessing")
    _require_exact_keys(
        shared,
        {"sensitivity_estimator_id", "normalization_unit", "measurement_mask_role"},
        "shared_preprocessing",
    )
    zero = _require_mapping(mapping["zero_filled_sense"], "zero_filled_sense")
    _require_exact_keys(zero, {"enabled", "method_id"}, "zero_filled_sense")
    tv = _require_mapping(mapping["tv_sense"], "tv_sense")
    _require_exact_keys(
        tv,
        {
            "enabled",
            "method_id",
            "objective_id",
            "maximum_iterations",
            "regularization_lambda",
            "initial_step_size",
            "minimum_step_size",
            "backtracking_factor",
            "maximum_backtracking_steps",
            "armijo_coefficient",
            "data_fidelity_nonincrease_tolerance",
            "gradient_tolerance",
            "relative_objective_tolerance",
            "smoothing_epsilon",
        },
        "tv_sense",
    )
    return ClassicalBaselinesConfig(
        schema_version=mapping["schema_version"],  # type: ignore[arg-type]
        engineering_candidate_only=mapping["engineering_candidate_only"],  # type: ignore[arg-type]
        tuning_scope=_string(mapping["tuning_scope"], "tuning_scope"),
        shared_preprocessing=SharedPreprocessingConfig(
            sensitivity_estimator_id=_string(
                shared["sensitivity_estimator_id"], "sensitivity_estimator_id"
            ),
            normalization_unit=_string(shared["normalization_unit"], "normalization_unit"),
            measurement_mask_role=_string(shared["measurement_mask_role"], "measurement_mask_role"),
        ),
        zero_filled_sense=ZeroFilledSenseConfig(
            enabled=zero["enabled"],  # type: ignore[arg-type]
            method_id=_string(zero["method_id"], "zero_filled_sense.method_id"),
        ),
        tv_sense=TVSenseConfig(
            enabled=tv["enabled"],  # type: ignore[arg-type]
            method_id=_string(tv["method_id"], "tv_sense.method_id"),
            objective_id=_string(tv["objective_id"], "tv_sense.objective_id"),
            maximum_iterations=tv["maximum_iterations"],  # type: ignore[arg-type]
            regularization_lambda=tv["regularization_lambda"],  # type: ignore[arg-type]
            initial_step_size=tv["initial_step_size"],  # type: ignore[arg-type]
            minimum_step_size=tv["minimum_step_size"],  # type: ignore[arg-type]
            backtracking_factor=tv["backtracking_factor"],  # type: ignore[arg-type]
            maximum_backtracking_steps=tv["maximum_backtracking_steps"],  # type: ignore[arg-type]
            armijo_coefficient=tv["armijo_coefficient"],  # type: ignore[arg-type]
            data_fidelity_nonincrease_tolerance=tv["data_fidelity_nonincrease_tolerance"],  # type: ignore[arg-type]
            gradient_tolerance=tv["gradient_tolerance"],  # type: ignore[arg-type]
            relative_objective_tolerance=tv["relative_objective_tolerance"],  # type: ignore[arg-type]
            smoothing_epsilon=tv["smoothing_epsilon"],  # type: ignore[arg-type]
        ),
    )


def load_classical_baselines_config(path: Path | str) -> ClassicalBaselinesConfig:
    """Load a UTF-8 YAML config through the strict parser."""

    resolved = Path(path)
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    return parse_classical_baselines_config(_require_mapping(raw, "config document"))


def classical_baseline_config_sha256(config: ClassicalBaselinesConfig) -> str:
    """Hash the parsed semantic config independently of YAML comments/layout."""

    if not isinstance(config, ClassicalBaselinesConfig):
        raise TypeError("config must be a parsed ClassicalBaselinesConfig")
    encoded = json.dumps(
        asdict(config),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_kspace(y_acquired: Tensor) -> None:
    if not isinstance(y_acquired, Tensor) or y_acquired.ndim != 4:
        raise ValueError("y_acquired must have shape [slices, coils, height, width]")
    if y_acquired.dtype not in _COMPLEX_DTYPES:
        raise TypeError("y_acquired must have dtype complex64 or complex128")
    if any(size <= 0 for size in y_acquired.shape):
        raise ValueError("y_acquired dimensions must be non-empty")


def _line_mask(mask: Tensor, *, width: int, device: torch.device, name: str) -> Tensor:
    if not isinstance(mask, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if mask.ndim != 1 or mask.shape[0] != width:
        raise ValueError(f"{name} must have shape ({width},)")
    if mask.device != device:
        raise ValueError(f"{name} must share the k-space device")
    if mask.is_complex():
        raise TypeError(f"{name} must be Boolean or real binary")
    if mask.dtype.is_floating_point and not bool(torch.isfinite(mask).all().item()):
        raise ValueError(f"{name} must contain only finite values")
    try:
        binary = bool(torch.all((mask == 0) | (mask == 1)).item())
    except RuntimeError as exc:
        raise TypeError(f"{name} must be Boolean or real binary") from exc
    if not binary:
        raise ValueError(f"{name} must contain only binary values")
    return mask.to(dtype=torch.bool)


def _masked_kspace(kspace: Tensor, mask: Tensor) -> Tensor:
    view = mask.reshape((1,) * (kspace.ndim - 1) + (mask.numel(),))
    return torch.where(view, kspace, torch.zeros((), dtype=kspace.dtype, device=kspace.device))


def _prepare_baseline_inputs(
    y_acquired: Tensor,
    full_mask: Tensor,
    theta_mask: Tensor,
    acs_mask: Tensor,
) -> _PreparedInputs:
    _validate_kspace(y_acquired)
    width = int(y_acquired.shape[-1])
    full = _line_mask(full_mask, width=width, device=y_acquired.device, name="full_mask")
    theta = _line_mask(theta_mask, width=width, device=y_acquired.device, name="theta_mask")
    acs = _line_mask(acs_mask, width=width, device=y_acquired.device, name="acs_mask")
    if not bool(full.any().item()):
        raise ValueError("full_mask must select at least one acquired line")
    if bool(torch.any(theta & ~full).item()):
        raise ValueError("theta_mask must be a subset of full_mask")
    if bool(torch.any(acs & ~theta).item()):
        raise ValueError("acs_mask must be a subset of theta_mask")
    selected = y_acquired[..., full]
    if not bool(torch.isfinite(selected).all().item()):
        raise ValueError("acquired measurements must contain only finite values")

    y_theta = _masked_kspace(y_acquired, theta)
    preprocessing = preprocess_theta_kspace_per_slice(y_theta, theta, acs)
    scale_view = preprocessing.scale.reshape(-1, 1, 1, 1)
    normalized_y_full = _masked_kspace(y_acquired, full) / scale_view
    if not bool(torch.isfinite(normalized_y_full).all().item()):
        raise BaselineExecutionError("nonfinite_normalized_measurements")
    return _PreparedInputs(
        preprocessing=preprocessing,
        normalized_y_full=normalized_y_full,
        full_mask=full,
    )


def _normalized_sense_adjoint(y_full: Tensor, sensitivity: Tensor, full_mask: Tensor) -> Tensor:
    numerator = multi_coil_adjoint(y_full, sensitivity, full_mask)
    denominator = sensitivity.abs().square().sum(dim=-3)
    if not bool(torch.isfinite(denominator).all().item()) or bool((denominator <= 0).any().item()):
        raise BaselineExecutionError("invalid_sensitivity_power")
    return numerator / denominator


def _data_fidelity(
    image: Tensor,
    y_full: Tensor,
    sensitivity: Tensor,
    full_mask: Tensor,
) -> Tensor:
    predicted = multi_coil_forward(image, sensitivity, full_mask)
    residual = predicted - y_full
    selected = residual[..., full_mask]
    return 0.5 * selected.abs().square().mean()


def _relative_acquired_residual(
    image: Tensor,
    y_full: Tensor,
    sensitivity: Tensor,
    full_mask: Tensor,
) -> float:
    predicted = multi_coil_forward(image, sensitivity, full_mask)
    residual_power = (predicted[..., full_mask] - y_full[..., full_mask]).abs().square().sum()
    measurement_power = y_full[..., full_mask].abs().square().sum()
    epsilon = torch.finfo(y_full.real.dtype).tiny
    ratio = torch.sqrt(residual_power / torch.clamp(measurement_power, min=epsilon))
    value = float(ratio.detach().item())
    if not math.isfinite(value):
        raise BaselineExecutionError("nonfinite_data_fidelity")
    return value


def _smoothed_complex_tv(image: Tensor, epsilon: float) -> Tensor:
    # Interior forward differences define one fixed, versioned isotropic TV
    # discretisation.  Both real and imaginary gradients contribute through
    # the complex magnitude.
    dx = image[..., :-1, 1:] - image[..., :-1, :-1]
    dy = image[..., 1:, :-1] - image[..., :-1, :-1]
    epsilon_tensor = torch.as_tensor(epsilon, dtype=image.real.dtype, device=image.device)
    return torch.sqrt(dx.abs().square() + dy.abs().square() + epsilon_tensor.square()).mean()


def _objective(
    image: Tensor,
    prepared: _PreparedInputs,
    config: TVSenseConfig,
) -> tuple[Tensor, Tensor, Tensor]:
    data = _data_fidelity(
        image,
        prepared.normalized_y_full,
        prepared.preprocessing.sensitivity_maps,
        prepared.full_mask,
    )
    tv = _smoothed_complex_tv(image, config.smoothing_epsilon)
    return data + config.regularization_lambda * tv, data, tv


def _finite_scalar(value: Tensor, name: str) -> float:
    scalar = float(value.detach().item())
    if not math.isfinite(scalar):
        raise BaselineExecutionError(f"nonfinite_{name}")
    return scalar


def _run_tv_iterations(
    initial: Tensor,
    prepared: _PreparedInputs,
    config: TVSenseConfig,
) -> _TVState:
    image = initial.detach().clone()
    with torch.no_grad():
        initial_objective, initial_data, _ = _objective(image, prepared, config)
    objective_initial = _finite_scalar(initial_objective, "objective")
    data_initial = _finite_scalar(initial_data, "data_fidelity")
    previous_objective = objective_initial
    objective_final = objective_initial
    data_final = data_initial
    tv_final = _finite_scalar(_smoothed_complex_tv(image, config.smoothing_epsilon), "tv")
    current_step = config.initial_step_size
    converged = False
    stop_reason = "maximum_iterations"
    iterations_completed = 0

    for iteration in range(1, config.maximum_iterations + 1):
        variable = image.detach().requires_grad_(True)
        objective, current_data_tensor, _ = _objective(variable, prepared, config)
        objective_value = _finite_scalar(objective, "objective")
        current_data_value = _finite_scalar(current_data_tensor, "data_fidelity")
        (gradient,) = torch.autograd.grad(objective, variable, create_graph=False)
        if not bool(torch.isfinite(gradient).all().item()):
            raise BaselineExecutionError("nonfinite_gradient")
        gradient_rms = float(gradient.abs().square().mean().sqrt().detach().item())
        if not math.isfinite(gradient_rms):
            raise BaselineExecutionError("nonfinite_gradient")
        if gradient_rms <= config.gradient_tolerance:
            converged = True
            stop_reason = "gradient_tolerance"
            break

        gradient_energy = float(gradient.abs().square().sum().detach().item())
        step = min(current_step, config.initial_step_size)
        accepted: tuple[Tensor, float, float, float] | None = None
        for _ in range(config.maximum_backtracking_steps + 1):
            if step < config.minimum_step_size:
                break
            candidate = (variable - step * gradient).detach()
            with torch.no_grad():
                candidate_objective, candidate_data, candidate_tv = _objective(
                    candidate, prepared, config
                )
            candidate_value = _finite_scalar(candidate_objective, "objective")
            required = objective_value - config.armijo_coefficient * step * gradient_energy
            candidate_data_value = _finite_scalar(candidate_data, "data_fidelity")
            data_limit = (
                min(current_data_value, data_initial) + config.data_fidelity_nonincrease_tolerance
            )
            if candidate_value <= required and candidate_data_value <= data_limit:
                accepted = (
                    candidate,
                    candidate_value,
                    candidate_data_value,
                    _finite_scalar(candidate_tv, "tv"),
                )
                break
            step *= config.backtracking_factor

        if accepted is None:
            stop_reason = "minimum_step_size"
            break
        image, objective_final, data_final, tv_final = accepted
        iterations_completed = iteration
        current_step = step
        denominator = max(abs(previous_objective), torch.finfo(image.real.dtype).eps)
        relative_change = abs(previous_objective - objective_final) / denominator
        previous_objective = objective_final
        if relative_change <= config.relative_objective_tolerance:
            converged = True
            stop_reason = "relative_objective_tolerance"
            break

    if objective_final > objective_initial + 32 * torch.finfo(image.real.dtype).eps:
        raise BaselineExecutionError("nonmonotone_objective")
    if data_final > data_initial + config.data_fidelity_nonincrease_tolerance:
        raise BaselineExecutionError("nonmonotone_data_fidelity")
    return _TVState(
        reconstruction=image,
        iterations_completed=iterations_completed,
        converged=converged,
        stop_reason=stop_reason,
        objective_initial=objective_initial,
        objective_final=objective_final,
        data_fidelity_initial=data_initial,
        data_fidelity_final=data_final,
        tv_penalty_final=tv_final,
    )


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        _synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _peak_memory(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    _synchronize(device)
    return int(torch.cuda.max_memory_allocated(device))


def _resource_bounded[ResultT](
    device: torch.device,
    operation: Callable[[], ResultT],
) -> tuple[ResultT, float, int | None]:
    _reset_peak_memory(device)
    _synchronize(device)
    started = time.perf_counter()
    try:
        result = operation()
        _synchronize(device)
    except torch.cuda.OutOfMemoryError as exc:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        raise BaselineExecutionError("out_of_memory") from exc
    elapsed = time.perf_counter() - started
    if not math.isfinite(elapsed) or elapsed < 0.0:
        raise BaselineExecutionError("invalid_elapsed_time")
    return result, float(elapsed), _peak_memory(device)


def run_zero_filled_sense(
    *,
    y_acquired: Tensor,
    full_mask: Tensor,
    theta_mask: Tensor,
    acs_mask: Tensor,
    config: ClassicalBaselinesConfig,
) -> BaselineResult:
    """Run the normalized-adjoint zero-filled SENSE engineering candidate.

    Values outside ``full_mask`` are defensively ignored.  Per-slice scale and
    sensitivity maps are estimated only from ``theta_mask``/ACS measurements;
    the final adjoint then uses every line selected by the same full acquired
    mask used by the primary method.
    """

    if not isinstance(config, ClassicalBaselinesConfig):
        raise TypeError("config must be a parsed ClassicalBaselinesConfig")
    device = y_acquired.device if isinstance(y_acquired, Tensor) else torch.device("cpu")

    def operation() -> tuple[_PreparedInputs, Tensor, float, float]:
        prepared = _prepare_baseline_inputs(y_acquired, full_mask, theta_mask, acs_mask)
        normalized = _normalized_sense_adjoint(
            prepared.normalized_y_full,
            prepared.preprocessing.sensitivity_maps,
            prepared.full_mask,
        )
        data = _finite_scalar(
            _data_fidelity(
                normalized,
                prepared.normalized_y_full,
                prepared.preprocessing.sensitivity_maps,
                prepared.full_mask,
            ),
            "data_fidelity",
        )
        relative = _relative_acquired_residual(
            normalized,
            prepared.normalized_y_full,
            prepared.preprocessing.sensitivity_maps,
            prepared.full_mask,
        )
        reconstruction = unscale_complex_image(normalized, prepared.preprocessing.scale)
        return prepared, reconstruction, data, relative

    (prepared, reconstruction, data, relative), elapsed, peak_memory = _resource_bounded(
        device, operation
    )
    diagnostics = BaselineDiagnostics(
        method_id=config.zero_filled_sense.method_id,
        objective_id=None,
        iterations_completed=0,
        converged=True,
        stop_reason="closed_form_normalized_adjoint",
        objective_initial=None,
        objective_final=None,
        data_fidelity_initial=data,
        data_fidelity_final=data,
        relative_acquired_residual_final=relative,
        tv_penalty_final=None,
        elapsed_seconds=elapsed,
        peak_gpu_memory_bytes=peak_memory,
        acquired_line_count=int(prepared.full_mask.sum().item()),
        config_semantic_sha256=classical_baseline_config_sha256(config),
    )
    return BaselineResult(reconstruction=reconstruction.detach(), diagnostics=diagnostics)


def run_complex_tv_sense(
    *,
    y_acquired: Tensor,
    full_mask: Tensor,
    theta_mask: Tensor,
    acs_mask: Tensor,
    config: ClassicalBaselinesConfig,
) -> BaselineResult:
    r"""Minimize a fixed smoothed complex-TV SENSE engineering objective.

    The objective is

    .. math::

       \frac{1}{2N_\Omega}\|M_\Omega F Sx-y_\Omega\|_2^2
       + \lambda\,\operatorname{mean}\sqrt{|D_xx|^2+|D_yx|^2+\epsilon^2}.

    Here ``full_mask`` is :math:`\Omega`, so the data-fidelity term uses all
    acquired measurements and no held-out reference.  Deterministic Armijo
    backtracking makes the fixed objective monotone, while a separately locked
    tolerance prevents an accepted iterate from worsening acquired-data
    fidelity beyond the initial normalized adjoint.  This is an auditable
    engineering candidate, not a claim of faithful parity with a published
    CS-SENSE implementation.
    """

    if not isinstance(config, ClassicalBaselinesConfig):
        raise TypeError("config must be a parsed ClassicalBaselinesConfig")
    device = y_acquired.device if isinstance(y_acquired, Tensor) else torch.device("cpu")

    def operation() -> tuple[_PreparedInputs, _TVState, Tensor, float]:
        prepared = _prepare_baseline_inputs(y_acquired, full_mask, theta_mask, acs_mask)
        initial = _normalized_sense_adjoint(
            prepared.normalized_y_full,
            prepared.preprocessing.sensitivity_maps,
            prepared.full_mask,
        )
        state = _run_tv_iterations(initial, prepared, config.tv_sense)
        relative = _relative_acquired_residual(
            state.reconstruction,
            prepared.normalized_y_full,
            prepared.preprocessing.sensitivity_maps,
            prepared.full_mask,
        )
        reconstruction = unscale_complex_image(
            state.reconstruction,
            prepared.preprocessing.scale,
        )
        return prepared, state, reconstruction, relative

    (prepared, state, reconstruction, relative), elapsed, peak_memory = _resource_bounded(
        device, operation
    )
    diagnostics = BaselineDiagnostics(
        method_id=config.tv_sense.method_id,
        objective_id=config.tv_sense.objective_id,
        iterations_completed=state.iterations_completed,
        converged=state.converged,
        stop_reason=state.stop_reason,
        objective_initial=state.objective_initial,
        objective_final=state.objective_final,
        data_fidelity_initial=state.data_fidelity_initial,
        data_fidelity_final=state.data_fidelity_final,
        relative_acquired_residual_final=relative,
        tv_penalty_final=state.tv_penalty_final,
        elapsed_seconds=elapsed,
        peak_gpu_memory_bytes=peak_memory,
        acquired_line_count=int(prepared.full_mask.sum().item()),
        config_semantic_sha256=classical_baseline_config_sha256(config),
    )
    return BaselineResult(reconstruction=reconstruction.detach(), diagnostics=diagnostics)


def run_classical_baseline(
    method: Literal["zero_filled_sense", "complex_tv_sense"],
    *,
    y_acquired: Tensor,
    full_mask: Tensor,
    theta_mask: Tensor,
    acs_mask: Tensor,
    config: ClassicalBaselinesConfig,
) -> BaselineResult:
    """Dispatch one explicitly named engineering baseline candidate."""

    arguments: dict[str, Any] = {
        "y_acquired": y_acquired,
        "full_mask": full_mask,
        "theta_mask": theta_mask,
        "acs_mask": acs_mask,
        "config": config,
    }
    if method == "zero_filled_sense":
        return run_zero_filled_sense(**arguments)
    if method == "complex_tv_sense":
        return run_complex_tv_sense(**arguments)
    raise ValueError("method must be zero_filled_sense or complex_tv_sense")
