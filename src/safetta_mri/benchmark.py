"""Paired, leakage-bounded volume evaluation for the SafeTTA-MRI factorial.

This module is the formal execution boundary for the four cells ``B3``, ``B4``,
``B5``, and ``P``.  It deliberately accepts in-memory, pseudonymised volume
records rather than filesystem paths.  One acquisition operator and one
theta/lambda/gamma partition are constructed per volume/condition/mask-seed
tuple and are reused by all four cells.  Fully sampled references become
visible only after latent selection and the final acquired-data reconstruction.

The runner does not write a run ledger.  It returns path-free, JSON-safe records
that contain the identifiers and hashes required by the ledger boundary.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn

from safetta_mri.adaptation import (
    GuardedAdaptationConfig,
    GuardedAdaptationResult,
    ReconstructionPhase,
    freeze_reconstructor,
    guarded_latent_adaptation,
    reconstruct_final_full_measurements,
)
from safetta_mri.fastmri import center_crop_prediction
from safetta_mri.masks import MaskFamily, generate_cartesian_mask
from safetta_mri.metrics import VolumeMetricRecord, evaluate_volume
from safetta_mri.operators import multi_coil_forward
from safetta_mri.preprocessing import (
    ACS_SENSITIVITY_ESTIMATOR_ID,
    ThetaPreprocessing,
    preprocess_theta_kspace_per_slice,
    unscale_complex_image,
)
from safetta_mri.slice_selection import (
    SLICE_SELECTOR_VERSION,
    AdaptationSliceSelection,
    select_adaptation_slices,
)
from safetta_mri.splits import CartesianMaskSplit, split_cartesian_mask
from safetta_mri.system import (
    ConditionedReconstructionSystem,
    FixedDescriptorOperatorInitializer,
    LatentReconstructionAdapter,
    SpatialOperatorInitializer,
)

__all__ = [
    "SLICE_SELECTOR_VERSION",
    "BenchmarkCheckpointSet",
    "BenchmarkCondition",
    "BenchmarkProtocol",
    "MethodCheckpoint",
    "MethodOutcome",
    "VolumeCase",
    "assert_json_safe",
    "build_slice_role_manifest",
    "module_state_sha256",
    "run_paired_volume_benchmark",
]

MethodId = Literal["B3", "B4", "B5", "P"]
TerminalStatus = Literal["completed", "completed_with_fallback", "failed"]

_METHODS: tuple[MethodId, ...] = ("B3", "B4", "B5", "P")
_ADAPTED_METHODS = frozenset({"B4", "P"})
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SAFE_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")


def _require_sha256(value: str, name: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase hexadecimal SHA-256 digest")
    return value


def _require_identifier(value: str, name: str) -> str:
    if not isinstance(value, str) or _SAFE_IDENTIFIER.fullmatch(value) is None:
        raise ValueError(
            f"{name} must be a non-empty pseudonymous identifier containing only "
            "letters, digits, dot, underscore, or hyphen"
        )
    if value in {".", ".."}:
        raise ValueError(f"{name} must not be a path segment")
    return value


def _require_seed(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be real numeric data")
    try:
        normalized = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be real numeric data") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    return normalized


def _tensor_sha256(tensor: Tensor) -> str:
    value = tensor.detach().resolve_conj().resolve_neg().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("ascii"))
    # Viewing a scalar directly as bytes is disallowed because the element size
    # changes; flattening preserves its exact storage while giving it one axis.
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes(order="C"))
    return digest.hexdigest()


def module_state_sha256(module: nn.Module) -> str:
    """Hash a module state deterministically without serialising a pickle."""

    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module")
    digest = hashlib.sha256()
    state = module.state_dict()
    for name in sorted(state):
        tensor = state[name]
        if tensor.device.type == "meta":
            raise ValueError("module state cannot contain meta tensors")
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_tensor_sha256(tensor).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def _stable_seed(base_seed: int, *identity: str) -> int:
    payload = json.dumps([base_seed, *identity], ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63)


def _canonical_hash(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _looks_absolute_path(value: str) -> bool:
    return value.startswith(("/", "\\\\")) or _WINDOWS_ABSOLUTE.match(value) is not None


def assert_json_safe(value: object, *, location: str = "$") -> None:
    """Fail closed on non-JSON values, non-finite numbers, and absolute paths."""

    if value is None or isinstance(value, (str, int, bool)):
        if isinstance(value, str) and _looks_absolute_path(value):
            raise ValueError(f"absolute filesystem path is forbidden at {location}")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite JSON number at {location}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"JSON object key at {location} must be a string")
            assert_json_safe(item, location=f"{location}.{key}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, item in enumerate(value):
            assert_json_safe(item, location=f"{location}[{index}]")
        return
    raise TypeError(f"value at {location} is not JSON-compatible: {type(value).__name__}")


@dataclass(frozen=True, slots=True)
class BenchmarkCondition:
    """One frozen retrospective Cartesian test condition."""

    condition_id: str
    family: MaskFamily
    effective_acceleration: float
    acs_fraction: float

    def __post_init__(self) -> None:
        _require_identifier(self.condition_id, "condition_id")
        if self.family not in ("variable_density_random", "jittered_equispaced"):
            raise ValueError("condition family is not a supported formal mask family")
        acceleration = _finite_float(self.effective_acceleration, "effective_acceleration")
        acs_fraction = _finite_float(self.acs_fraction, "acs_fraction")
        if acceleration < 1.0:
            raise ValueError("effective_acceleration must be at least one")
        if not 0.0 < acs_fraction <= 1.0:
            raise ValueError("acs_fraction must lie in (0, 1]")


@dataclass(frozen=True, slots=True)
class VolumeCase:
    """In-memory contract for one independent pseudonymised acquisition volume.

    ``full_kspace`` is the fully sampled complex multi-coil encoding reference
    with shape ``[slices, coils, height, width]``. ``target_magnitude`` is the
    explicitly prepared, official magnitude target with shape
    ``[slices, target_width, target_width]``.  The target must already have
    undergone fastMRI's target-width square crop.  No source path is present in
    this record or emitted downstream.
    """

    volume_id: str
    full_kspace: Tensor = field(repr=False)
    target_magnitude: Tensor = field(repr=False)
    condition: BenchmarkCondition
    mask_seed: int
    training_seed: int

    def __post_init__(self) -> None:
        _require_identifier(self.volume_id, "volume_id")
        _require_seed(self.mask_seed, "mask_seed")
        _require_seed(self.training_seed, "training_seed")
        if not isinstance(self.condition, BenchmarkCondition):
            raise TypeError("condition must be a BenchmarkCondition")
        kspace = self.full_kspace
        target = self.target_magnitude
        if not isinstance(kspace, Tensor) or kspace.ndim != 4:
            raise ValueError("full_kspace must have shape [slices, coils, height, width]")
        if kspace.dtype not in (torch.complex64, torch.complex128):
            raise TypeError("full_kspace must have complex64 or complex128 dtype")
        if any(size <= 0 for size in kspace.shape):
            raise ValueError("full_kspace dimensions must be non-empty")
        if not bool(torch.isfinite(kspace).all().item()):
            raise ValueError("full_kspace must contain only finite complex values")
        if not isinstance(target, Tensor) or target.ndim != 3:
            raise ValueError("target_magnitude must have shape [slices, height, width]")
        if not target.dtype.is_floating_point or target.is_complex():
            raise TypeError("target_magnitude must have a real floating dtype")
        if target.device != kspace.device:
            raise ValueError("target_magnitude and full_kspace must share a device")
        if target.shape[0] != kspace.shape[0]:
            raise ValueError("target_magnitude and full_kspace slice counts must match")
        if target.shape[-2] != target.shape[-1]:
            raise ValueError("target_magnitude must be pre-cropped to target-width square shape")
        if target.shape[-2] > kspace.shape[-2] or target.shape[-1] > kspace.shape[-1]:
            raise ValueError("target_magnitude crop cannot exceed the encoding matrix")
        if not bool(torch.isfinite(target).all().item()):
            raise ValueError("target_magnitude must contain only finite values")
        if bool((target < 0).any().item()):
            raise ValueError("target_magnitude cannot contain negative values")
        if not bool((target.max() > 0).item()):
            raise ValueError("target_magnitude must have a positive data range")


@dataclass(frozen=True, slots=True)
class BenchmarkProtocol:
    """Frozen orchestration settings and provenance hashes."""

    config_sha256: str
    protocol_sha256: str
    implementation_sha256: str
    execution_scope: Literal["engineering_fixture", "sealed_formal"] = "engineering_fixture"
    seal_sha256: str | None = None
    sensitivity_validation_sha256: str | None = None
    sensitivity_formal_use_approved: bool = False
    adaptation: GuardedAdaptationConfig = field(default_factory=GuardedAdaptationConfig)
    requested_adaptation_slices: int = 8
    adaptation_edge_fraction: float = 0.1
    short_volume_policy: Literal["use_all_eligible", "error"] = "use_all_eligible"
    split_fractions: tuple[float, float, float] = (0.70, 0.20, 0.10)
    split_frequency_bands: int = 4
    min_lambda_lines: int = 4
    min_gamma_lines: int = 2

    def __post_init__(self) -> None:
        _require_sha256(self.config_sha256, "config_sha256")
        _require_sha256(self.protocol_sha256, "protocol_sha256")
        _require_sha256(self.implementation_sha256, "implementation_sha256")
        if self.execution_scope not in ("engineering_fixture", "sealed_formal"):
            raise ValueError("execution_scope must be engineering_fixture or sealed_formal")
        if not isinstance(self.sensitivity_formal_use_approved, bool):
            raise TypeError("sensitivity_formal_use_approved must be Boolean")
        if self.execution_scope == "sealed_formal":
            if self.seal_sha256 is None or self.sensitivity_validation_sha256 is None:
                raise ValueError(
                    "sealed_formal execution requires seal and sensitivity-validation hashes"
                )
            _require_sha256(self.seal_sha256, "seal_sha256")
            _require_sha256(
                self.sensitivity_validation_sha256,
                "sensitivity_validation_sha256",
            )
            if not self.sensitivity_formal_use_approved:
                raise ValueError(
                    "sealed_formal execution requires an accepted sensitivity validation"
                )
        else:
            if self.seal_sha256 is not None:
                _require_sha256(self.seal_sha256, "seal_sha256")
            if self.sensitivity_validation_sha256 is not None:
                _require_sha256(
                    self.sensitivity_validation_sha256,
                    "sensitivity_validation_sha256",
                )
        if not isinstance(self.adaptation, GuardedAdaptationConfig):
            raise TypeError("adaptation must be GuardedAdaptationConfig")
        if (
            isinstance(self.requested_adaptation_slices, bool)
            or not isinstance(self.requested_adaptation_slices, int)
            or self.requested_adaptation_slices <= 0
        ):
            raise ValueError("requested_adaptation_slices must be a positive integer")
        edge = _finite_float(self.adaptation_edge_fraction, "adaptation_edge_fraction")
        if not 0.0 <= edge < 0.5:
            raise ValueError("adaptation_edge_fraction must lie in [0, 0.5)")
        if self.short_volume_policy not in ("use_all_eligible", "error"):
            raise ValueError("invalid short_volume_policy")
        fractions = tuple(_finite_float(value, "split_fractions") for value in self.split_fractions)
        if len(fractions) != 3 or any(value <= 0 for value in fractions):
            raise ValueError("split_fractions must contain three positive values")
        if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("split_fractions must sum to one")
        for value, name, minimum in (
            (self.split_frequency_bands, "split_frequency_bands", 1),
            (self.min_lambda_lines, "min_lambda_lines", 0),
            (self.min_gamma_lines, "min_gamma_lines", 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")


@dataclass(frozen=True, slots=True)
class MethodCheckpoint:
    """One in-memory source state with declared and independently verified hashes."""

    system: ConditionedReconstructionSystem = field(repr=False)
    artifact_sha256: str
    state_sha256: str
    training_seed: int

    def __post_init__(self) -> None:
        if not isinstance(self.system, ConditionedReconstructionSystem):
            raise TypeError("system must be a ConditionedReconstructionSystem")
        _require_sha256(self.artifact_sha256, "artifact_sha256")
        _require_sha256(self.state_sha256, "state_sha256")
        _require_seed(self.training_seed, "training_seed")
        actual = module_state_sha256(self.system)
        if actual != self.state_sha256:
            raise ValueError("declared state_sha256 does not match the in-memory source state")

    @classmethod
    def from_system(
        cls,
        system: ConditionedReconstructionSystem,
        *,
        artifact_sha256: str,
        training_seed: int,
    ) -> MethodCheckpoint:
        """Create a checkpoint descriptor while computing the state digest."""

        return cls(
            system=system,
            artifact_sha256=artifact_sha256,
            state_sha256=module_state_sha256(system),
            training_seed=training_seed,
        )


@dataclass(frozen=True, slots=True)
class BenchmarkCheckpointSet:
    """Four method assignments constrained to exactly two shared source states."""

    b3: MethodCheckpoint
    b4: MethodCheckpoint
    b5: MethodCheckpoint
    p: MethodCheckpoint

    def __post_init__(self) -> None:
        assignments = (self.b3, self.b4, self.b5, self.p)
        if not all(isinstance(item, MethodCheckpoint) for item in assignments):
            raise TypeError("all checkpoint assignments must be MethodCheckpoint values")
        if self.b3.system is not self.b4.system:
            raise ValueError("B3 and B4 must reference exactly one shared fixed source system")
        if self.b5.system is not self.p.system:
            raise ValueError("B5 and P must reference exactly one shared spatial source system")
        if (self.b3.artifact_sha256, self.b3.state_sha256) != (
            self.b4.artifact_sha256,
            self.b4.state_sha256,
        ):
            raise ValueError("B3 and B4 source checkpoint hashes must match exactly")
        if (self.b5.artifact_sha256, self.b5.state_sha256) != (
            self.p.artifact_sha256,
            self.p.state_sha256,
        ):
            raise ValueError("B5 and P source checkpoint hashes must match exactly")
        seeds = {checkpoint.training_seed for checkpoint in assignments}
        if len(seeds) != 1:
            raise ValueError("all four paired cells must use one common training seed")
        if not isinstance(self.b3.system.initializer, FixedDescriptorOperatorInitializer):
            raise ValueError("B3/B4 must use the fixed-descriptor initializer")
        if not isinstance(self.b5.system.initializer, SpatialOperatorInitializer):
            raise ValueError("B5/P must use the spatial operator initializer")

    def for_method(self, method: MethodId) -> MethodCheckpoint:
        return {"B3": self.b3, "B4": self.b4, "B5": self.b5, "P": self.p}[method]


@dataclass(frozen=True, slots=True)
class _SharedAcquisition:
    full_mask: Tensor
    theta_mask: Tensor
    lambda_mask: Tensor
    gamma_mask: Tensor
    acs_mask: Tensor
    preprocessing: ThetaPreprocessing
    normalized_y_lambda: Tensor
    normalized_y_gamma: Tensor
    normalized_y_full: Tensor
    actual_effective_acceleration: float
    actual_acs_fraction: float
    realized_mask_seed: int
    split_seed: int
    mask_sha256: str
    partition_sha256: str
    mask_metadata: dict[str, int | float | str]


@dataclass(frozen=True, slots=True)
class MethodOutcome:
    """One terminal record for one expected volume/method design cell."""

    method: MethodId
    status: TerminalStatus
    record: dict[str, object]

    def __post_init__(self) -> None:
        if self.method not in _METHODS:
            raise ValueError("unknown method identifier")
        if self.status not in ("completed", "completed_with_fallback", "failed"):
            raise ValueError("outcome must have an explicit terminal status")
        if self.record.get("method") != self.method or self.record.get("status") != self.status:
            raise ValueError("outcome envelope and record disagree")
        assert_json_safe(self.record)

    def to_dict(self) -> dict[str, object]:
        return dict(self.record)


class _MethodFailure(RuntimeError):
    def __init__(self, code: str, stage: str) -> None:
        super().__init__(code)
        self.code = code
        self.stage = stage


def _masked_kspace(full_kspace: Tensor, mask: Tensor) -> Tensor:
    view = mask.reshape((1,) * (full_kspace.ndim - 1) + (mask.numel(),))
    return full_kspace * view.to(dtype=full_kspace.real.dtype)


def _numpy_split_mask(mask: np.ndarray[Any, np.dtype[np.bool_]], device: torch.device) -> Tensor:
    return torch.from_numpy(np.array(mask, dtype=np.bool_, copy=True)).to(device=device)


def _partition_hash(
    theta: Tensor,
    lambda_mask: Tensor,
    gamma: Tensor,
    split_seed: int,
) -> str:
    return _canonical_hash(
        {
            "theta_sha256": _tensor_sha256(theta),
            "lambda_sha256": _tensor_sha256(lambda_mask),
            "gamma_sha256": _tensor_sha256(gamma),
            "split_seed": split_seed,
        }
    )


def _prepare_shared(case: VolumeCase, protocol: BenchmarkProtocol) -> _SharedAcquisition:
    width = int(case.full_kspace.shape[-1])
    realized_mask_seed = _stable_seed(
        case.mask_seed,
        "formal-acquisition-mask-v1",
        case.volume_id,
        case.condition.condition_id,
    )
    full_mask_cpu, metadata = generate_cartesian_mask(
        width,
        case.condition.effective_acceleration,
        case.condition.acs_fraction,
        realized_mask_seed,
        family=case.condition.family,
    )
    split: CartesianMaskSplit = split_cartesian_mask(
        full_mask_cpu.numpy(),
        volume_id=case.volume_id,
        condition_id=case.condition.condition_id,
        mask_seed=case.mask_seed,
        acs_width=metadata.acs_count,
        fractions=protocol.split_fractions,
        n_frequency_bands=protocol.split_frequency_bands,
        min_lambda_lines=protocol.min_lambda_lines,
        min_gamma_lines=protocol.min_gamma_lines,
    )
    device = case.full_kspace.device
    full_mask = full_mask_cpu.to(device=device)
    theta = _numpy_split_mask(split.theta, device)
    lambda_mask = _numpy_split_mask(split.lambda_opt, device)
    gamma = _numpy_split_mask(split.gamma_guard, device)
    acs = torch.zeros(width, dtype=torch.bool, device=device)
    acs[metadata.acs_start : metadata.acs_stop] = True

    y_theta = _masked_kspace(case.full_kspace, theta)
    preprocessing = preprocess_theta_kspace_per_slice(y_theta, theta, acs)
    scale_view = preprocessing.scale.reshape(-1, 1, 1, 1)
    normalized_y_lambda = _masked_kspace(case.full_kspace, lambda_mask) / scale_view
    normalized_y_gamma = _masked_kspace(case.full_kspace, gamma) / scale_view
    normalized_y_full = _masked_kspace(case.full_kspace, full_mask) / scale_view
    partition_sha = _partition_hash(theta, lambda_mask, gamma, split.seed)
    return _SharedAcquisition(
        full_mask=full_mask,
        theta_mask=theta,
        lambda_mask=lambda_mask,
        gamma_mask=gamma,
        acs_mask=acs,
        preprocessing=preprocessing,
        normalized_y_lambda=normalized_y_lambda,
        normalized_y_gamma=normalized_y_gamma,
        normalized_y_full=normalized_y_full,
        actual_effective_acceleration=metadata.actual_effective_acceleration,
        actual_acs_fraction=metadata.acs_count / metadata.width,
        realized_mask_seed=realized_mask_seed,
        split_seed=split.seed,
        mask_sha256=_tensor_sha256(full_mask),
        partition_sha256=partition_sha,
        mask_metadata=metadata.as_dict(),
    )


def _module_device(module: nn.Module) -> torch.device | None:
    devices = {tensor.device for tensor in (*module.parameters(), *module.buffers())}
    if not devices:
        return None
    if len(devices) != 1:
        raise ValueError("source system parameters and buffers must share one device")
    return next(iter(devices))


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


def _safe_peak_memory(device: torch.device) -> int | None:
    """Read peak allocation without turning post-OOM accounting into another failure."""

    try:
        return _peak_memory(device)
    except (RuntimeError, torch.cuda.OutOfMemoryError):  # pragma: no cover - device dependent
        return None


def _clear_cuda_after_oom(device: torch.device) -> None:
    """Release cached CUDA blocks after an OOM while preserving the terminal record."""

    if device.type != "cuda":
        return
    # A failed kernel can also make synchronization fail.
    with suppress(RuntimeError, torch.cuda.OutOfMemoryError):  # pragma: no cover
        torch.cuda.synchronize(device)
    torch.cuda.empty_cache()


def _elapsed(device: torch.device, function: Any) -> tuple[Any, float]:
    _synchronize(device)
    started = time.perf_counter()
    result = function()
    _synchronize(device)
    duration = time.perf_counter() - started
    if not math.isfinite(duration) or duration < 0.0:  # pragma: no cover - clock contract
        raise RuntimeError("invalid monotonic timing result")
    return result, float(duration)


def _slice_role_sha256(selection: AdaptationSliceSelection) -> str:
    """Hash the complete, image-blind slice-role assignment."""

    return _canonical_hash(
        {
            "schema_version": 1,
            "selector_version": SLICE_SELECTOR_VERSION,
            "number_of_slices": selection.number_of_slices,
            "primary_evaluation_indices": list(range(selection.number_of_slices)),
            "adaptation_indices": list(selection.adaptation_indices),
            "non_adaptation_indices": list(selection.non_adaptation_indices),
        }
    )


def _slice_role_record(
    volume_id: str,
    selection: AdaptationSliceSelection,
) -> dict[str, object]:
    _require_identifier(volume_id, "volume_id")
    record: dict[str, object] = {
        "volume_id": volume_id,
        "selector_version": SLICE_SELECTOR_VERSION,
        "n_slices": selection.number_of_slices,
        "adaptation_indices": list(selection.adaptation_indices),
        "non_adaptation_indices": list(selection.non_adaptation_indices),
        "primary_evaluation_indices": list(range(selection.number_of_slices)),
        "slice_role_sha256": _slice_role_sha256(selection),
    }
    assert_json_safe(record)
    return record


def build_slice_role_manifest(
    volume_slices: Mapping[str, int],
    *,
    requested: int = 8,
    edge_fraction: float = 0.1,
    short_volume_policy: Literal["use_all_eligible", "error"] = "use_all_eligible",
) -> dict[str, object]:
    """Build a canonical, image-blind slice-role lock without filesystem I/O.

    The input contains only pseudonymous volume identifiers and slice counts.
    Sorting identifiers makes the manifest independent of mapping insertion
    order.  The top-level digest covers the selector settings and every volume
    role record; callers may seal or persist the returned JSON-safe value at a
    separate provenance boundary.
    """

    if not isinstance(volume_slices, Mapping):
        raise TypeError("volume_slices must be a mapping of volume_id to slice count")
    if not volume_slices:
        raise ValueError("volume_slices must contain at least one volume")
    normalized: list[tuple[str, int]] = []
    for volume_id, n_slices in volume_slices.items():
        _require_identifier(volume_id, "volume_id")
        if isinstance(n_slices, bool) or not isinstance(n_slices, int) or n_slices <= 0:
            raise ValueError("each volume slice count must be a positive integer")
        normalized.append((volume_id, n_slices))
    normalized.sort(key=lambda item: item[0])

    records = [
        _slice_role_record(
            volume_id,
            select_adaptation_slices(
                n_slices,
                requested=requested,
                edge_fraction=edge_fraction,
                short_volume_policy=short_volume_policy,
            ),
        )
        for volume_id, n_slices in normalized
    ]
    payload: dict[str, object] = {
        "schema_version": 1,
        "selector_version": SLICE_SELECTOR_VERSION,
        "selector_settings": {
            "requested": requested,
            "edge_fraction": edge_fraction,
            "short_volume_policy": short_volume_policy,
        },
        "volumes": records,
    }
    manifest = dict(payload)
    manifest["manifest_sha256"] = _canonical_hash(payload)
    assert_json_safe(manifest)
    return manifest


def _metric_dict(
    record: VolumeMetricRecord,
    *,
    slice_role_sha256: str,
) -> dict[str, object]:
    output: dict[str, object] = record.to_dict()
    output["slice_role_sha256"] = _require_sha256(slice_role_sha256, "slice_role_sha256")
    psnr = float(output.pop("psnr"))
    if math.isinf(psnr) and psnr > 0:
        output["psnr_db"] = None
        output["psnr_is_positive_infinity"] = True
    else:
        output["psnr_db"] = psnr
        output["psnr_is_positive_infinity"] = False
    output["nmse_is_zero"] = float(record.nmse) == 0.0
    assert_json_safe(output)
    return output


def _evaluate_subset(
    reconstruction: Tensor,
    case: VolumeCase,
    shared: _SharedAcquisition,
    indices: tuple[int, ...],
    slice_role_sha256: str,
) -> dict[str, object] | None:
    if not indices:
        return None
    index = torch.tensor(indices, dtype=torch.long, device=reconstruction.device)
    reconstructed_subset = reconstruction.index_select(0, index)
    target_subset = case.target_magnitude.index_select(0, index)
    sensitivity_subset = shared.preprocessing.sensitivity_maps.index_select(0, index)
    predicted_kspace = multi_coil_forward(
        reconstructed_subset,
        sensitivity_subset,
        torch.ones_like(shared.full_mask),
    )
    reference_kspace = case.full_kspace.index_select(0, index)
    data_range = float(case.target_magnitude.max().item())
    record = evaluate_volume(
        center_crop_prediction(reconstructed_subset, target_subset),
        target_subset,
        volume_id=case.volume_id,
        data_range=data_range,
        reconstructed_kspace=predicted_kspace,
        full_reference_kspace=reference_kspace,
        acquired_mask=shared.full_mask,
        multi_coil_kspace=True,
    )
    return _metric_dict(record, slice_role_sha256=slice_role_sha256)


def _evaluate_reconstruction(
    reconstruction: Tensor,
    case: VolumeCase,
    shared: _SharedAcquisition,
    selection: AdaptationSliceSelection,
) -> tuple[dict[str, object], dict[str, object], dict[str, object] | None]:
    if tuple(reconstruction.shape) != (
        case.full_kspace.shape[0],
        case.full_kspace.shape[-2],
        case.full_kspace.shape[-1],
    ):
        raise _MethodFailure("invalid_reconstruction_shape", "final_reconstruction")
    if not reconstruction.is_complex():
        raise _MethodFailure("noncomplex_reconstruction", "final_reconstruction")
    if not bool(torch.isfinite(reconstruction).all().item()):
        raise _MethodFailure("nonfinite_output", "final_reconstruction")
    role_sha256 = _slice_role_sha256(selection)
    full_indices = tuple(range(case.full_kspace.shape[0]))
    full_metrics = _evaluate_subset(reconstruction, case, shared, full_indices, role_sha256)
    adaptation_metrics = _evaluate_subset(
        reconstruction,
        case,
        shared,
        selection.adaptation_indices,
        role_sha256,
    )
    non_adaptation_metrics = _evaluate_subset(
        reconstruction,
        case,
        shared,
        selection.non_adaptation_indices,
        role_sha256,
    )
    if full_metrics is None or adaptation_metrics is None:  # pragma: no cover - non-empty case
        raise RuntimeError("full and adaptation subsets cannot be empty")
    return full_metrics, adaptation_metrics, non_adaptation_metrics


def _base_record(
    *,
    case: VolumeCase,
    protocol: BenchmarkProtocol,
    checkpoints: BenchmarkCheckpointSet,
    method: MethodId,
    shared: _SharedAcquisition | None,
    selection: AdaptationSliceSelection | None,
) -> dict[str, object]:
    checkpoint = checkpoints.for_method(method)
    design_key = {
        "volume_id": case.volume_id,
        "condition_id": case.condition.condition_id,
        "mask_seed": case.mask_seed,
        "training_seed": case.training_seed,
        "method": method,
    }
    record: dict[str, object] = {
        "schema_version": 1,
        "run_id": _canonical_hash(design_key),
        "expected_design_key": design_key,
        "volume_id": case.volume_id,
        "condition_id": case.condition.condition_id,
        "method": method,
        "mask_seed": case.mask_seed,
        "training_seed": case.training_seed,
        "config_sha256": protocol.config_sha256,
        "protocol_sha256": protocol.protocol_sha256,
        "implementation_sha256": protocol.implementation_sha256,
        "execution_scope": protocol.execution_scope,
        "seal_sha256": protocol.seal_sha256,
        "checkpoint_artifact_sha256": checkpoint.artifact_sha256,
        "checkpoint_state_sha256": checkpoint.state_sha256,
        "sensitivity_estimator_id": ACS_SENSITIVITY_ESTIMATOR_ID,
        "normalization_unit": "slice_within_acquisition_volume",
        "sensitivity_validation_sha256": protocol.sensitivity_validation_sha256,
        "sensitivity_formal_use_approved": protocol.sensitivity_formal_use_approved,
        "target_access_phase": "offline_evaluation_only",
        "adaptation_target_access": False,
        "model_selection_target_access": False,
        "full_measurement_final_pass": True,
        "memory_scope": "end_to_end_method_peak_gpu_allocated_bytes",
        "residual_initialization": "zero_per_volume",
        "residual_initial_norm": 0.0 if method in _ADAPTED_METHODS else None,
    }
    if shared is not None:
        record.update(
            {
                "realized_mask_seed": shared.realized_mask_seed,
                "split_seed": shared.split_seed,
                "acquisition_mask_sha256": shared.mask_sha256,
                "partition_sha256": shared.partition_sha256,
                "mask_metadata": shared.mask_metadata,
                "split_counts": {
                    "theta": int(shared.theta_mask.sum().item()),
                    "lambda_opt": int(shared.lambda_mask.sum().item()),
                    "gamma_guard": int(shared.gamma_mask.sum().item()),
                },
            }
        )
    if selection is not None:
        role_record = _slice_role_record(case.volume_id, selection)
        record.update(
            {
                "slice_selector_version": role_record["selector_version"],
                "adaptation_indices": role_record["adaptation_indices"],
                "non_adaptation_indices": role_record["non_adaptation_indices"],
                "primary_evaluation_indices": role_record["primary_evaluation_indices"],
                "adaptation_slice_count": len(selection.adaptation_indices),
                "non_adaptation_slice_count": len(selection.non_adaptation_indices),
                "short_volume_used_all_eligible": selection.short_volume_used_all_eligible,
                "slice_role_sha256": role_record["slice_role_sha256"],
            }
        )
    return record


def _failure_outcome(
    *,
    case: VolumeCase,
    protocol: BenchmarkProtocol,
    checkpoints: BenchmarkCheckpointSet,
    method: MethodId,
    shared: _SharedAcquisition | None,
    selection: AdaptationSliceSelection | None,
    failure_code: str,
    failure_stage: str,
    peak_memory_bytes: int | None = None,
    adaptation_seconds: float | None = None,
) -> MethodOutcome:
    record = _base_record(
        case=case,
        protocol=protocol,
        checkpoints=checkpoints,
        method=method,
        shared=shared,
        selection=selection,
    )
    record.update(
        {
            "status": "failed",
            "fallback_used": False,
            "fallback_description": None,
            "failure_code": failure_code,
            "failure_stage": failure_stage,
            "failure_reason": f"{failure_code} during {failure_stage}",
            "metrics": None,
            "adaptation_subset_metrics": None,
            "non_adaptation_subset_metrics": None,
            "adaptation_seconds": adaptation_seconds,
            "frozen_inference_seconds": None,
            "final_inference_seconds": None,
            "peak_memory_bytes": peak_memory_bytes,
            "peak_memory_numerator_bytes": peak_memory_bytes,
            "frozen_peak_memory_bytes_denominator": None,
            "peak_memory_ratio_vs_frozen": None,
            "selected_latent_sha256": None,
            "n_reconstructed_slices": 0,
            "guard_audit": None,
            "guard_rolled_back": None,
            "guard_selected_baseline": None,
            "deployment_source_method": None,
            "full_measurement_final_pass": False,
        }
    )
    return MethodOutcome(method=method, status="failed", record=record)


def _classify_exception(error: BaseException, stage: str) -> tuple[str, str]:
    if isinstance(error, _MethodFailure):
        return error.code, error.stage
    if isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower():
        return "out_of_memory", stage
    if isinstance(error, (FloatingPointError, OverflowError)) or "non-finite" in str(error).lower():
        return "nonfinite_execution", stage
    return "execution_error", stage


def _guard_record(result: GuardedAdaptationResult) -> dict[str, object]:
    history = [asdict(item) for item in result.history]
    output: dict[str, object] = {
        "steps_completed": result.steps_completed,
        "best_step": result.best_step,
        "selected_step": result.selected_step,
        "baseline_guard_loss": result.baseline_guard_loss,
        "best_guard_loss": result.best_guard_loss,
        "selected_guard_loss": result.selected_guard_loss,
        "acceptance_gate_passed": result.acceptance_gate_passed,
        "stopped_early": result.stopped_early,
        "rolled_back": result.rolled_back,
        "stop_reason": result.stop_reason,
        "history": history,
    }
    assert_json_safe(output)
    return output


def _deploy_matching_frozen_fallback(
    adapted_failure: MethodOutcome,
    frozen_outcome: MethodOutcome,
) -> MethodOutcome:
    """Deploy a completed paired frozen output after an adapted-cell failure.

    This conversion is permitted only for the predeclared B4->B3 and P->B5
    relationships.  It preserves the adapted attempt's failure provenance and
    resource numerator while copying the frozen deployment's actual outputs.
    """

    relationship: dict[MethodId, MethodId] = {"B4": "B3", "P": "B5"}
    expected_frozen = relationship.get(adapted_failure.method)
    if expected_frozen is None:
        return adapted_failure
    if adapted_failure.status != "failed" or frozen_outcome.method != expected_frozen:
        return adapted_failure
    if frozen_outcome.status != "completed" or frozen_outcome.record.get("metrics") is None:
        return adapted_failure

    record = deepcopy(adapted_failure.record)
    record.update(
        {
            "status": "completed_with_fallback",
            "fallback_used": True,
            "fallback_description": (
                f"deployed matching frozen {expected_frozen} output after "
                f"{adapted_failure.method} execution failure"
            ),
            "metrics": deepcopy(frozen_outcome.record["metrics"]),
            "adaptation_subset_metrics": deepcopy(
                frozen_outcome.record["adaptation_subset_metrics"]
            ),
            "non_adaptation_subset_metrics": deepcopy(
                frozen_outcome.record["non_adaptation_subset_metrics"]
            ),
            "frozen_inference_seconds": frozen_outcome.record["frozen_inference_seconds"],
            "final_inference_seconds": frozen_outcome.record["final_inference_seconds"],
            "frozen_peak_memory_bytes_denominator": frozen_outcome.record["peak_memory_bytes"],
            "selected_latent_sha256": frozen_outcome.record["selected_latent_sha256"],
            "n_reconstructed_slices": frozen_outcome.record["n_reconstructed_slices"],
            "deployment_source_method": expected_frozen,
            "full_measurement_final_pass": True,
        }
    )
    numerator = record.get("peak_memory_numerator_bytes")
    denominator = record.get("frozen_peak_memory_bytes_denominator")
    record["peak_memory_ratio_vs_frozen"] = (
        numerator / denominator
        if isinstance(numerator, int) and isinstance(denominator, int) and denominator > 0
        else None
    )
    failure_reason = record.get("failure_reason")
    if not isinstance(failure_reason, str) or not failure_reason:
        raise RuntimeError("fallback deployment requires a non-empty failure_reason")
    return MethodOutcome(
        method=adapted_failure.method,
        status="completed_with_fallback",
        record=record,
    )


def _run_method(
    *,
    case: VolumeCase,
    protocol: BenchmarkProtocol,
    checkpoints: BenchmarkCheckpointSet,
    method: MethodId,
    shared: _SharedAcquisition,
    selection: AdaptationSliceSelection,
    frozen_memory_denominator: int | None,
) -> MethodOutcome:
    checkpoint = checkpoints.for_method(method)
    system = checkpoint.system
    device = case.full_kspace.device
    module_device = _module_device(system)
    if module_device is not None and module_device != device:
        return _failure_outcome(
            case=case,
            protocol=protocol,
            checkpoints=checkpoints,
            method=method,
            shared=shared,
            selection=selection,
            failure_code="device_mismatch",
            failure_stage="source_state_validation",
        )
    if checkpoint.training_seed != case.training_seed:
        return _failure_outcome(
            case=case,
            protocol=protocol,
            checkpoints=checkpoints,
            method=method,
            shared=shared,
            selection=selection,
            failure_code="training_seed_mismatch",
            failure_stage="source_state_validation",
        )
    if module_state_sha256(system) != checkpoint.state_sha256:
        return _failure_outcome(
            case=case,
            protocol=protocol,
            checkpoints=checkpoints,
            method=method,
            shared=shared,
            selection=selection,
            failure_code="source_state_mutated",
            failure_stage="source_state_validation",
        )

    system.eval().requires_grad_(False)
    reconstructor = freeze_reconstructor(LatentReconstructionAdapter(system.backbone))
    stage = "initializer"
    adaptation_seconds: float | None = 0.0 if method in _ADAPTED_METHODS else None
    _reset_peak_memory(device)
    try:
        with torch.no_grad():
            base_latent = system.operator_latent(
                shared.full_mask.to(dtype=case.full_kspace.real.dtype),
                shared.actual_effective_acceleration,
                shared.actual_acs_fraction,
            )
        if base_latent.ndim != 1 or not bool(torch.isfinite(base_latent).all().item()):
            raise _MethodFailure("invalid_base_latent", "initializer")

        adaptation_result: GuardedAdaptationResult | None = None
        selected_latent = base_latent.detach().clone()
        if method in _ADAPTED_METHODS:
            stage = "adaptation"
            index = torch.tensor(
                selection.adaptation_indices,
                dtype=torch.long,
                device=case.full_kspace.device,
            )

            def adapt() -> GuardedAdaptationResult:
                return guarded_latent_adaptation(
                    reconstructor=reconstructor,
                    y_theta=shared.preprocessing.normalized_input_kspace.index_select(0, index),
                    theta_mask=shared.theta_mask,
                    full_mask=shared.full_mask,
                    sensitivity=shared.preprocessing.sensitivity_maps.index_select(0, index),
                    base_latent=base_latent,
                    y_lambda=shared.normalized_y_lambda.index_select(0, index),
                    lambda_mask=shared.lambda_mask,
                    y_gamma=shared.normalized_y_gamma.index_select(0, index),
                    gamma_mask=shared.gamma_mask,
                    config=protocol.adaptation,
                )

            _synchronize(device)
            adaptation_started = time.perf_counter()
            try:
                adaptation_result = adapt()
            finally:
                # Preserve the attempted adaptation duration even when adaptation
                # raises (including OOM/non-finite execution) so a subsequently
                # deployed frozen fallback has an auditable resource numerator.
                with suppress(RuntimeError, torch.cuda.OutOfMemoryError):
                    _synchronize(device)
                attempted_duration = time.perf_counter() - adaptation_started
                if not math.isfinite(attempted_duration) or attempted_duration < 0.0:
                    raise RuntimeError("invalid monotonic adaptation timing result")
                adaptation_seconds = float(attempted_duration)
            if adaptation_result.stop_reason.startswith("nonfinite"):
                raise _MethodFailure("nonfinite_adaptation", "adaptation")
            selected_latent = adaptation_result.selected_latent
            if not bool(torch.isfinite(selected_latent).all().item()):
                raise _MethodFailure("nonfinite_selected_latent", "adaptation")

        stage = "final_reconstruction"

        def final_reconstruction() -> Tensor:
            return reconstruct_final_full_measurements(
                phase=ReconstructionPhase.FINAL_FULL_MEASUREMENTS,
                reconstructor=reconstructor,
                y_full=shared.normalized_y_full,
                full_mask=shared.full_mask,
                sensitivity=shared.preprocessing.sensitivity_maps,
                latent=selected_latent,
            )

        normalized_reconstruction, inference_seconds = _elapsed(device, final_reconstruction)
        reconstruction = unscale_complex_image(
            normalized_reconstruction, shared.preprocessing.scale
        )
        peak_memory = _safe_peak_memory(device)
        stage = "offline_evaluation"
        metrics, adaptation_metrics, non_adaptation_metrics = _evaluate_reconstruction(
            reconstruction, case, shared, selection
        )
    except Exception as error:
        failure_code, failure_stage = _classify_exception(error, stage)
        peak_memory = _safe_peak_memory(device)
        if failure_code == "out_of_memory":
            _clear_cuda_after_oom(device)
        return _failure_outcome(
            case=case,
            protocol=protocol,
            checkpoints=checkpoints,
            method=method,
            shared=shared,
            selection=selection,
            failure_code=failure_code,
            failure_stage=failure_stage,
            peak_memory_bytes=peak_memory,
            adaptation_seconds=adaptation_seconds,
        )

    # Guard checkpoint selection (including u=0 or rewinding to an earlier best
    # checkpoint) is the normal algorithm, not an execution-failure fallback.
    status: TerminalStatus = "completed"
    resolved_denominator = (
        peak_memory if method not in _ADAPTED_METHODS else frozen_memory_denominator
    )
    ratio: float | None = None
    if peak_memory is not None and resolved_denominator is not None and resolved_denominator > 0:
        ratio = peak_memory / resolved_denominator
    record = _base_record(
        case=case,
        protocol=protocol,
        checkpoints=checkpoints,
        method=method,
        shared=shared,
        selection=selection,
    )
    record.update(
        {
            "status": status,
            "fallback_used": False,
            "fallback_description": None,
            "failure_code": None,
            "failure_stage": None,
            "failure_reason": None,
            "metrics": metrics,
            "adaptation_subset_metrics": adaptation_metrics,
            "non_adaptation_subset_metrics": non_adaptation_metrics,
            "adaptation_seconds": adaptation_seconds,
            "frozen_inference_seconds": (
                inference_seconds if method not in _ADAPTED_METHODS else None
            ),
            "final_inference_seconds": inference_seconds,
            "peak_memory_bytes": peak_memory,
            "peak_memory_numerator_bytes": peak_memory,
            "frozen_peak_memory_bytes_denominator": resolved_denominator,
            "peak_memory_ratio_vs_frozen": ratio,
            "selected_latent_sha256": _tensor_sha256(selected_latent),
            "n_reconstructed_slices": int(reconstruction.shape[0]),
            "guard_audit": (
                _guard_record(adaptation_result) if adaptation_result is not None else None
            ),
            "guard_rolled_back": (
                adaptation_result.rolled_back if adaptation_result is not None else False
            ),
            "guard_selected_baseline": (
                adaptation_result.selected_step == 0 if adaptation_result is not None else False
            ),
            "deployment_source_method": method,
        }
    )
    return MethodOutcome(method=method, status=status, record=record)


def run_paired_volume_benchmark(
    case: VolumeCase,
    *,
    protocol: BenchmarkProtocol,
    checkpoints: BenchmarkCheckpointSet,
) -> tuple[MethodOutcome, MethodOutcome, MethodOutcome, MethodOutcome]:
    """Run exactly one terminal outcome for each paired factorial method cell.

    Common acquisition/preprocessing failures are expanded into four explicit
    failed cells. Method failures remain local to their cell. The output order
    is always ``B3, B4, B5, P`` and no failure can remove a design cell.
    """

    if not isinstance(case, VolumeCase):
        raise TypeError("case must be a VolumeCase")
    if not isinstance(protocol, BenchmarkProtocol):
        raise TypeError("protocol must be a BenchmarkProtocol")
    if not isinstance(checkpoints, BenchmarkCheckpointSet):
        raise TypeError("checkpoints must be a BenchmarkCheckpointSet")

    try:
        shared = _prepare_shared(case, protocol)
        selection = select_adaptation_slices(
            int(case.full_kspace.shape[0]),
            requested=protocol.requested_adaptation_slices,
            edge_fraction=protocol.adaptation_edge_fraction,
            short_volume_policy=protocol.short_volume_policy,
        )
    except Exception as error:
        code, stage = _classify_exception(error, "shared_acquisition_preprocessing")
        outcomes = tuple(
            _failure_outcome(
                case=case,
                protocol=protocol,
                checkpoints=checkpoints,
                method=method,
                shared=None,
                selection=None,
                failure_code=code,
                failure_stage=stage,
            )
            for method in _METHODS
        )
        return outcomes  # type: ignore[return-value]

    b3 = _run_method(
        case=case,
        protocol=protocol,
        checkpoints=checkpoints,
        method="B3",
        shared=shared,
        selection=selection,
        frozen_memory_denominator=None,
    )
    b3_memory = b3.record.get("peak_memory_bytes")
    fixed_denominator = b3_memory if isinstance(b3_memory, int) else None
    b4 = _run_method(
        case=case,
        protocol=protocol,
        checkpoints=checkpoints,
        method="B4",
        shared=shared,
        selection=selection,
        frozen_memory_denominator=fixed_denominator,
    )
    b4 = _deploy_matching_frozen_fallback(b4, b3)
    b5 = _run_method(
        case=case,
        protocol=protocol,
        checkpoints=checkpoints,
        method="B5",
        shared=shared,
        selection=selection,
        frozen_memory_denominator=None,
    )
    b5_memory = b5.record.get("peak_memory_bytes")
    spatial_denominator = b5_memory if isinstance(b5_memory, int) else None
    p = _run_method(
        case=case,
        protocol=protocol,
        checkpoints=checkpoints,
        method="P",
        shared=shared,
        selection=selection,
        frozen_memory_denominator=spatial_denominator,
    )
    p = _deploy_matching_frozen_fallback(p, b5)
    outcomes = (b3, b4, b5, p)
    for outcome in outcomes:
        assert_json_safe(outcome.to_dict())
    return outcomes
