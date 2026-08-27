"""Leakage-bounded source training for the compact conditioned MRI system.

This module accepts an *isolated source-only* operator configuration.  Test and
development operator tables, protocol seals, and sealed-test manifests are not
valid inputs to this API.  Source acquisition masks are generated exclusively
through the project's existing variable-density-random (VDR) implementation
with an explicit caller seed.

For split-robust source training, a deterministic augmentation is applied with
probability 0.5: twenty percent of acquired non-ACS lines are removed from the
network/data-consistency input. The initializer boundary still receives the unchanged
full acquisition metadata; each initializer controls whether its values are visible.
ACS lines are never removed.
"""

from __future__ import annotations

import hashlib
import math
import os
import pickle
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor, nn

from safetta_mri.conditioning import SamplingOperatorEncoder
from safetta_mri.fastmri import FastMRISlice, center_crop_prediction
from safetta_mri.masks import MASK_GENERATOR_VERSION, MaskMetadata, generate_cartesian_mask
from safetta_mri.model import CompactConditionedVarNet
from safetta_mri.preprocessing import (
    ACS_SENSITIVITY_ESTIMATOR_ID,
    preprocess_theta_kspace,
    unscale_complex_image,
)
from safetta_mri.provenance import canonical_config_hash
from safetta_mri.system import (
    ConditionedReconstructionSystem,
    FixedDescriptorOperatorInitializer,
    RACSOnlyOperatorInitializer,
    SpatialOperatorInitializer,
)

__all__ = [
    "MODEL_ARCHITECTURE_ID",
    "TRAINING_OBJECTIVE_VERSION",
    "InitializerKind",
    "InputMaskAugmentation",
    "SourceCheckpointIdentity",
    "SourceCheckpointMetadata",
    "SourceLossOutput",
    "SourceMask",
    "SourceModelConfig",
    "SourceOperatorCondition",
    "SourceOperatorProtocol",
    "SourceTrainingConfig",
    "SourceTrainingItem",
    "TrainingStepResult",
    "backbone_architecture_signature",
    "build_source_checkpoint_identity",
    "build_source_system_from_mapping",
    "compute_source_supervised_loss",
    "deterministic_training_item_order",
    "infer_initializer_kind",
    "load_source_checkpoint",
    "make_split_robust_input_mask",
    "model_architecture_signature",
    "read_source_checkpoint_metadata",
    "sample_source_mask",
    "save_source_checkpoint",
    "source_model_config_from_mapping",
    "source_operator_protocol_from_mapping",
    "source_training_config_from_mapping",
    "source_training_step",
]

_SOURCE_CONFIG_ALLOWED_ROOT = {"schema_version", "model", "source_operators", "training"}
_FORBIDDEN_SOURCE_KEYS = {
    "development_operators",
    "seal_hash",
    "seal_manifest",
    "sealed_test_locked",
    "test",
    "test_conditions",
    "test_operators",
}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_CHECKPOINT_SCHEMA_VERSION = 2
_CHECKPOINT_KIND = "safetta_source_training_checkpoint"
MODEL_ARCHITECTURE_ID = "compact_conditioned_unrolled_sense_v1"
TRAINING_OBJECTIVE_VERSION = "reconstruction_rss_magnitude_l1_v1"
InitializerKind = Literal[
    "spatial_encoder",
    "fixed_descriptor_encoder",
    "r_acs_only_encoder",
]
AmpPolicy = Literal["disabled", "cuda_if_available", "required_cuda"]
SelectionDirection = Literal["minimize", "maximize"]
_INITIALIZER_KINDS = {
    "spatial_encoder",
    "fixed_descriptor_encoder",
    "r_acs_only_encoder",
}
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")


def _require_nonnegative_seed(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _stable_seed(base_seed: int, *identity: object) -> int:
    normalized = _require_nonnegative_seed(base_seed, "seed")
    fields = [str(normalized), *(str(item) for item in identity)]
    payload = "\0".join(fields).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63)


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be real numeric data")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be real numeric data") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _reject_forbidden_source_material(value: object, *, location: str = "$") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"source configuration key at {location} must be a string")
            key_lower = key.lower()
            key_tokens = set(filter(None, re.split(r"[^a-z0-9]+", key_lower)))
            if key_lower in _FORBIDDEN_SOURCE_KEYS or key_tokens & {"test", "seal", "sealed"}:
                raise ValueError(
                    f"source training configuration cannot access test/seal field {location}.{key}"
                )
            _reject_forbidden_source_material(item, location=f"{location}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, item in enumerate(value):
            _reject_forbidden_source_material(item, location=f"{location}[{index}]")


@dataclass(frozen=True, slots=True)
class SourceOperatorCondition:
    """One source-only VDR acquisition condition."""

    condition_id: str
    effective_acceleration: float
    acs_fraction: float

    def __post_init__(self) -> None:
        if not isinstance(self.condition_id, str) or not self.condition_id:
            raise ValueError("source condition_id must be a non-empty string")
        if any(character in self.condition_id for character in "/\\"):
            raise ValueError("source condition_id must be path-free")
        acceleration = _finite_real(self.effective_acceleration, "effective_acceleration")
        fraction = _finite_real(self.acs_fraction, "acs_fraction")
        if acceleration < 1.0:
            raise ValueError("effective_acceleration must be at least one")
        if not 0.0 < fraction <= 1.0:
            raise ValueError("acs_fraction must lie in (0, 1]")


@dataclass(frozen=True, slots=True)
class SourceOperatorProtocol:
    """Isolated source acquisition protocol; the only family is project VDR."""

    conditions: tuple[SourceOperatorCondition, ...]
    family: str = "variable_density_random"

    def __post_init__(self) -> None:
        if self.family != "variable_density_random":
            raise ValueError("formal source training requires the existing VDR mask family")
        if not self.conditions:
            raise ValueError("source operator protocol must define at least one condition")
        ids = [condition.condition_id for condition in self.conditions]
        if len(ids) != len(set(ids)):
            raise ValueError("source condition identifiers must be unique")


@dataclass(frozen=True, slots=True)
class SourceModelConfig:
    """Behavior-complete architecture choices for formal source training."""

    architecture_id: str
    cascades: int
    latent_dim: int
    hidden_channels: int
    bottleneck_channels: int
    operator_encoder_hidden_channels: int
    operator_encoder_kernel_size: int
    film_strength: float
    base_dc_step: float
    minimum_dc_step: float
    maximum_dc_step: float
    dc_modulation_bound: float

    def __post_init__(self) -> None:
        if self.architecture_id != MODEL_ARCHITECTURE_ID:
            raise ValueError(f"model.architecture_id must equal {MODEL_ARCHITECTURE_ID!r}")
        for name in (
            "cascades",
            "latent_dim",
            "hidden_channels",
            "bottleneck_channels",
            "operator_encoder_hidden_channels",
            "operator_encoder_kernel_size",
        ):
            _positive_integer(getattr(self, name), f"model.{name}")
        if self.operator_encoder_kernel_size % 2 == 0:
            raise ValueError("model.operator_encoder_kernel_size must be odd")
        film_strength = _finite_real(self.film_strength, "model.film_strength")
        base_step = _finite_real(self.base_dc_step, "model.base_dc_step")
        minimum_step = _finite_real(self.minimum_dc_step, "model.minimum_dc_step")
        maximum_step = _finite_real(self.maximum_dc_step, "model.maximum_dc_step")
        modulation_bound = _finite_real(self.dc_modulation_bound, "model.dc_modulation_bound")
        if not 0.0 < film_strength <= 1.0:
            raise ValueError("model.film_strength must lie in (0, 1]")
        if not 0.0 < minimum_step < base_step < maximum_step:
            raise ValueError(
                "model DC steps must satisfy 0 < minimum_dc_step < base_dc_step < maximum_dc_step"
            )
        if modulation_bound <= 0.0:
            raise ValueError("model.dc_modulation_bound must be strictly positive")

    def to_dict(self) -> dict[str, str | int | float]:
        return {
            "architecture_id": self.architecture_id,
            "cascades": self.cascades,
            "latent_dim": self.latent_dim,
            "hidden_channels": self.hidden_channels,
            "bottleneck_channels": self.bottleneck_channels,
            "operator_encoder_hidden_channels": self.operator_encoder_hidden_channels,
            "operator_encoder_kernel_size": self.operator_encoder_kernel_size,
            "film_strength": self.film_strength,
            "base_dc_step": self.base_dc_step,
            "minimum_dc_step": self.minimum_dc_step,
            "maximum_dc_step": self.maximum_dc_step,
            "dc_modulation_bound": self.dc_modulation_bound,
        }


@dataclass(frozen=True, slots=True)
class SourceTrainingConfig:
    """Fully frozen source-training and development-selection choices."""

    optimizer: str
    learning_rate: float
    weight_decay: float
    epochs: int
    max_steps: int
    gradient_clip_norm: float
    amp_policy: AmpPolicy
    augmentation_probability: float
    augmentation_removal_fraction: float
    checkpoint_selection_metric: str
    checkpoint_selection_direction: SelectionDirection
    early_stopping_patience: int | None = None

    def __post_init__(self) -> None:
        if self.optimizer != "adam":
            raise ValueError("source training optimizer must be 'adam'")
        learning_rate = _finite_real(self.learning_rate, "training.learning_rate")
        weight_decay = _finite_real(self.weight_decay, "training.weight_decay")
        clip = _finite_real(self.gradient_clip_norm, "training.gradient_clip_norm")
        probability = _finite_real(
            self.augmentation_probability, "training.augmentation_probability"
        )
        removal = _finite_real(
            self.augmentation_removal_fraction,
            "training.augmentation_removal_fraction",
        )
        if learning_rate <= 0.0:
            raise ValueError("training.learning_rate must be strictly positive")
        if weight_decay < 0.0:
            raise ValueError("training.weight_decay must be non-negative")
        if clip <= 0.0:
            raise ValueError("training.gradient_clip_norm must be strictly positive")
        if not 0.0 <= probability <= 1.0:
            raise ValueError("training.augmentation_probability must lie in [0, 1]")
        if not 0.0 <= removal <= 1.0:
            raise ValueError("training.augmentation_removal_fraction must lie in [0, 1]")
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int) or self.epochs <= 0:
            raise ValueError("training.epochs must be a positive integer")
        if (
            isinstance(self.max_steps, bool)
            or not isinstance(self.max_steps, int)
            or self.max_steps < 0
        ):
            raise ValueError("training.max_steps must be a non-negative integer; zero means all")
        if self.amp_policy not in {"disabled", "cuda_if_available", "required_cuda"}:
            raise ValueError(
                "training.amp_policy must be disabled, cuda_if_available, or required_cuda"
            )
        if self.checkpoint_selection_metric != "development_magnitude_l1":
            raise ValueError("training checkpoint metric must be 'development_magnitude_l1'")
        if self.checkpoint_selection_direction != "minimize":
            raise ValueError("development_magnitude_l1 checkpoint direction must be 'minimize'")
        if self.early_stopping_patience is not None and (
            isinstance(self.early_stopping_patience, bool)
            or not isinstance(self.early_stopping_patience, int)
            or self.early_stopping_patience <= 0
        ):
            raise ValueError("training.early_stopping_patience must be a positive integer or null")

    def amp_enabled(self, device: torch.device) -> bool:
        """Resolve the frozen AMP policy against the selected runtime device."""

        if self.amp_policy == "required_cuda" and device.type != "cuda":
            raise ValueError("training.amp_policy requires a CUDA device")
        return self.amp_policy != "disabled" and device.type == "cuda"

    def to_dict(self) -> dict[str, object]:
        return {
            "optimizer": self.optimizer,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "max_steps": self.max_steps,
            "gradient_clip_norm": self.gradient_clip_norm,
            "amp_policy": self.amp_policy,
            "augmentation_probability": self.augmentation_probability,
            "augmentation_removal_fraction": self.augmentation_removal_fraction,
            "checkpoint_selection": {
                "metric": self.checkpoint_selection_metric,
                "direction": self.checkpoint_selection_direction,
            },
            "early_stopping_patience": self.early_stopping_patience,
        }


def source_model_config_from_mapping(value: object) -> SourceModelConfig:
    """Parse the exact behavior-bearing model block from a source configuration."""

    if not isinstance(value, Mapping):
        raise TypeError("source configuration root must be a mapping")
    _reject_forbidden_source_material(value)
    unknown_root = set(value) - _SOURCE_CONFIG_ALLOWED_ROOT
    missing_root = _SOURCE_CONFIG_ALLOWED_ROOT - set(value)
    if unknown_root or missing_root:
        raise ValueError(
            "source configuration must be isolated from the full experiment protocol; "
            f"unknown fields: {sorted(unknown_root)}, missing fields: {sorted(missing_root)}"
        )
    if value["schema_version"] != 1:
        raise ValueError("source configuration schema_version must equal 1")
    model = value.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("source configuration must define a model mapping")
    fields = {
        "architecture_id",
        "cascades",
        "latent_dim",
        "hidden_channels",
        "bottleneck_channels",
        "operator_encoder_hidden_channels",
        "operator_encoder_kernel_size",
        "film_strength",
        "base_dc_step",
        "minimum_dc_step",
        "maximum_dc_step",
        "dc_modulation_bound",
    }
    unknown = set(model) - fields
    missing = fields - set(model)
    if unknown or missing:
        raise ValueError(
            f"model mapping has unknown fields {sorted(unknown)} "
            f"or missing fields {sorted(missing)}"
        )
    return SourceModelConfig(
        architecture_id=model["architecture_id"],  # type: ignore[arg-type]
        cascades=model["cascades"],  # type: ignore[arg-type]
        latent_dim=model["latent_dim"],  # type: ignore[arg-type]
        hidden_channels=model["hidden_channels"],  # type: ignore[arg-type]
        bottleneck_channels=model["bottleneck_channels"],  # type: ignore[arg-type]
        operator_encoder_hidden_channels=model["operator_encoder_hidden_channels"],  # type: ignore[arg-type]
        operator_encoder_kernel_size=model["operator_encoder_kernel_size"],  # type: ignore[arg-type]
        film_strength=_finite_real(model["film_strength"], "model.film_strength"),
        base_dc_step=_finite_real(model["base_dc_step"], "model.base_dc_step"),
        minimum_dc_step=_finite_real(model["minimum_dc_step"], "model.minimum_dc_step"),
        maximum_dc_step=_finite_real(model["maximum_dc_step"], "model.maximum_dc_step"),
        dc_modulation_bound=_finite_real(model["dc_modulation_bound"], "model.dc_modulation_bound"),
    )


def source_training_config_from_mapping(value: object) -> SourceTrainingConfig:
    """Parse the strict training block from an isolated source configuration."""

    if not isinstance(value, Mapping):
        raise TypeError("source configuration root must be a mapping")
    _reject_forbidden_source_material(value)
    unknown_root = set(value) - _SOURCE_CONFIG_ALLOWED_ROOT
    missing_root = _SOURCE_CONFIG_ALLOWED_ROOT - set(value)
    if unknown_root or missing_root:
        raise ValueError(
            "source configuration must be isolated from the full experiment protocol; "
            f"unknown fields: {sorted(unknown_root)}, missing fields: {sorted(missing_root)}"
        )
    if value["schema_version"] != 1:
        raise ValueError("source configuration schema_version must equal 1")
    source_model_config_from_mapping(value)
    training = value.get("training")
    if not isinstance(training, Mapping):
        raise ValueError("source configuration must define a training mapping")
    required = {
        "optimizer",
        "learning_rate",
        "weight_decay",
        "epochs",
        "max_steps",
        "gradient_clip_norm",
        "amp_policy",
        "augmentation_probability",
        "augmentation_removal_fraction",
        "checkpoint_selection",
    }
    allowed = required | {"early_stopping_patience"}
    unknown = set(training) - allowed
    missing = required - set(training)
    if unknown or missing:
        raise ValueError(
            f"training mapping has unknown fields {sorted(unknown)} "
            f"or missing fields {sorted(missing)}"
        )
    selection = training["checkpoint_selection"]
    if not isinstance(selection, Mapping) or set(selection) != {"metric", "direction"}:
        raise ValueError("training.checkpoint_selection must contain exactly metric and direction")
    return SourceTrainingConfig(
        optimizer=training["optimizer"],  # type: ignore[arg-type]
        learning_rate=_finite_real(training["learning_rate"], "training.learning_rate"),
        weight_decay=_finite_real(training["weight_decay"], "training.weight_decay"),
        epochs=training["epochs"],  # type: ignore[arg-type]
        max_steps=training["max_steps"],  # type: ignore[arg-type]
        gradient_clip_norm=_finite_real(
            training["gradient_clip_norm"], "training.gradient_clip_norm"
        ),
        amp_policy=training["amp_policy"],  # type: ignore[arg-type]
        augmentation_probability=_finite_real(
            training["augmentation_probability"], "training.augmentation_probability"
        ),
        augmentation_removal_fraction=_finite_real(
            training["augmentation_removal_fraction"],
            "training.augmentation_removal_fraction",
        ),
        checkpoint_selection_metric=selection["metric"],  # type: ignore[arg-type]
        checkpoint_selection_direction=selection["direction"],  # type: ignore[arg-type]
        early_stopping_patience=training.get("early_stopping_patience"),  # type: ignore[arg-type]
    )


def source_operator_protocol_from_mapping(value: object) -> SourceOperatorProtocol:
    """Parse an isolated source config while fail-closing on test/seal fields."""

    if not isinstance(value, Mapping):
        raise TypeError("source configuration root must be a mapping")
    _reject_forbidden_source_material(value)
    unknown_root = set(value) - _SOURCE_CONFIG_ALLOWED_ROOT
    missing_root = _SOURCE_CONFIG_ALLOWED_ROOT - set(value)
    if unknown_root or missing_root:
        raise ValueError(
            "source configuration must be isolated from the full experiment protocol; "
            f"unknown fields: {sorted(unknown_root)}, missing fields: {sorted(missing_root)}"
        )
    if value["schema_version"] != 1:
        raise ValueError("source configuration schema_version must equal 1")
    # Source operator and training choices are one frozen configuration unit.
    source_training_config_from_mapping(value)
    operators = value.get("source_operators")
    if not isinstance(operators, Mapping):
        raise ValueError("source configuration must define a source_operators mapping")
    if set(operators) != {"family", "conditions"}:
        raise ValueError("source_operators must contain exactly family and conditions")
    if operators["family"] != "variable_density_random":
        raise ValueError("source_operators.family must be 'variable_density_random'")
    conditions_value = operators["conditions"]
    if not isinstance(conditions_value, Sequence) or isinstance(
        conditions_value, (str, bytes, bytearray)
    ):
        raise TypeError("source_operators.conditions must be a sequence")

    conditions: list[SourceOperatorCondition] = []
    for index, item in enumerate(conditions_value):
        if not isinstance(item, Mapping):
            raise TypeError(f"source condition {index} must be a mapping")
        allowed = {"id", "effective_acceleration", "acs_fraction"}
        unknown = set(item) - allowed
        required = {"effective_acceleration", "acs_fraction"}
        if unknown or not required <= set(item):
            raise ValueError(
                f"source condition {index} has unknown fields {sorted(unknown)} "
                f"or missing fields {sorted(required - set(item))}"
            )
        condition_id = item.get("id", f"S{index}")
        conditions.append(
            SourceOperatorCondition(
                condition_id=condition_id,  # type: ignore[arg-type]
                effective_acceleration=_finite_real(
                    item["effective_acceleration"], "effective_acceleration"
                ),
                acs_fraction=_finite_real(item["acs_fraction"], "acs_fraction"),
            )
        )
    return SourceOperatorProtocol(conditions=tuple(conditions))


def build_source_system_from_mapping(
    value: object,
    *,
    initializer_kind: InitializerKind,
) -> ConditionedReconstructionSystem:
    """Construct the formal source system without behavior-bearing defaults.

    Every encoder, FiLM, and data-consistency choice is read from the isolated
    source configuration and passed explicitly to its module constructor.
    """

    if initializer_kind not in _INITIALIZER_KINDS:
        raise ValueError(
            "initializer_kind must be spatial_encoder, fixed_descriptor_encoder, "
            "or r_acs_only_encoder"
        )
    model = source_model_config_from_mapping(value)
    encoder = SamplingOperatorEncoder(
        latent_dim=model.latent_dim,
        hidden_channels=model.operator_encoder_hidden_channels,
        kernel_size=model.operator_encoder_kernel_size,
    )
    if initializer_kind == "spatial_encoder":
        initializer = SpatialOperatorInitializer(encoder)
    elif initializer_kind == "fixed_descriptor_encoder":
        initializer = FixedDescriptorOperatorInitializer(encoder)
    else:
        initializer = RACSOnlyOperatorInitializer(encoder)
    backbone = CompactConditionedVarNet(
        latent_dim=model.latent_dim,
        num_cascades=model.cascades,
        hidden_channels=model.hidden_channels,
        bottleneck_channels=model.bottleneck_channels,
        film_strength=model.film_strength,
        base_dc_step=model.base_dc_step,
        minimum_dc_step=model.minimum_dc_step,
        maximum_dc_step=model.maximum_dc_step,
        dc_modulation_bound=model.dc_modulation_bound,
    )
    return ConditionedReconstructionSystem(initializer, backbone)


@dataclass(frozen=True, slots=True)
class SourceTrainingItem:
    """Path-free slice/condition item nested under one fixed train volume."""

    volume_id: str
    slice_index: int
    condition_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.volume_id, str) or _SAFE_ID.fullmatch(self.volume_id) is None:
            raise ValueError("training item volume_id must be a path-free identifier")
        _require_nonnegative_seed(self.slice_index, "slice_index")
        if not isinstance(self.condition_id, str) or _SAFE_ID.fullmatch(self.condition_id) is None:
            raise ValueError("training item condition_id must be a path-free identifier")


def deterministic_training_item_order(
    volume_slice_counts: Mapping[str, int],
    conditions: Sequence[SourceOperatorCondition],
    *,
    seed: int,
    epoch: int,
) -> tuple[SourceTrainingItem, ...]:
    """Return a reproducibly hash-shuffled item order for one fixed train role.

    The caller supplies only train-role volume IDs.  This function never
    assigns or changes roles; it shuffles the Cartesian product of nested
    slices and source conditions using ``(seed, epoch)``.
    """

    normalized_seed = _require_nonnegative_seed(seed, "seed")
    normalized_epoch = _require_nonnegative_seed(epoch, "epoch")
    if not isinstance(volume_slice_counts, Mapping) or not volume_slice_counts:
        raise ValueError("volume_slice_counts must be a non-empty mapping")
    if not isinstance(conditions, Sequence) or not conditions:
        raise ValueError("conditions must be a non-empty sequence")
    condition_ids = [condition.condition_id for condition in conditions]
    if len(condition_ids) != len(set(condition_ids)):
        raise ValueError("conditions must have unique identifiers")

    items: list[SourceTrainingItem] = []
    for volume_id, count in volume_slice_counts.items():
        if not isinstance(volume_id, str) or _SAFE_ID.fullmatch(volume_id) is None:
            raise ValueError("volume_slice_counts keys must be path-free volume identifiers")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("every training volume must contain a positive slice count")
        for slice_index in range(count):
            items.extend(
                SourceTrainingItem(volume_id, slice_index, condition_id)
                for condition_id in condition_ids
            )

    def shuffle_key(item: SourceTrainingItem) -> tuple[bytes, str, int, str]:
        payload = (
            f"source-item-order-v1\0{normalized_seed}\0{normalized_epoch}\0"
            f"{item.volume_id}\0{item.slice_index}\0{item.condition_id}"
        ).encode()
        return (
            hashlib.sha256(payload).digest(),
            item.volume_id,
            item.slice_index,
            item.condition_id,
        )

    return tuple(sorted(items, key=shuffle_key))


@dataclass(frozen=True, slots=True)
class SourceMask:
    """A deterministic full source mask and its protected ACS block."""

    full_mask: Tensor
    acs_mask: Tensor
    metadata: MaskMetadata
    condition_id: str


def sample_source_mask(
    width: int,
    condition: SourceOperatorCondition,
    *,
    volume_id: str,
    slice_index: int,
    epoch: int,
    mask_seed: int,
) -> SourceMask:
    """Sample the existing VDR source family using an explicit stable seed."""

    if not isinstance(condition, SourceOperatorCondition):
        raise TypeError("condition must be a SourceOperatorCondition")
    if not isinstance(volume_id, str) or not volume_id:
        raise ValueError("volume_id must be a non-empty string")
    slice_number = _require_nonnegative_seed(slice_index, "slice_index")
    epoch_number = _require_nonnegative_seed(epoch, "epoch")
    realized_seed = _stable_seed(
        _require_nonnegative_seed(mask_seed, "mask_seed"),
        "source-mask-v1",
        volume_id,
        condition.condition_id,
        slice_number,
        epoch_number,
    )
    full_mask, metadata = generate_cartesian_mask(
        width,
        condition.effective_acceleration,
        condition.acs_fraction,
        realized_seed,
        family="variable_density_random",
    )
    acs_mask = torch.zeros_like(full_mask)
    acs_mask[metadata.acs_start : metadata.acs_stop] = True
    return SourceMask(
        full_mask=full_mask,
        acs_mask=acs_mask,
        metadata=metadata,
        condition_id=condition.condition_id,
    )


def _binary_line_mask(value: Tensor, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim != 1 or value.numel() < 2:
        raise ValueError(f"{name} must be a one-dimensional mask of width at least two")
    if value.is_complex() or not bool(torch.all((value == 0) | (value == 1)).item()):
        raise ValueError(f"{name} must contain only binary values")
    return value.to(dtype=torch.bool, device="cpu")


@dataclass(frozen=True, slots=True)
class InputMaskAugmentation:
    """Auditable network-input mask derived without changing the conditioner mask."""

    input_mask: Tensor
    applied: bool
    removed_line_count: int
    seed: int
    probability: float = 0.5
    removal_fraction: float = 0.2


def make_split_robust_input_mask(
    full_mask: Tensor,
    acs_mask: Tensor,
    *,
    volume_id: str,
    slice_index: int,
    epoch: int,
    augmentation_seed: int,
    probability: float = 0.5,
    removal_fraction: float = 0.2,
) -> InputMaskAugmentation:
    """Deterministically remove 20% of non-ACS acquisitions with probability 0.5."""

    full = _binary_line_mask(full_mask, "full_mask")
    acs = _binary_line_mask(acs_mask, "acs_mask")
    if full.shape != acs.shape:
        raise ValueError("full_mask and acs_mask must have identical shapes")
    if bool((acs & ~full).any().item()):
        raise ValueError("acs_mask must be a subset of full_mask")
    chance = _finite_real(probability, "probability")
    fraction = _finite_real(removal_fraction, "removal_fraction")
    if not 0.0 <= chance <= 1.0:
        raise ValueError("probability must lie in [0, 1]")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("removal_fraction must lie in [0, 1]")
    if not isinstance(volume_id, str) or not volume_id:
        raise ValueError("volume_id must be a non-empty string")

    seed = _stable_seed(
        _require_nonnegative_seed(augmentation_seed, "augmentation_seed"),
        "split-robust-v1",
        volume_id,
        _require_nonnegative_seed(slice_index, "slice_index"),
        _require_nonnegative_seed(epoch, "epoch"),
    )
    threshold_draw = seed / float(2**63)
    applied = threshold_draw < chance
    input_mask = full.clone()
    non_acs_indices = torch.nonzero(full & ~acs, as_tuple=False).flatten()
    remove_count = 0
    if applied and fraction > 0.0 and non_acs_indices.numel() > 0:
        requested = math.floor(non_acs_indices.numel() * fraction + 0.5)
        remove_count = min(int(non_acs_indices.numel()), max(1, requested))
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        order = torch.randperm(non_acs_indices.numel(), generator=generator)
        input_mask[non_acs_indices[order[:remove_count]]] = False

    if not bool(input_mask[acs].all().item()):
        raise RuntimeError("internal error: split-robust augmentation removed an ACS line")
    return InputMaskAugmentation(
        input_mask=input_mask,
        applied=applied,
        removed_line_count=remove_count,
        seed=seed,
        probability=chance,
        removal_fraction=fraction,
    )


@dataclass(frozen=True, slots=True)
class SourceLossOutput:
    """Differentiable loss and auditable tensors for one source slice."""

    loss: Tensor
    prediction_rss: Tensor
    target_rss: Tensor
    scale: Tensor
    full_mask: Tensor
    input_mask: Tensor
    acs_mask: Tensor
    augmentation: InputMaskAugmentation
    condition_id: str
    realized_mask_seed: int


def _parameter_device(system: nn.Module) -> torch.device:
    try:
        return next(system.parameters()).device
    except StopIteration as exc:
        raise ValueError("reconstruction system must contain trainable parameters") from exc


def _parameter_real_dtype(system: nn.Module) -> torch.dtype:
    parameter = next(system.parameters())
    if parameter.dtype not in {torch.float32, torch.float64}:
        raise TypeError("reconstruction system parameters must use float32 or float64")
    return parameter.dtype


def compute_source_supervised_loss(
    system: ConditionedReconstructionSystem,
    sample: FastMRISlice,
    condition: SourceOperatorCondition,
    *,
    mask_seed: int,
    augmentation_seed: int,
    epoch: int,
    enable_augmentation: bool,
    training_config: SourceTrainingConfig,
) -> SourceLossOutput:
    """Compute magnitude L1 against square-cropped ``reconstruction_rss``.

    K-space is normalized only from the model-input measurements.  The complex
    reconstruction is multiplied by the exact saved scale before magnitude and
    target cropping, so the supervised loss remains in target intensity units.
    """

    if not isinstance(system, ConditionedReconstructionSystem):
        raise TypeError("system must be a ConditionedReconstructionSystem")
    if not isinstance(training_config, SourceTrainingConfig):
        raise TypeError("training_config must be a SourceTrainingConfig")
    if not isinstance(sample, FastMRISlice):
        raise TypeError("sample must be a FastMRISlice")
    if sample.kspace.ndim != 3 or not sample.kspace.is_complex():
        raise ValueError("sample.kspace must have shape [coils, height, width] and be complex")
    if sample.reconstruction_rss.ndim != 2 or sample.reconstruction_rss.is_complex():
        raise ValueError("sample.reconstruction_rss must be a real two-dimensional target")
    if not bool(torch.isfinite(sample.kspace).all().item()):
        raise ValueError("source kspace must be finite")
    if not bool(torch.isfinite(sample.reconstruction_rss).all().item()):
        raise ValueError("source reconstruction_rss must be finite")
    if bool((sample.reconstruction_rss < 0).any().item()):
        raise ValueError("source reconstruction_rss must be non-negative")

    source_mask = sample_source_mask(
        int(sample.kspace.shape[-1]),
        condition,
        volume_id=sample.volume_id,
        slice_index=sample.slice_index,
        epoch=epoch,
        mask_seed=mask_seed,
    )
    augmentation = make_split_robust_input_mask(
        source_mask.full_mask,
        source_mask.acs_mask,
        volume_id=sample.volume_id,
        slice_index=sample.slice_index,
        epoch=epoch,
        augmentation_seed=augmentation_seed,
        probability=(training_config.augmentation_probability if enable_augmentation else 0.0),
        removal_fraction=training_config.augmentation_removal_fraction,
    )

    device = _parameter_device(system)
    real_dtype = _parameter_real_dtype(system)
    complex_dtype = torch.complex64 if real_dtype == torch.float32 else torch.complex128
    kspace = sample.kspace.to(device=device, dtype=complex_dtype)
    target = sample.reconstruction_rss.to(device=device, dtype=real_dtype)
    full_mask = source_mask.full_mask.to(device=device)
    input_mask = augmentation.input_mask.to(device=device)
    acs_mask = source_mask.acs_mask.to(device=device)

    mask_view = input_mask.reshape(1, 1, -1)
    masked_kspace = torch.where(
        mask_view,
        kspace,
        torch.zeros((), dtype=kspace.dtype, device=device),
    )
    preprocessing = preprocess_theta_kspace(masked_kspace, input_mask, acs_mask)
    normalized = preprocessing.normalized_input_kspace.unsqueeze(0)
    sensitivity = preprocessing.sensitivity_maps.unsqueeze(0)
    # The operator encoder's public boundary requires a float32/float64 latent.
    # CUDA autocast would otherwise cast its convolution/linear outputs to
    # float16 before the backbone's strict dtype check.  Keep only latent
    # initialization in parameter precision; the backbone remains in the
    # caller's autocast context.
    with torch.autocast(device_type=device.type, enabled=False):
        latent = system.operator_latent(
            full_mask,
            source_mask.metadata.actual_effective_acceleration,
            source_mask.metadata.acs_count / source_mask.metadata.width,
        )
    if latent.ndim == 1:
        latent = latent.unsqueeze(0)
    normalized_prediction = system.backbone(
        normalized,
        sensitivity,
        input_mask,
        latent,
    ).squeeze(0)
    prediction = unscale_complex_image(normalized_prediction, preprocessing.scale).abs()
    prediction_rss = center_crop_prediction(prediction, target)
    target_rss = target
    loss = torch.nn.functional.l1_loss(prediction_rss, target_rss, reduction="mean")
    if not bool(torch.isfinite(prediction_rss).all().item()):
        raise FloatingPointError("source reconstruction produced NaN or Infinity")
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError("source supervised loss is NaN or Infinity")
    return SourceLossOutput(
        loss=loss,
        prediction_rss=prediction_rss,
        target_rss=target_rss,
        scale=preprocessing.scale,
        full_mask=full_mask,
        input_mask=input_mask,
        acs_mask=acs_mask,
        augmentation=augmentation,
        condition_id=condition.condition_id,
        realized_mask_seed=source_mask.metadata.seed,
    )


@dataclass(frozen=True, slots=True)
class TrainingStepResult:
    """Detached diagnostics from one completed optimizer step."""

    loss: float
    scale: float
    augmentation_applied: bool
    removed_line_count: int
    realized_mask_seed: int


def source_training_step(
    system: ConditionedReconstructionSystem,
    optimizer: torch.optim.Optimizer,
    sample: FastMRISlice,
    condition: SourceOperatorCondition,
    *,
    mask_seed: int,
    augmentation_seed: int,
    epoch: int,
    training_config: SourceTrainingConfig,
    grad_scaler: torch.amp.GradScaler | None = None,
) -> TrainingStepResult:
    """Run one AMP-safe source optimizer step with finite loss/gradient gates."""

    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not isinstance(training_config, SourceTrainingConfig):
        raise TypeError("training_config must be a SourceTrainingConfig")
    if training_config.optimizer == "adam" and not isinstance(optimizer, torch.optim.Adam):
        raise ValueError("optimizer instance does not match frozen training optimizer")
    for group in optimizer.param_groups:
        if float(group["lr"]) != training_config.learning_rate:
            raise ValueError("optimizer learning rate does not match frozen training config")
        if float(group.get("weight_decay", 0.0)) != training_config.weight_decay:
            raise ValueError("optimizer weight decay does not match frozen training config")
    device = _parameter_device(system)
    amp_enabled = training_config.amp_enabled(device)
    system.train()
    optimizer.zero_grad(set_to_none=True)
    scaler = grad_scaler or torch.amp.GradScaler("cuda", enabled=amp_enabled)
    if scaler.is_enabled() != amp_enabled:
        raise ValueError("grad_scaler enabled state must match CUDA AMP activation")
    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
        enabled=amp_enabled,
    ):
        output = compute_source_supervised_loss(
            system,
            sample,
            condition,
            mask_seed=mask_seed,
            augmentation_seed=augmentation_seed,
            epoch=epoch,
            enable_augmentation=True,
            training_config=training_config,
        )
    scaler.scale(output.loss).backward()
    scaler.unscale_(optimizer)
    parameters_with_grad = [
        parameter for parameter in system.parameters() if parameter.grad is not None
    ]
    if not parameters_with_grad:
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("source loss produced no model gradients")
    if not all(
        bool(torch.isfinite(parameter.grad).all().item()) for parameter in parameters_with_grad
    ):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("source training gradient contains NaN or Infinity")
    norm = torch.nn.utils.clip_grad_norm_(
        parameters_with_grad, max_norm=training_config.gradient_clip_norm
    )
    if not bool(torch.isfinite(norm).item()):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("source gradient norm is NaN or Infinity")
    scaler.step(optimizer)
    scaler.update()
    if not all(bool(torch.isfinite(parameter).all().item()) for parameter in system.parameters()):
        raise FloatingPointError("source optimizer step produced a non-finite model parameter")
    return TrainingStepResult(
        loss=float(output.loss.detach().item()),
        scale=float(output.scale.detach().item()),
        augmentation_applied=output.augmentation.applied,
        removed_line_count=output.augmentation.removed_line_count,
        realized_mask_seed=output.realized_mask_seed,
    )


def _validated_hash(value: object, name: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


@dataclass(frozen=True, slots=True)
class SourceCheckpointIdentity:
    """Immutable identity shared by every epoch in one source checkpoint group."""

    config_hash: str
    split_manifest_hash: str
    seed: int
    initializer_kind: InitializerKind
    model_architecture_id: str
    model_architecture_signature: str
    training_objective_version: str
    mask_generator_version: str
    sensitivity_estimator_id: str
    checkpoint_group_id: str

    def __post_init__(self) -> None:
        _validated_hash(self.config_hash, "config_hash")
        _validated_hash(self.split_manifest_hash, "split_manifest_hash")
        _require_nonnegative_seed(self.seed, "seed")
        if self.initializer_kind not in _INITIALIZER_KINDS:
            raise ValueError(
                "initializer_kind must be spatial_encoder, fixed_descriptor_encoder, "
                "or r_acs_only_encoder"
            )
        if self.model_architecture_id != MODEL_ARCHITECTURE_ID:
            raise ValueError(f"model_architecture_id must equal {MODEL_ARCHITECTURE_ID!r}")
        _validated_hash(self.model_architecture_signature, "model_architecture_signature")
        if self.training_objective_version != TRAINING_OBJECTIVE_VERSION:
            raise ValueError(
                f"training_objective_version must equal {TRAINING_OBJECTIVE_VERSION!r}"
            )
        if self.mask_generator_version != MASK_GENERATOR_VERSION:
            raise ValueError(f"mask_generator_version must equal {MASK_GENERATOR_VERSION!r}")
        if self.sensitivity_estimator_id != ACS_SENSITIVITY_ESTIMATOR_ID:
            raise ValueError(
                f"sensitivity_estimator_id must equal {ACS_SENSITIVITY_ESTIMATOR_ID!r}"
            )
        expected_group = _checkpoint_group_id(
            config_hash=self.config_hash,
            split_manifest_hash=self.split_manifest_hash,
            seed=self.seed,
            initializer_kind=self.initializer_kind,
            model_architecture_id=self.model_architecture_id,
            model_architecture_signature=self.model_architecture_signature,
            training_objective_version=self.training_objective_version,
            mask_generator_version=self.mask_generator_version,
            sensitivity_estimator_id=self.sensitivity_estimator_id,
        )
        if self.checkpoint_group_id != expected_group:
            raise ValueError("checkpoint_group_id is not the deterministic provenance-derived ID")

    def to_dict(self) -> dict[str, str | int]:
        return {
            "config_hash": self.config_hash,
            "split_manifest_hash": self.split_manifest_hash,
            "seed": self.seed,
            "initializer_kind": self.initializer_kind,
            "model_architecture_id": self.model_architecture_id,
            "model_architecture_signature": self.model_architecture_signature,
            "training_objective_version": self.training_objective_version,
            "mask_generator_version": self.mask_generator_version,
            "sensitivity_estimator_id": self.sensitivity_estimator_id,
            "checkpoint_group_id": self.checkpoint_group_id,
        }


def infer_initializer_kind(system: ConditionedReconstructionSystem) -> InitializerKind:
    """Return the explicit initializer kind without making capacity claims."""

    if not isinstance(system, ConditionedReconstructionSystem):
        raise TypeError("system must be a ConditionedReconstructionSystem")
    if isinstance(system.initializer, SpatialOperatorInitializer):
        return "spatial_encoder"
    if isinstance(system.initializer, FixedDescriptorOperatorInitializer):
        return "fixed_descriptor_encoder"
    if isinstance(system.initializer, RACSOnlyOperatorInitializer):
        return "r_acs_only_encoder"
    raise TypeError("system initializer is not a supported source checkpoint kind")


def model_architecture_signature(system: ConditionedReconstructionSystem) -> str:
    """Hash tensor schema and every frozen behavior-bearing architecture choice."""

    initializer_kind = infer_initializer_kind(system)
    encoder = system.initializer.encoder
    if not isinstance(encoder, SamplingOperatorEncoder):
        raise TypeError("source initializer encoder must be a SamplingOperatorEncoder")
    backbone = system.backbone
    if not isinstance(backbone, CompactConditionedVarNet):
        raise TypeError("source system backbone must be a CompactConditionedVarNet")
    parameter_names = {name for name, _ in system.named_parameters()}
    tensor_schema = []
    for name, tensor in sorted(system.state_dict().items()):
        tensor_schema.append(
            {
                "name": name,
                "role": "parameter" if name in parameter_names else "buffer",
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
            }
        )
    cascade_behavior = []
    for index, cascade in enumerate(backbone.cascades):
        cascade_behavior.append(
            {
                "index": index,
                "film_strength": cascade.regularizer.bottleneck_film.modulation_strength,
                "base_dc_step": cascade.dc_step.base_step,
                "minimum_dc_step": cascade.dc_step.minimum_step,
                "maximum_dc_step": cascade.dc_step.maximum_step,
                "dc_modulation_bound": cascade.dc_step.modulation_bound,
            }
        )
    fixed_descriptor: dict[str, object] | None = None
    if isinstance(system.initializer, FixedDescriptorOperatorInitializer):
        initializer = system.initializer
        fixed_mask = initializer.fixed_descriptor_mask.detach().to(device="cpu", dtype=torch.bool)
        fixed_descriptor = {
            "name": initializer.FIXED_DESCRIPTOR_NAME,
            "version": int(initializer.fixed_descriptor_version.detach().cpu().item()),
            "width": int(fixed_mask.numel()),
            "sampled_line_indices": torch.nonzero(fixed_mask, as_tuple=False).flatten().tolist(),
            "effective_acceleration": float(
                initializer.fixed_descriptor_effective_acceleration.detach().cpu().item()
            ),
            "acs_fraction": float(initializer.fixed_descriptor_acs_fraction.detach().cpu().item()),
        }
    architecture = {
        "signature_schema": "source-model-architecture-signature-v2",
        "architecture_id": MODEL_ARCHITECTURE_ID,
        "system_class": type(system).__name__,
        "initializer_class": type(system.initializer).__name__,
        "initializer_kind": initializer_kind,
        "fixed_descriptor": fixed_descriptor,
        "operator_encoder": {
            "class": type(encoder).__name__,
            "behavior_descriptor_version": encoder.behavior_descriptor_version,
            "latent_dim": encoder.latent_dim,
            "hidden_channels": encoder.hidden_channels,
            "kernel_size": encoder.kernel_size,
        },
        "backbone_class": type(backbone).__name__,
        "backbone_behavior_descriptor_version": backbone.behavior_descriptor_version,
        "latent_dim": system.latent_dim,
        "num_cascades": backbone.num_cascades,
        "hidden_channels": backbone.hidden_channels,
        "bottleneck_channels": backbone.bottleneck_channels,
        "film_strength": backbone.film_strength,
        "base_dc_step": backbone.base_dc_step,
        "minimum_dc_step": backbone.minimum_dc_step,
        "maximum_dc_step": backbone.maximum_dc_step,
        "dc_modulation_bound": backbone.dc_modulation_bound,
        "cascade_behavior": cascade_behavior,
        "tensor_schema": tensor_schema,
    }
    if isinstance(system.initializer, RACSOnlyOperatorInitializer):
        initializer = system.initializer
        architecture["r_acs_only_descriptor"] = {
            "name": initializer.DESCRIPTOR_NAME,
            "rule": initializer.DESCRIPTOR_RULE,
            "version": int(initializer.r_acs_descriptor_version.detach().cpu().item()),
            "full_mask_support_visible": False,
            "realized_effective_acceleration_visible": True,
            "realized_acs_fraction_visible": True,
            "coordinate_channel_visible": True,
        }
    return canonical_config_hash(architecture)


def backbone_architecture_signature(system: ConditionedReconstructionSystem) -> str:
    """Hash the initializer-independent reconstruction-backbone contract.

    The formal checkpoint manifest uses this digest to prove that the fixed and
    spatial initializer groups differ only at the initializer boundary.  Tensor
    *values* are intentionally excluded because independently trained groups are
    expected to learn different weights; tensor names, roles, shapes, dtypes and
    every behavior-bearing backbone setting are included.
    """

    if not isinstance(system, ConditionedReconstructionSystem):
        raise TypeError("system must be a ConditionedReconstructionSystem")
    backbone = system.backbone
    if not isinstance(backbone, CompactConditionedVarNet):
        raise TypeError("source system backbone must be a CompactConditionedVarNet")
    parameter_names = {name for name, _ in backbone.named_parameters()}
    tensor_schema = [
        {
            "name": name,
            "role": "parameter" if name in parameter_names else "buffer",
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
        }
        for name, tensor in sorted(backbone.state_dict().items())
    ]
    cascade_behavior = [
        {
            "index": index,
            "film_strength": cascade.regularizer.bottleneck_film.modulation_strength,
            "base_dc_step": cascade.dc_step.base_step,
            "minimum_dc_step": cascade.dc_step.minimum_step,
            "maximum_dc_step": cascade.dc_step.maximum_step,
            "dc_modulation_bound": cascade.dc_step.modulation_bound,
        }
        for index, cascade in enumerate(backbone.cascades)
    ]
    return canonical_config_hash(
        {
            "signature_schema": "source-backbone-architecture-signature-v1",
            "architecture_id": MODEL_ARCHITECTURE_ID,
            "backbone_class": type(backbone).__name__,
            "behavior_descriptor_version": backbone.behavior_descriptor_version,
            "latent_dim": backbone.latent_dim,
            "num_cascades": backbone.num_cascades,
            "hidden_channels": backbone.hidden_channels,
            "bottleneck_channels": backbone.bottleneck_channels,
            "film_strength": backbone.film_strength,
            "base_dc_step": backbone.base_dc_step,
            "minimum_dc_step": backbone.minimum_dc_step,
            "maximum_dc_step": backbone.maximum_dc_step,
            "dc_modulation_bound": backbone.dc_modulation_bound,
            "cascade_behavior": cascade_behavior,
            "tensor_schema": tensor_schema,
        }
    )


def _checkpoint_group_id(
    *,
    config_hash: str,
    split_manifest_hash: str,
    seed: int,
    initializer_kind: InitializerKind,
    model_architecture_id: str,
    model_architecture_signature: str,
    training_objective_version: str,
    mask_generator_version: str,
    sensitivity_estimator_id: str,
) -> str:
    digest = canonical_config_hash(
        {
            "schema": "source-checkpoint-group-v1",
            "config_hash": config_hash,
            "split_manifest_hash": split_manifest_hash,
            "seed": seed,
            "initializer_kind": initializer_kind,
            "model_architecture_id": model_architecture_id,
            "model_architecture_signature": model_architecture_signature,
            "training_objective_version": training_objective_version,
            "mask_generator_version": mask_generator_version,
            "sensitivity_estimator_id": sensitivity_estimator_id,
        }
    )
    return f"srcgrp-{digest}"


def build_source_checkpoint_identity(
    system: ConditionedReconstructionSystem,
    *,
    config_hash: str,
    split_manifest_hash: str,
    seed: int,
    initializer_kind: InitializerKind,
) -> SourceCheckpointIdentity:
    """Build the deterministic identity for one source-initializer checkpoint group."""

    config_digest = _validated_hash(config_hash, "config_hash")
    split_digest = _validated_hash(split_manifest_hash, "split_manifest_hash")
    normalized_seed = _require_nonnegative_seed(seed, "seed")
    actual_kind = infer_initializer_kind(system)
    if initializer_kind != actual_kind:
        raise ValueError("declared initializer_kind does not match the reconstruction system")
    signature = model_architecture_signature(system)
    group_id = _checkpoint_group_id(
        config_hash=config_digest,
        split_manifest_hash=split_digest,
        seed=normalized_seed,
        initializer_kind=actual_kind,
        model_architecture_id=MODEL_ARCHITECTURE_ID,
        model_architecture_signature=signature,
        training_objective_version=TRAINING_OBJECTIVE_VERSION,
        mask_generator_version=MASK_GENERATOR_VERSION,
        sensitivity_estimator_id=ACS_SENSITIVITY_ESTIMATOR_ID,
    )
    return SourceCheckpointIdentity(
        config_hash=config_digest,
        split_manifest_hash=split_digest,
        seed=normalized_seed,
        initializer_kind=actual_kind,
        model_architecture_id=MODEL_ARCHITECTURE_ID,
        model_architecture_signature=signature,
        training_objective_version=TRAINING_OBJECTIVE_VERSION,
        mask_generator_version=MASK_GENERATOR_VERSION,
        sensitivity_estimator_id=ACS_SENSITIVITY_ESTIMATOR_ID,
        checkpoint_group_id=group_id,
    )


@dataclass(frozen=True, slots=True)
class SourceCheckpointMetadata:
    """Strict identity plus development-best selection provenance."""

    identity: SourceCheckpointIdentity
    epoch: int
    step: int
    selection_metric: str
    selection_direction: SelectionDirection
    selection_value: float

    def __post_init__(self) -> None:
        if not isinstance(self.identity, SourceCheckpointIdentity):
            raise TypeError("identity must be a SourceCheckpointIdentity")
        _require_nonnegative_seed(self.epoch, "epoch")
        _require_nonnegative_seed(self.step, "step")
        if self.selection_metric != "development_magnitude_l1":
            raise ValueError("selection_metric must be 'development_magnitude_l1'")
        if self.selection_direction != "minimize":
            raise ValueError("selection_direction must be 'minimize'")
        _finite_real(self.selection_value, "selection_value")

    def to_dict(self) -> dict[str, str | int | float]:
        return {
            **self.identity.to_dict(),
            "epoch": self.epoch,
            "step": self.step,
            "selection_metric": self.selection_metric,
            "selection_direction": self.selection_direction,
            "selection_value": self.selection_value,
        }


def save_source_checkpoint(
    path: Path | str,
    system: ConditionedReconstructionSystem,
    optimizer: torch.optim.Optimizer,
    metadata: SourceCheckpointMetadata,
) -> None:
    """Atomically save model/optimizer state with strict source provenance."""

    if not isinstance(metadata, SourceCheckpointMetadata):
        raise TypeError("metadata must be SourceCheckpointMetadata")
    if infer_initializer_kind(system) != metadata.identity.initializer_kind:
        raise ValueError("checkpoint metadata initializer kind does not match system")
    if model_architecture_signature(system) != metadata.identity.model_architecture_signature:
        raise ValueError("checkpoint metadata architecture signature does not match system")
    destination = Path(path).resolve(strict=False)
    if destination.suffix.lower() not in {".pt", ".pth"}:
        raise ValueError("checkpoint must use a .pt or .pth extension")
    if destination.is_symlink():
        raise ValueError("checkpoint symlinks are forbidden")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": _CHECKPOINT_SCHEMA_VERSION,
        "kind": _CHECKPOINT_KIND,
        "metadata": metadata.to_dict(),
        "model_state": system.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }

    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary_name = handle.name
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _checkpoint_metadata_from_value(value: object) -> SourceCheckpointMetadata:
    identity_fields = {
        "config_hash",
        "split_manifest_hash",
        "seed",
        "initializer_kind",
        "model_architecture_id",
        "model_architecture_signature",
        "training_objective_version",
        "mask_generator_version",
        "sensitivity_estimator_id",
        "checkpoint_group_id",
    }
    metadata_fields = {
        "epoch",
        "step",
        "selection_metric",
        "selection_direction",
        "selection_value",
    }
    if not isinstance(value, Mapping) or set(value) != identity_fields | metadata_fields:
        raise ValueError("checkpoint metadata has an invalid schema")
    identity = SourceCheckpointIdentity(
        config_hash=value["config_hash"],  # type: ignore[arg-type]
        split_manifest_hash=value["split_manifest_hash"],  # type: ignore[arg-type]
        seed=value["seed"],  # type: ignore[arg-type]
        initializer_kind=value["initializer_kind"],  # type: ignore[arg-type]
        model_architecture_id=value["model_architecture_id"],  # type: ignore[arg-type]
        model_architecture_signature=value["model_architecture_signature"],  # type: ignore[arg-type]
        training_objective_version=value["training_objective_version"],  # type: ignore[arg-type]
        mask_generator_version=value["mask_generator_version"],  # type: ignore[arg-type]
        sensitivity_estimator_id=value["sensitivity_estimator_id"],  # type: ignore[arg-type]
        checkpoint_group_id=value["checkpoint_group_id"],  # type: ignore[arg-type]
    )
    return SourceCheckpointMetadata(
        identity=identity,
        epoch=value["epoch"],  # type: ignore[arg-type]
        step=value["step"],  # type: ignore[arg-type]
        selection_metric=value["selection_metric"],  # type: ignore[arg-type]
        selection_direction=value["selection_direction"],  # type: ignore[arg-type]
        selection_value=value["selection_value"],  # type: ignore[arg-type]
    )


def _validate_model_state_before_load(system: nn.Module, state: object) -> Mapping[str, Tensor]:
    if not isinstance(state, Mapping) or not all(
        isinstance(key, str) and isinstance(value, Tensor) for key, value in state.items()
    ):
        raise ValueError("checkpoint model_state must map parameter names to tensors")
    expected = system.state_dict()
    parameter_names = {name for name, _ in system.named_parameters()}
    if set(state) != set(expected):
        raise ValueError("checkpoint model_state keys do not exactly match the system")
    for name, expected_tensor in expected.items():
        candidate = state[name]
        if candidate.shape != expected_tensor.shape or candidate.dtype != expected_tensor.dtype:
            raise ValueError(f"checkpoint tensor {name!r} has incompatible shape or dtype")
        if not bool(torch.isfinite(candidate).all().item()):
            raise ValueError(f"checkpoint tensor {name!r} contains NaN or Infinity")
        if name not in parameter_names and not torch.equal(
            candidate.detach().to(device="cpu"), expected_tensor.detach().to(device="cpu")
        ):
            raise ValueError(
                f"checkpoint behavior buffer {name!r} does not match the target architecture"
            )
    return state  # type: ignore[return-value]


def _validate_finite_checkpoint_tree(value: object, *, location: str) -> None:
    if isinstance(value, Tensor):
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"checkpoint value at {location} contains NaN or Infinity")
        return
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"checkpoint value at {location} contains NaN or Infinity")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, (str, int)) or isinstance(key, bool):
                raise ValueError(f"checkpoint mapping key at {location} is invalid")
            _validate_finite_checkpoint_tree(item, location=f"{location}.{key}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, item in enumerate(value):
            _validate_finite_checkpoint_tree(item, location=f"{location}[{index}]")
        return
    raise ValueError(f"checkpoint value at {location} has unsupported type {type(value).__name__}")


def _validate_optimizer_state_before_load(
    optimizer: torch.optim.Optimizer,
    state: object,
) -> Mapping[str, object]:
    if not isinstance(state, Mapping) or set(state) != {"state", "param_groups"}:
        raise ValueError("checkpoint optimizer_state has an invalid schema")
    saved_groups = state["param_groups"]
    if not isinstance(saved_groups, Sequence) or isinstance(saved_groups, (str, bytes, bytearray)):
        raise ValueError("checkpoint optimizer param_groups must be a sequence")
    if len(saved_groups) != len(optimizer.param_groups):
        raise ValueError("checkpoint optimizer param-group count is incompatible")
    for index, (saved, current) in enumerate(
        zip(saved_groups, optimizer.param_groups, strict=True)
    ):
        if not isinstance(saved, Mapping):
            raise ValueError(f"checkpoint optimizer param group {index} must be a mapping")
        saved_parameters = saved.get("params")
        if not isinstance(saved_parameters, Sequence) or isinstance(
            saved_parameters, (str, bytes, bytearray)
        ):
            raise ValueError(f"checkpoint optimizer param group {index} has invalid params")
        if len(saved_parameters) != len(current["params"]):
            raise ValueError(f"checkpoint optimizer param group {index} has incompatible size")
    _validate_finite_checkpoint_tree(state, location="optimizer_state")
    return state  # type: ignore[return-value]


def read_source_checkpoint_metadata(path: Path | str) -> SourceCheckpointMetadata:
    """Read and validate only the path-free metadata envelope of a v2 checkpoint.

    This helper exists for manifest construction.  It does not assert that the
    model or optimizer state is compatible with a particular system; callers
    must still use :func:`load_source_checkpoint` before treating an artifact as
    executable evidence.
    """

    checkpoint = Path(path)
    if checkpoint.is_symlink():
        raise ValueError("checkpoint symlinks are forbidden")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, ValueError, TypeError, pickle.UnpicklingError) as exc:
        raise ValueError("checkpoint is corrupt or cannot be decoded safely") from exc
    if not isinstance(payload, Mapping) or set(payload) != {
        "schema_version",
        "kind",
        "metadata",
        "model_state",
        "optimizer_state",
    }:
        raise ValueError("checkpoint root has an invalid schema")
    if (
        payload["schema_version"] != _CHECKPOINT_SCHEMA_VERSION
        or payload["kind"] != _CHECKPOINT_KIND
    ):
        raise ValueError("checkpoint version or kind is incompatible")
    return _checkpoint_metadata_from_value(payload["metadata"])


def load_source_checkpoint(
    path: Path | str,
    system: ConditionedReconstructionSystem,
    optimizer: torch.optim.Optimizer,
    *,
    expected_identity: SourceCheckpointIdentity,
    expected_selection_metric: str,
    expected_selection_direction: SelectionDirection,
    map_location: str | torch.device | None = None,
) -> SourceCheckpointMetadata:
    """Strictly validate provenance/state before restoring a source checkpoint."""

    if not isinstance(expected_identity, SourceCheckpointIdentity):
        raise TypeError("expected_identity must be a SourceCheckpointIdentity")
    if expected_selection_metric != "development_magnitude_l1":
        raise ValueError("expected_selection_metric must be 'development_magnitude_l1'")
    if expected_selection_direction != "minimize":
        raise ValueError("expected_selection_direction must be 'minimize'")
    if infer_initializer_kind(system) != expected_identity.initializer_kind:
        raise ValueError("expected initializer kind does not match the target system")
    if model_architecture_signature(system) != expected_identity.model_architecture_signature:
        raise ValueError("expected architecture signature does not match the target system")
    checkpoint = Path(path)
    if checkpoint.is_symlink():
        raise ValueError("checkpoint symlinks are forbidden")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    try:
        payload = torch.load(checkpoint, map_location=map_location, weights_only=True)
    except (OSError, RuntimeError, EOFError, ValueError, TypeError, pickle.UnpicklingError) as exc:
        raise ValueError("checkpoint is corrupt or cannot be decoded safely") from exc
    if not isinstance(payload, Mapping) or set(payload) != {
        "schema_version",
        "kind",
        "metadata",
        "model_state",
        "optimizer_state",
    }:
        raise ValueError("checkpoint root has an invalid schema")
    if (
        payload["schema_version"] != _CHECKPOINT_SCHEMA_VERSION
        or payload["kind"] != _CHECKPOINT_KIND
    ):
        raise ValueError("checkpoint version or kind is incompatible")
    metadata = _checkpoint_metadata_from_value(payload["metadata"])
    expected_values = expected_identity.to_dict()
    actual_values = metadata.identity.to_dict()
    for field, expected_value in expected_values.items():
        if actual_values[field] != expected_value:
            label = field.replace("_", " ")
            raise ValueError(f"checkpoint {label} does not match the expected provenance")
    if metadata.selection_metric != expected_selection_metric:
        raise ValueError("checkpoint selection_metric does not match training config")
    if metadata.selection_direction != expected_selection_direction:
        raise ValueError("checkpoint selection_direction does not match training config")
    model_state = _validate_model_state_before_load(system, payload["model_state"])
    optimizer_state = _validate_optimizer_state_before_load(optimizer, payload["optimizer_state"])

    system.load_state_dict(model_state, strict=True)
    try:
        optimizer.load_state_dict(dict(optimizer_state))
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError("checkpoint optimizer_state is incompatible") from exc
    return metadata
