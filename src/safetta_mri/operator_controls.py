"""Seal-friendly operator-code controls for submission ablations.

The utilities in this module only select a conditioner descriptor. Measurement and
data-consistency masks are intentionally absent from the API, so a wrong-code control cannot
silently alter acquired data or the reconstruction operator.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

DERANGEMENT_VERSION = "metadata-stratified-sha256-rotation-v1"
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")

__all__ = [
    "DERANGEMENT_VERSION",
    "OperatorCodeCondition",
    "OperatorCodeDerangement",
    "build_metadata_preserving_derangement",
    "select_deranged_conditioner_code",
]


def _finite_float(value: object, *, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be real numeric data")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be real numeric data") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


@dataclass(frozen=True, slots=True)
class OperatorCodeCondition:
    """One path-free condition identity and the metadata its code must preserve."""

    condition_id: str
    effective_acceleration: float
    acs_fraction: float

    def __post_init__(self) -> None:
        if not isinstance(self.condition_id, str) or _SAFE_ID.fullmatch(self.condition_id) is None:
            raise ValueError("condition_id must be a path-free identifier")
        acceleration = _finite_float(self.effective_acceleration, name="effective_acceleration")
        acs = _finite_float(self.acs_fraction, name="acs_fraction")
        if acceleration < 1.0:
            raise ValueError("effective_acceleration must be at least one")
        if not 0.0 <= acs <= 1.0:
            raise ValueError("acs_fraction must lie in [0, 1]")

    @property
    def metadata_key(self) -> tuple[str, str]:
        """Return an exact, platform-stable key for metadata-preserving strata."""

        return float(self.effective_acceleration).hex(), float(self.acs_fraction).hex()

    def to_dict(self) -> dict[str, str | float]:
        return {
            "condition_id": self.condition_id,
            "effective_acceleration": float(self.effective_acceleration),
            "acs_fraction": float(self.acs_fraction),
        }


@dataclass(frozen=True, slots=True)
class OperatorCodeDerangement:
    """Canonical fixed-point-free mapping within identical ``(R_eff, ACS)`` strata."""

    version: str
    seed: int
    conditions: tuple[OperatorCodeCondition, ...]
    mapping: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if self.version != DERANGEMENT_VERSION:
            raise ValueError(f"version must equal {DERANGEMENT_VERSION!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if len(self.conditions) < 2:
            raise ValueError("a derangement requires at least two conditions")
        if tuple(sorted(self.conditions, key=lambda item: item.condition_id)) != self.conditions:
            raise ValueError("conditions must use canonical condition_id order")
        ids = tuple(item.condition_id for item in self.conditions)
        if len(ids) != len(set(ids)):
            raise ValueError("condition identifiers must be unique")
        if tuple(sorted(self.mapping)) != self.mapping:
            raise ValueError("mapping must use canonical source-condition order")
        mapping = dict(self.mapping)
        if (
            len(mapping) != len(self.mapping)
            or set(mapping) != set(ids)
            or set(mapping.values()) != set(ids)
        ):
            raise ValueError("mapping must be a bijection over all conditions")
        metadata = {item.condition_id: item.metadata_key for item in self.conditions}
        for source, target in self.mapping:
            if source == target:
                raise ValueError("operator-code derangement must not contain fixed points")
            if metadata[source] != metadata[target]:
                raise ValueError("operator-code derangement must preserve realized R_eff and ACS")

    def target_for(self, condition_id: str) -> str:
        """Return the wrong conditioner-code identity for one actual condition."""

        if not isinstance(condition_id, str):
            raise TypeError("condition_id must be a string")
        try:
            return dict(self.mapping)[condition_id]
        except KeyError as exc:
            raise KeyError(f"condition {condition_id!r} is absent from the derangement") from exc

    def _semantic_payload(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "kind": "safetta_operator_code_derangement",
            "version": self.version,
            "seed": self.seed,
            "conditions": [item.to_dict() for item in self.conditions],
            "mapping": {source: target for source, target in self.mapping},
        }

    @property
    def semantic_sha256(self) -> str:
        """Hash the canonical, path-free design content for later seal binding."""

        encoded = json.dumps(
            self._semantic_payload(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, object]:
        """Return a canonical JSON-ready manifest without any observed result."""

        return {**self._semantic_payload(), "semantic_sha256": self.semantic_sha256}


def build_metadata_preserving_derangement(
    conditions: Sequence[OperatorCodeCondition],
    *,
    seed: int,
) -> OperatorCodeDerangement:
    """Build a deterministic no-fixed-point mapping within exact metadata strata.

    Every ``(R_eff, ACS)`` stratum must contain at least two conditions. The stable SHA-256
    ordering and a deterministic nonzero rotation make the output independent of input order.
    """

    if not isinstance(conditions, Sequence) or isinstance(conditions, (str, bytes, bytearray)):
        raise TypeError("conditions must be a sequence of OperatorCodeCondition values")
    normalized = tuple(conditions)
    if not normalized or not all(isinstance(item, OperatorCodeCondition) for item in normalized):
        raise TypeError("conditions must contain OperatorCodeCondition values")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    identifiers = [item.condition_id for item in normalized]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("condition identifiers must be unique")

    strata: dict[tuple[str, str], list[OperatorCodeCondition]] = defaultdict(list)
    for condition in normalized:
        strata[condition.metadata_key].append(condition)

    mapping: dict[str, str] = {}
    for metadata_key, members in sorted(strata.items()):
        if len(members) < 2:
            condition_id = members[0].condition_id
            raise ValueError(
                f"metadata stratum containing {condition_id!r} has no legal wrong-code partner"
            )

        def ordering_key(
            item: OperatorCodeCondition,
            stratum_key: tuple[str, str] = metadata_key,
        ) -> tuple[bytes, str]:
            payload = (
                f"{DERANGEMENT_VERSION}\0{seed}\0{stratum_key[0]}\0"
                f"{stratum_key[1]}\0{item.condition_id}"
            ).encode()
            return hashlib.sha256(payload).digest(), item.condition_id

        ordered = sorted(members, key=ordering_key)
        group_payload = (
            f"{DERANGEMENT_VERSION}\0{seed}\0{metadata_key[0]}\0{metadata_key[1]}\0"
            + "\0".join(item.condition_id for item in ordered)
        ).encode("utf-8")
        rotation = 1 + int.from_bytes(hashlib.sha256(group_payload).digest()[:8], "big") % (
            len(ordered) - 1
        )
        for index, source in enumerate(ordered):
            mapping[source.condition_id] = ordered[(index + rotation) % len(ordered)].condition_id

    canonical_conditions = tuple(sorted(normalized, key=lambda item: item.condition_id))
    canonical_mapping = tuple(sorted(mapping.items()))
    return OperatorCodeDerangement(
        version=DERANGEMENT_VERSION,
        seed=seed,
        conditions=canonical_conditions,
        mapping=canonical_mapping,
    )


def select_deranged_conditioner_code(
    actual_condition_id: str,
    conditioner_codes: Mapping[str, Tensor],
    derangement: OperatorCodeDerangement,
) -> Tensor:
    """Return a cloned wrong descriptor without accepting or changing DC masks.

    ``conditioner_codes`` must exactly cover the sealed derangement conditions. Measurement
    k-space, acquisition masks, and data-consistency masks are absent from this function by
    construction and therefore remain the caller's unchanged actual-condition objects.
    """

    if not isinstance(derangement, OperatorCodeDerangement):
        raise TypeError("derangement must be an OperatorCodeDerangement")
    if not isinstance(conditioner_codes, Mapping):
        raise TypeError("conditioner_codes must be a mapping")
    expected_ids = {item.condition_id for item in derangement.conditions}
    if set(conditioner_codes) != expected_ids:
        raise ValueError("conditioner_codes must exactly cover the derangement conditions")

    common_shape: tuple[int, ...] | None = None
    common_device: torch.device | None = None
    for condition_id, code in conditioner_codes.items():
        if not isinstance(condition_id, str) or not isinstance(code, Tensor):
            raise TypeError("conditioner_codes must map string identifiers to tensors")
        if code.ndim < 1 or code.shape[-1] < 2 or code.numel() == 0:
            raise ValueError("every conditioner code must have shape [..., width>=2]")
        if code.is_complex() or not bool(torch.isfinite(code).all().item()):
            raise ValueError("every conditioner code must be finite and real")
        if not bool(torch.all((code == 0) | (code == 1)).item()):
            raise ValueError("every conditioner code must be binary")
        shape = tuple(code.shape)
        if common_shape is None:
            common_shape = shape
            common_device = code.device
        elif shape != common_shape or code.device != common_device:
            raise ValueError("all conditioner codes must have identical shapes and devices")

    target = derangement.target_for(actual_condition_id)
    return conditioner_codes[target].clone()
