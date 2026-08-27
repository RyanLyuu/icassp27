"""Versioned deterministic one-dimensional Cartesian sampling masks.

These algorithms define the retrospective sampling families in the v1 protocol
and are also used by leakage-control tests.  They do not prescribe prospective
scanner trajectories, and a generated mask is a method input rather than
experimental evidence.  Manuscript results still require authorized real data,
sealed manifests, trained checkpoints, and the formal analysis path.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor

MaskFamily = Literal["variable_density_random", "jittered_equispaced"]
MASK_GENERATOR_VERSION = "retrospective-cartesian-v1"

__all__ = [
    "MASK_GENERATOR_VERSION",
    "MaskFamily",
    "MaskMetadata",
    "generate_cartesian_mask",
    "generate_mask_from_condition",
    "jittered_equispaced_mask",
    "variable_density_random_mask",
]

_SUPPORTED_FAMILIES: tuple[MaskFamily, ...] = (
    "variable_density_random",
    "jittered_equispaced",
)


@dataclass(frozen=True, slots=True)
class MaskMetadata:
    """Auditable metadata for a generated phase-encode line mask."""

    family: MaskFamily
    width: int
    requested_effective_acceleration: float
    requested_acs_fraction: float
    seed: int
    target_sample_count: int
    actual_sample_count: int
    actual_effective_acceleration: float
    acs_start: int
    acs_stop: int
    acs_count: int
    generator_version: str = field(default=MASK_GENERATOR_VERSION, init=False)

    def as_dict(self) -> dict[str, int | float | str]:
        """Return metadata in a YAML/JSON-friendly representation."""
        return {
            "generator_version": self.generator_version,
            "family": self.family,
            "width": self.width,
            "requested_effective_acceleration": self.requested_effective_acceleration,
            "requested_acs_fraction": self.requested_acs_fraction,
            "seed": self.seed,
            "target_sample_count": self.target_sample_count,
            "actual_sample_count": self.actual_sample_count,
            "actual_effective_acceleration": self.actual_effective_acceleration,
            "acs_start": self.acs_start,
            "acs_stop": self.acs_stop,
            "acs_count": self.acs_count,
        }


def _validate_request(
    width: int,
    effective_acceleration: float,
    acs_fraction: float,
    seed: int,
) -> tuple[int, int, int]:
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError("width must be an integer")
    if width < 2:
        raise ValueError("width must be at least 2")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    acceleration = float(effective_acceleration)
    fraction = float(acs_fraction)
    if not torch.isfinite(torch.tensor(acceleration)) or acceleration < 1.0:
        raise ValueError("effective_acceleration must be finite and at least 1")
    if not torch.isfinite(torch.tensor(fraction)) or not 0.0 < fraction <= 1.0:
        raise ValueError("acs_fraction must be finite and in (0, 1]")

    target_count = min(width, max(1, round(width / acceleration)))
    acs_count = min(width, max(1, round(width * fraction)))
    if acs_count > target_count:
        raise ValueError(
            "ACS line count exceeds the total requested sample count; decrease "
            "acs_fraction or effective_acceleration"
        )

    acs_start = (width - acs_count) // 2
    return target_count, acs_start, acs_start + acs_count


def _generator(seed: int) -> torch.Generator:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def _base_mask(width: int, acs_start: int, acs_stop: int) -> Tensor:
    mask = torch.zeros(width, dtype=torch.bool)
    mask[acs_start:acs_stop] = True
    return mask


def _metadata(
    mask: Tensor,
    *,
    family: MaskFamily,
    width: int,
    effective_acceleration: float,
    acs_fraction: float,
    seed: int,
    target_count: int,
    acs_start: int,
    acs_stop: int,
) -> MaskMetadata:
    actual_count = int(mask.sum().item())
    return MaskMetadata(
        family=family,
        width=width,
        requested_effective_acceleration=float(effective_acceleration),
        requested_acs_fraction=float(acs_fraction),
        seed=seed,
        target_sample_count=target_count,
        actual_sample_count=actual_count,
        actual_effective_acceleration=width / actual_count,
        acs_start=acs_start,
        acs_stop=acs_stop,
        acs_count=acs_stop - acs_start,
    )


def variable_density_random_mask(
    width: int,
    effective_acceleration: float,
    acs_fraction: float,
    seed: int,
) -> tuple[Tensor, MaskMetadata]:
    """Generate an exact-count variable-density random line mask.

    Non-ACS lines are drawn without replacement.  Their probability decays
    smoothly with normalized distance from the k-space centre, while a small
    probability floor keeps the full phase-encode extent reachable.
    """
    target_count, acs_start, acs_stop = _validate_request(
        width, effective_acceleration, acs_fraction, seed
    )
    mask = _base_mask(width, acs_start, acs_stop)
    extra_count = target_count - (acs_stop - acs_start)

    if extra_count:
        available = torch.cat((torch.arange(acs_start), torch.arange(acs_stop, width)))
        centre = (width - 1) / 2.0
        max_distance = max(centre, 0.5)
        normalized_distance = torch.abs(available.to(torch.float64) - centre) / max_distance
        weights = torch.clamp(1.0 - normalized_distance, min=0.0).pow(4) + 0.02
        selected_offsets = torch.multinomial(
            weights,
            extra_count,
            replacement=False,
            generator=_generator(seed),
        )
        mask[available[selected_offsets]] = True

    return mask, _metadata(
        mask,
        family="variable_density_random",
        width=width,
        effective_acceleration=effective_acceleration,
        acs_fraction=acs_fraction,
        seed=seed,
        target_count=target_count,
        acs_start=acs_start,
        acs_stop=acs_stop,
    )


def jittered_equispaced_mask(
    width: int,
    effective_acceleration: float,
    acs_fraction: float,
    seed: int,
) -> tuple[Tensor, MaskMetadata]:
    """Generate an exact-count, bounded-jitter equispaced line mask.

    Available non-ACS lines are partitioned into equal-size strata.  One line
    near each stratum centre is selected with bounded random jitter.  This
    gives deterministic, unique, spatially distributed samples without
    pretending to reproduce a vendor-specific acquisition sequence.
    """
    target_count, acs_start, acs_stop = _validate_request(
        width, effective_acceleration, acs_fraction, seed
    )
    mask = _base_mask(width, acs_start, acs_stop)
    extra_count = target_count - (acs_stop - acs_start)

    if extra_count:
        available = torch.cat((torch.arange(acs_start), torch.arange(acs_stop, width)))
        generator = _generator(seed)
        available_count = int(available.numel())
        selected: list[Tensor] = []
        for index in range(extra_count):
            lower = index * available_count // extra_count
            upper = (index + 1) * available_count // extra_count
            centre = (lower + upper - 1) // 2
            radius = max(0, (upper - lower) // 3)
            if radius:
                jitter = int(
                    torch.randint(
                        -radius,
                        radius + 1,
                        (),
                        generator=generator,
                    ).item()
                )
            else:
                jitter = 0
            selected.append(available[min(max(centre + jitter, lower), upper - 1)])
        mask[torch.stack(selected)] = True

    return mask, _metadata(
        mask,
        family="jittered_equispaced",
        width=width,
        effective_acceleration=effective_acceleration,
        acs_fraction=acs_fraction,
        seed=seed,
        target_count=target_count,
        acs_start=acs_start,
        acs_stop=acs_stop,
    )


def generate_cartesian_mask(
    width: int,
    effective_acceleration: float,
    acs_fraction: float,
    seed: int,
    *,
    family: MaskFamily,
) -> tuple[Tensor, MaskMetadata]:
    """Dispatch to a supported mask family using a common call contract."""
    if family == "variable_density_random":
        return variable_density_random_mask(width, effective_acceleration, acs_fraction, seed)
    if family == "jittered_equispaced":
        return jittered_equispaced_mask(width, effective_acceleration, acs_fraction, seed)
    supported = ", ".join(_SUPPORTED_FAMILIES)
    raise ValueError(f"unsupported mask family {family!r}; expected one of: {supported}")


def generate_mask_from_condition(
    width: int,
    condition: Mapping[str, Any],
    *,
    seed: int,
    family: MaskFamily | None = None,
) -> tuple[Tensor, MaskMetadata]:
    """Generate a mask directly from a protocol YAML condition mapping.

    The mapping must provide ``effective_acceleration`` and ``acs_fraction``.
    Test/development conditions may provide ``family`` in the mapping; source
    conditions inherit their family from the parent YAML block, so callers may
    pass it through the keyword-only ``family`` argument.
    """
    if not isinstance(condition, Mapping):
        raise TypeError("condition must be a mapping")
    required = ("effective_acceleration", "acs_fraction")
    missing = [key for key in required if key not in condition]
    if missing:
        raise KeyError(f"condition is missing required fields: {', '.join(missing)}")

    resolved_family = condition.get("family", family)
    if resolved_family is None:
        raise KeyError("condition must define family or receive it as an argument")
    if not isinstance(resolved_family, str):
        raise TypeError("condition family must be a string")
    return generate_cartesian_mask(
        width,
        float(condition["effective_acceleration"]),
        float(condition["acs_fraction"]),
        seed,
        family=resolved_family,  # type: ignore[arg-type]
    )
