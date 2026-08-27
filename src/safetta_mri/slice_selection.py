"""Deterministic, image-blind selection of volume adaptation slices.

The selector in this module consumes only the number of slices and fixed
protocol parameters.  It cannot inspect anatomy, reconstruction quality,
ground truth, filenames, or image-derived statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import floor, isfinite
from numbers import Real
from typing import Literal

__all__ = [
    "SLICE_SELECTOR_VERSION",
    "AdaptationSliceSelection",
    "ShortVolumePolicy",
    "select_adaptation_slices",
]

SLICE_SELECTOR_VERSION = "central_equispaced_position_v1"
"""Versioned identifier for the image-blind selector implemented here."""

ShortVolumePolicy = Literal["use_all_eligible", "error"]


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")


def _validate_edge_fraction(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("edge_fraction must be a real number in [0, 0.5).")
    normalized = float(value)
    if not isfinite(normalized) or not 0.0 <= normalized < 0.5:
        raise ValueError("edge_fraction must be finite and lie in [0, 0.5).")
    return normalized


@dataclass(frozen=True)
class AdaptationSliceSelection:
    """Auditable partition produced by :func:`select_adaptation_slices`.

    ``adaptation_indices`` and ``non_adaptation_indices`` are a disjoint,
    exhaustive partition of ``range(number_of_slices)``.  Edge slices excluded
    from adaptation remain in ``non_adaptation_indices`` so every acquired
    slice has an explicit reporting role.  ``eligible_indices`` records the
    central region from which adaptation slices were allowed to be selected.
    """

    number_of_slices: int
    requested_slices: int
    edge_fraction: float
    edge_count: int
    eligible_indices: tuple[int, ...]
    excluded_edge_indices: tuple[int, ...]
    adaptation_indices: tuple[int, ...]
    non_adaptation_indices: tuple[int, ...]
    short_volume_used_all_eligible: bool

    def __post_init__(self) -> None:
        _positive_integer(self.number_of_slices, "number_of_slices")
        _positive_integer(self.requested_slices, "requested_slices")
        _validate_edge_fraction(self.edge_fraction)
        if isinstance(self.edge_count, bool) or not isinstance(self.edge_count, int):
            raise TypeError("edge_count must be an integer.")
        if not 0 <= self.edge_count < self.number_of_slices / 2:
            raise ValueError("edge_count must retain a non-empty central region.")
        if self.edge_count != floor(self.number_of_slices * self.edge_fraction):
            raise ValueError("edge_count must equal floor(number_of_slices * edge_fraction).")
        if not isinstance(self.short_volume_used_all_eligible, bool):
            raise TypeError("short_volume_used_all_eligible must be Boolean.")

        full = tuple(range(self.number_of_slices))
        full_set = set(full)
        expected_eligible = tuple(range(self.edge_count, self.number_of_slices - self.edge_count))
        expected_excluded = tuple(index for index in full if index not in expected_eligible)
        if self.eligible_indices != expected_eligible:
            raise ValueError("eligible_indices do not match the declared central edge rule.")
        if self.excluded_edge_indices != expected_excluded:
            raise ValueError("excluded_edge_indices must be the complement of eligibility.")

        adaptation = self.adaptation_indices
        non_adaptation = self.non_adaptation_indices
        if adaptation != tuple(sorted(set(adaptation))):
            raise ValueError("adaptation_indices must be sorted and unique.")
        if non_adaptation != tuple(sorted(set(non_adaptation))):
            raise ValueError("non_adaptation_indices must be sorted and unique.")
        if not adaptation:
            raise ValueError("at least one adaptation slice must be selected.")
        if not set(adaptation).issubset(set(expected_eligible)):
            raise ValueError("adaptation_indices must be drawn only from eligible_indices.")
        eligible_count = len(expected_eligible)
        expected_count = min(self.requested_slices, eligible_count)
        if len(adaptation) != expected_count:
            raise ValueError("adaptation_indices do not match the requested/eligible count.")
        expected_short_flag = eligible_count < self.requested_slices
        if self.short_volume_used_all_eligible != expected_short_flag:
            raise ValueError("short-volume provenance is inconsistent with eligibility.")
        if set(adaptation) & set(non_adaptation):
            raise ValueError("adaptation and non-adaptation indices must be disjoint.")
        if set(adaptation) | set(non_adaptation) != full_set:
            raise ValueError(
                "adaptation and non-adaptation indices must partition the full volume."
            )
        if non_adaptation != tuple(index for index in full if index not in adaptation):
            raise ValueError("non_adaptation_indices must be the ordered adaptation complement.")


def select_adaptation_slices(
    number_of_slices: int,
    *,
    requested: int = 8,
    edge_fraction: float = 0.1,
    short_volume_policy: ShortVolumePolicy = "use_all_eligible",
) -> AdaptationSliceSelection:
    r"""Select central, equally spaced adaptation slices without reading data.

    For ``N=number_of_slices`` and fixed ``q=edge_fraction``, discard
    ``e=floor(N*q)`` positions from each edge for *adaptation eligibility* and
    let ``E=(e, ..., N-e-1)`` contain ``m=N-2e`` eligible indices.  If ``m`` is
    at least ``requested=k``, select for ``j=0,...,k-1``

    ``s_j = e + floor(j*(m-1)/(k-1) + 1/2)``.

    For ``k=1``, select ``e + floor((m-1)/2)``.  Half-up rounding makes the
    rule platform-independent, and ``m>=k`` guarantees unique indices.  If a
    volume has fewer than ``requested`` eligible slices, ``use_all_eligible``
    returns all of them; ``error`` fails explicitly.  All unselected positions,
    including ineligible edge slices, are returned as non-adaptation indices.
    The function accepts no image or quality input and is deterministic.
    """

    _positive_integer(number_of_slices, "number_of_slices")
    _positive_integer(requested, "requested")
    normalized_edge_fraction = _validate_edge_fraction(edge_fraction)
    if short_volume_policy not in ("use_all_eligible", "error"):
        raise ValueError("short_volume_policy must be either 'use_all_eligible' or 'error'.")

    edge_count = floor(number_of_slices * normalized_edge_fraction)
    eligible = tuple(range(edge_count, number_of_slices - edge_count))
    eligible_count = len(eligible)
    if eligible_count < requested:
        if short_volume_policy == "error":
            raise ValueError(
                f"only {eligible_count} slices are eligible, fewer than requested={requested}."
            )
        adaptation = eligible
        used_all = True
    elif requested == 1:
        adaptation = (edge_count + (eligible_count - 1) // 2,)
        used_all = False
    else:
        denominator = requested - 1
        adaptation = tuple(
            edge_count + (2 * index * (eligible_count - 1) + denominator) // (2 * denominator)
            for index in range(requested)
        )
        used_all = False

    full = tuple(range(number_of_slices))
    adaptation_set = set(adaptation)
    non_adaptation = tuple(index for index in full if index not in adaptation_set)
    eligible_set = set(eligible)
    excluded = tuple(index for index in full if index not in eligible_set)
    return AdaptationSliceSelection(
        number_of_slices=number_of_slices,
        requested_slices=requested,
        edge_fraction=normalized_edge_fraction,
        edge_count=edge_count,
        eligible_indices=eligible,
        excluded_edge_indices=excluded,
        adaptation_indices=adaptation,
        non_adaptation_indices=non_adaptation,
        short_volume_used_all_eligible=used_all,
    )
