"""Deterministic, leakage-safe Cartesian k-space mask splitting.

The split is performed at the phase-encoding-line level.  Acquired ACS lines
are reserved for the reconstruction input/data-consistency set (``theta``),
while the remaining acquired lines are stratified by normalized ``|ky|`` and
partitioned into reconstruction, adaptation, and early-stopping sets.
"""

from __future__ import annotations

import hashlib
import json
import operator
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

type BoolArray = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class CartesianMaskSplit:
    """A three-way partition of an acquired one-dimensional Cartesian mask.

    Attributes:
        theta: Lines available to the reconstruction input and data-consistency
            operations.  Every ACS line belongs to this set.
        lambda_opt: Held-out lines used to optimize the test-time latent.
        gamma_guard: Held-out lines used only for reliability checks and early
            stopping; these lines must not contribute adaptation gradients.
        seed: Stable 64-bit seed derived from the volume, condition, and user
            mask seed.
    """

    theta: BoolArray
    lambda_opt: BoolArray
    gamma_guard: BoolArray
    seed: int

    @property
    def gamma_stop(self) -> BoolArray:
        """Compatibility alias; new code must use :attr:`gamma_guard`."""

        return self.gamma_guard


def stable_split_seed(volume_id: str, condition_id: str, mask_seed: int) -> int:
    """Return a process-independent 64-bit seed for a mask split.

    Python's built-in ``hash`` is deliberately randomized between processes,
    so it is unsuitable for reproducible experiments.  This function instead
    hashes a canonical JSON payload with SHA-256.

    Args:
        volume_id: Stable identifier for the subject or volume.
        condition_id: Stable identifier for the acquisition test condition.
        mask_seed: User-controlled integer seed.

    Returns:
        An unsigned integer in ``[0, 2**64)`` accepted by NumPy generators.

    Raises:
        TypeError: If identifiers are not strings or ``mask_seed`` is not an
            integer-like value.
        ValueError: If either identifier is empty.
    """

    if not isinstance(volume_id, str) or not isinstance(condition_id, str):
        raise TypeError("volume_id and condition_id must be strings")
    if not volume_id or not condition_id:
        raise ValueError("volume_id and condition_id must be non-empty")
    try:
        normalized_mask_seed = operator.index(mask_seed)
    except TypeError as exc:
        raise TypeError("mask_seed must be an integer") from exc

    payload = json.dumps(
        [volume_id, condition_id, normalized_mask_seed],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def split_cartesian_mask(
    acquired_mask: ArrayLike,
    *,
    volume_id: str,
    condition_id: str,
    mask_seed: int,
    acs_mask: ArrayLike | None = None,
    acs_width: int | None = None,
    fractions: Sequence[float] = (0.70, 0.20, 0.10),
    n_frequency_bands: int = 4,
    min_lambda_lines: int = 4,
    min_gamma_lines: int = 2,
) -> CartesianMaskSplit:
    """Split acquired Cartesian lines without input/optimization/guard leakage.

    The requested fractions apply to acquired *non-ACS* lines.  Integer target
    counts are obtained by the largest-remainder rule.  Counts are then
    distributed across normalized ``|ky|`` bands as evenly as integer rounding
    allows.  Membership within every band is randomized by a stable seed.

    Exactly one of ``acs_mask`` and ``acs_width`` must be supplied.  When a
    width is supplied, the centered contiguous block of that width is treated
    as ACS.  All ACS lines must be present in ``acquired_mask``.

    Args:
        acquired_mask: One-dimensional binary mask over phase-encoding lines.
        volume_id: Stable subject/volume identifier used for seeding.
        condition_id: Stable operator-condition identifier used for seeding.
        mask_seed: User-controlled integer component of the stable seed.
        acs_mask: Explicit one-dimensional binary ACS mask.
        acs_width: Width of a centered, contiguous ACS block.
        fractions: Non-ACS fractions for ``theta``, ``lambda_opt``, and
            ``gamma_guard`` respectively; all must be positive and sum to one.
        n_frequency_bands: Number of equal-width normalized ``|ky|`` strata.
        min_lambda_lines: Minimum permitted number of adaptation-held-out lines.
        min_gamma_lines: Minimum permitted number of guard-held-out lines.

    Returns:
        A validated :class:`CartesianMaskSplit` whose masks are read-only.

    Raises:
        TypeError: If an integer parameter is not integer-like.
        ValueError: If masks or fractions are invalid, ACS is not fully
            acquired, or the target counts cannot meet held-out minima.
    """

    acquired = _as_boolean_mask(acquired_mask, "acquired_mask")
    acs = _resolve_acs(acquired, acs_mask=acs_mask, acs_width=acs_width)
    split_fractions = _validate_fractions(fractions)
    n_bands = _positive_integer(n_frequency_bands, "n_frequency_bands")
    minimum_lambda = _nonnegative_integer(min_lambda_lines, "min_lambda_lines")
    minimum_gamma = _nonnegative_integer(min_gamma_lines, "min_gamma_lines")

    non_acs_indices = np.flatnonzero(acquired & ~acs)
    target_counts = _largest_remainder_counts(int(non_acs_indices.size), split_fractions)
    if target_counts[1] < minimum_lambda or target_counts[2] < minimum_gamma:
        raise ValueError(
            "insufficient acquired non-ACS lines for held-out minima: "
            f"non_acs={non_acs_indices.size}, target_counts="
            f"(theta={target_counts[0]}, lambda_opt={target_counts[1]}, "
            f"gamma_guard={target_counts[2]}), requested_minima="
            f"(lambda_opt={minimum_lambda}, gamma_guard={minimum_gamma}); "
            "acquire more non-ACS lines or lower the minima"
        )

    seed = stable_split_seed(volume_id, condition_id, mask_seed)
    rng = np.random.default_rng(seed)
    band_ids = _normalized_frequency_bands(acquired.size, n_bands)
    non_acs_band_ids = band_ids[non_acs_indices]
    band_sizes = np.bincount(non_acs_band_ids, minlength=n_bands)
    allocation = _allocate_stratified_counts(band_sizes, split_fractions, target_counts)

    theta = np.zeros_like(acquired)
    lambda_opt = np.zeros_like(acquired)
    gamma_guard = np.zeros_like(acquired)
    theta[acs] = True

    outputs = (theta, lambda_opt, gamma_guard)
    for band in range(n_bands):
        indices = non_acs_indices[non_acs_band_ids == band]
        if indices.size == 0:
            continue
        shuffled = rng.permutation(indices)
        offset = 0
        for destination, count in zip(outputs, allocation[band], strict=True):
            next_offset = offset + int(count)
            destination[shuffled[offset:next_offset]] = True
            offset = next_offset

    result = CartesianMaskSplit(
        theta=theta,
        lambda_opt=lambda_opt,
        gamma_guard=gamma_guard,
        seed=seed,
    )
    validate_cartesian_split(
        acquired,
        result,
        acs_mask=acs,
        min_lambda_lines=minimum_lambda,
        min_gamma_lines=minimum_gamma,
    )
    for mask in (result.theta, result.lambda_opt, result.gamma_guard):
        mask.setflags(write=False)
    return result


def validate_cartesian_split(
    acquired_mask: ArrayLike,
    split: CartesianMaskSplit,
    *,
    acs_mask: ArrayLike | None = None,
    acs_width: int | None = None,
    min_lambda_lines: int = 0,
    min_gamma_lines: int = 0,
) -> None:
    """Validate partition, ACS protection, and held-out line invariants.

    Args:
        acquired_mask: Original one-dimensional binary acquisition mask.
        split: Candidate three-way split to validate.
        acs_mask: Explicit ACS mask; mutually exclusive with ``acs_width``.
        acs_width: Width of a centered ACS block.
        min_lambda_lines: Required minimum adaptation-held-out count.
        min_gamma_lines: Required minimum guard-held-out count.

    Raises:
        TypeError: If an integer parameter is not integer-like.
        ValueError: If any partition, coverage, ACS, shape, or count invariant
            is violated.
    """

    acquired = _as_boolean_mask(acquired_mask, "acquired_mask")
    acs = _resolve_acs(acquired, acs_mask=acs_mask, acs_width=acs_width)
    theta = _as_boolean_mask(split.theta, "split.theta")
    lambda_opt = _as_boolean_mask(split.lambda_opt, "split.lambda_opt")
    gamma_guard = _as_boolean_mask(split.gamma_guard, "split.gamma_guard")
    minimum_lambda = _nonnegative_integer(min_lambda_lines, "min_lambda_lines")
    minimum_gamma = _nonnegative_integer(min_gamma_lines, "min_gamma_lines")

    for name, mask in (
        ("split.theta", theta),
        ("split.lambda_opt", lambda_opt),
        ("split.gamma_guard", gamma_guard),
    ):
        if mask.shape != acquired.shape:
            raise ValueError(
                f"{name} shape {mask.shape} does not match acquired_mask shape {acquired.shape}"
            )
        if np.any(mask & ~acquired):
            raise ValueError(f"{name} contains lines that were not acquired")

    if np.any(theta & lambda_opt):
        raise ValueError("theta and lambda_opt must be disjoint")
    if np.any(theta & gamma_guard):
        raise ValueError("theta and gamma_guard must be disjoint")
    if np.any(lambda_opt & gamma_guard):
        raise ValueError("lambda_opt and gamma_guard must be disjoint")

    union = theta | lambda_opt | gamma_guard
    if not np.array_equal(union, acquired):
        missing = int(np.count_nonzero(acquired & ~union))
        extra = int(np.count_nonzero(union & ~acquired))
        raise ValueError(
            f"split union must equal acquired_mask exactly (missing={missing}, extra={extra})"
        )

    if not np.all(theta[acs]):
        raise ValueError("every ACS line must belong to theta")
    if np.any(lambda_opt[acs]) or np.any(gamma_guard[acs]):
        raise ValueError("ACS lines must not belong to held-out sets")

    lambda_count = int(np.count_nonzero(lambda_opt))
    gamma_count = int(np.count_nonzero(gamma_guard))
    if lambda_count < minimum_lambda:
        raise ValueError(f"lambda_opt has {lambda_count} lines; minimum is {minimum_lambda}")
    if gamma_count < minimum_gamma:
        raise ValueError(f"gamma_guard has {gamma_count} lines; minimum is {minimum_gamma}")


def _as_boolean_mask(mask: ArrayLike, name: str) -> BoolArray:
    """Normalize a one-dimensional binary array to an owned Boolean array."""

    array = np.asarray(mask)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {array.shape}")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if array.dtype == np.bool_:
        return array.astype(np.bool_, copy=True)
    try:
        finite = np.isfinite(array)
    except TypeError as exc:
        raise ValueError(f"{name} must contain only binary numeric values") from exc
    if not np.all(finite) or not np.all((array == 0) | (array == 1)):
        raise ValueError(f"{name} must contain only binary values 0 or 1")
    return array.astype(np.bool_, copy=True)


def _resolve_acs(
    acquired: BoolArray,
    *,
    acs_mask: ArrayLike | None,
    acs_width: int | None,
) -> BoolArray:
    """Construct and validate an ACS mask that is a subset of acquisition."""

    if (acs_mask is None) == (acs_width is None):
        raise ValueError("supply exactly one of acs_mask and acs_width")

    if acs_mask is not None:
        acs = _as_boolean_mask(acs_mask, "acs_mask")
        if acs.shape != acquired.shape:
            raise ValueError(
                f"acs_mask shape {acs.shape} does not match acquired_mask shape {acquired.shape}"
            )
    else:
        width = _positive_integer(acs_width, "acs_width")
        if width > acquired.size:
            raise ValueError(f"acs_width ({width}) exceeds mask length ({acquired.size})")
        acs = np.zeros_like(acquired)
        start = (acquired.size - width) // 2
        acs[start : start + width] = True

    if not np.any(acs):
        raise ValueError("acs_mask must contain at least one ACS line")
    missing = int(np.count_nonzero(acs & ~acquired))
    if missing:
        raise ValueError(f"all ACS lines must be acquired; {missing} ACS line(s) are missing")
    return acs


def _validate_fractions(fractions: Sequence[float]) -> NDArray[np.float64]:
    """Validate and normalize the three requested non-ACS fractions."""

    try:
        values = np.asarray(fractions, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("fractions must be three finite numeric values") from exc
    if values.shape != (3,):
        raise ValueError(
            "fractions must contain exactly three values for theta/lambda_opt/gamma_guard"
        )
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("all fractions must be finite and strictly positive")
    if not np.isclose(float(values.sum()), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError(f"fractions must sum to one; got {values.sum():.17g}")
    return values


def _largest_remainder_counts(total: int, fractions: NDArray[np.float64]) -> NDArray[np.int64]:
    """Apportion ``total`` items by the deterministic largest-remainder rule."""

    ideal = total * fractions
    counts = np.floor(ideal).astype(np.int64)
    remainder = total - int(counts.sum())
    if remainder:
        order = np.argsort(-(ideal - counts), kind="stable")
        counts[order[:remainder]] += 1
    return counts


def _normalized_frequency_bands(length: int, n_bands: int) -> NDArray[np.int64]:
    """Assign each centered ky line to an equal-width normalized |ky| band."""

    coordinates = np.arange(length, dtype=np.float64) - (length - 1) / 2.0
    maximum = float(np.max(np.abs(coordinates)))
    if maximum == 0.0:
        return np.zeros(length, dtype=np.int64)
    normalized_radius = np.abs(coordinates) / maximum
    bands = np.floor(normalized_radius * n_bands).astype(np.int64)
    return np.minimum(bands, n_bands - 1)


def _allocate_stratified_counts(
    band_sizes: NDArray[np.int64],
    fractions: NDArray[np.float64],
    global_targets: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Allocate exact global targets across bands near per-band ideals."""

    allocation = np.vstack([_largest_remainder_counts(int(size), fractions) for size in band_sizes])
    ideal = band_sizes[:, np.newaxis] * fractions[np.newaxis, :]

    # Independent row rounding can miss the globally rounded target by a few
    # lines.  Move lines from surplus to deficit columns in the band that adds
    # the least squared rounding error.  Every move preserves its band total.
    while not np.array_equal(allocation.sum(axis=0), global_targets):
        difference = global_targets - allocation.sum(axis=0)
        surplus_columns = np.flatnonzero(difference < 0)
        deficit_columns = np.flatnonzero(difference > 0)
        candidates: list[tuple[float, int, int, int]] = []
        for source in surplus_columns:
            for destination in deficit_columns:
                for band in np.flatnonzero(allocation[:, source] > 0):
                    before = (allocation[band, source] - ideal[band, source]) ** 2 + (
                        allocation[band, destination] - ideal[band, destination]
                    ) ** 2
                    after = (allocation[band, source] - 1 - ideal[band, source]) ** 2 + (
                        allocation[band, destination] + 1 - ideal[band, destination]
                    ) ** 2
                    candidates.append(
                        (float(after - before), int(band), int(source), int(destination))
                    )
        if not candidates:  # Defensive: valid row/global margins imply candidates.
            raise RuntimeError("failed to reconcile stratified allocation")
        _, band, source, destination = min(candidates)
        allocation[band, source] -= 1
        allocation[band, destination] += 1

    return allocation


def _positive_integer(value: int | None, name: str) -> int:
    """Return ``value`` as a positive Python integer or raise clearly."""

    try:
        normalized = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if normalized <= 0:
        raise ValueError(f"{name} must be positive")
    return normalized


def _nonnegative_integer(value: int, name: str) -> int:
    """Return ``value`` as a nonnegative Python integer or raise clearly."""

    try:
        normalized = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if normalized < 0:
        raise ValueError(f"{name} must be nonnegative")
    return normalized


__all__ = [
    "CartesianMaskSplit",
    "split_cartesian_mask",
    "stable_split_seed",
    "validate_cartesian_split",
]
