"""Tests for deterministic leakage-safe Cartesian mask partitioning."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from safetta_mri.splits import (
    CartesianMaskSplit,
    split_cartesian_mask,
    stable_split_seed,
    validate_cartesian_split,
)


def test_seed_is_stable_and_not_python_hash_dependent() -> None:
    """The canonical SHA-256 mapping has a fixed cross-process value."""

    assert stable_split_seed("vol-alpha", "C2", 17) == 3162035126978273014
    assert stable_split_seed("vol-alpha", "C2", 17) == stable_split_seed("vol-alpha", "C2", 17)


def test_split_is_deterministic_for_same_identifiers() -> None:
    acquired = np.ones(128, dtype=bool)

    first = split_cartesian_mask(
        acquired,
        volume_id="volume-001",
        condition_id="equispaced-r8",
        mask_seed=41,
        acs_width=12,
    )
    second = split_cartesian_mask(
        acquired,
        volume_id="volume-001",
        condition_id="equispaced-r8",
        mask_seed=41,
        acs_width=12,
    )

    assert first.seed == second.seed
    assert np.array_equal(first.theta, second.theta)
    assert np.array_equal(first.lambda_opt, second.lambda_opt)
    assert np.array_equal(first.gamma_guard, second.gamma_guard)
    assert not first.theta.flags.writeable


def test_volume_or_condition_id_changes_membership() -> None:
    acquired = np.ones(192, dtype=bool)
    common = dict(acquired_mask=acquired, mask_seed=7, acs_width=16)

    reference = split_cartesian_mask(**common, volume_id="volume-a", condition_id="C1")
    other_volume = split_cartesian_mask(**common, volume_id="volume-b", condition_id="C1")
    other_condition = split_cartesian_mask(**common, volume_id="volume-a", condition_id="C3")

    assert not np.array_equal(reference.lambda_opt, other_volume.lambda_opt)
    assert not np.array_equal(reference.gamma_guard, other_condition.gamma_guard)


def test_partition_is_disjoint_and_covers_sparse_acquisition() -> None:
    acquired = np.zeros(160, dtype=bool)
    acquired[::3] = True
    acquired[72:88] = True
    split = split_cartesian_mask(
        acquired,
        volume_id="sparse-volume",
        condition_id="C0",
        mask_seed=3,
        acs_width=16,
    )

    assert not np.any(split.theta & split.lambda_opt)
    assert not np.any(split.theta & split.gamma_guard)
    assert not np.any(split.lambda_opt & split.gamma_guard)
    assert np.array_equal(split.theta | split.lambda_opt | split.gamma_guard, acquired)
    validate_cartesian_split(acquired, split, acs_width=16)


def test_explicit_acs_is_reserved_exclusively_for_theta() -> None:
    acquired = np.ones(96, dtype=bool)
    acs = np.zeros_like(acquired)
    acs[43:53] = True
    split = split_cartesian_mask(
        acquired,
        volume_id="acs-volume",
        condition_id="C0",
        mask_seed=11,
        acs_mask=acs,
    )

    assert np.all(split.theta[acs])
    assert not np.any(split.lambda_opt[acs])
    assert not np.any(split.gamma_guard[acs])

    leaking = replace(
        split,
        theta=np.array(split.theta, copy=True),
        lambda_opt=np.array(split.lambda_opt, copy=True),
    )
    leaking.theta[45] = False
    leaking.lambda_opt[45] = True
    with pytest.raises(ValueError, match="ACS"):
        validate_cartesian_split(acquired, leaking, acs_mask=acs)


def test_non_acs_counts_follow_ratio_and_each_band_is_stratified() -> None:
    length = 256
    acquired = np.ones(length, dtype=bool)
    acs_width = 16
    split = split_cartesian_mask(
        acquired,
        volume_id="ratio-volume",
        condition_id="C2",
        mask_seed=29,
        acs_width=acs_width,
        n_frequency_bands=4,
    )

    acs = np.zeros(length, dtype=bool)
    acs[(length - acs_width) // 2 : (length + acs_width) // 2] = True
    non_acs = ~acs
    observed = np.array(
        [
            np.count_nonzero(split.theta & non_acs),
            np.count_nonzero(split.lambda_opt & non_acs),
            np.count_nonzero(split.gamma_guard & non_acs),
        ]
    )
    assert np.array_equal(observed, np.array([168, 48, 24]))

    coordinates = np.arange(length) - (length - 1) / 2.0
    normalized = np.abs(coordinates) / np.max(np.abs(coordinates))
    bands = np.minimum((normalized * 4).astype(int), 3)
    masks = (split.theta, split.lambda_opt, split.gamma_guard)
    fractions = np.array([0.70, 0.20, 0.10])
    for band in range(4):
        in_band = (bands == band) & non_acs
        actual = np.array([np.count_nonzero(mask & in_band) for mask in masks])
        ideal = np.count_nonzero(in_band) * fractions
        assert np.max(np.abs(actual - ideal)) <= 1.0


def test_too_few_non_acs_lines_fails_with_clear_minimum_error() -> None:
    acquired = np.ones(24, dtype=bool)

    with pytest.raises(ValueError, match=r"insufficient acquired non-ACS lines.*gamma_guard"):
        split_cartesian_mask(
            acquired,
            volume_id="small-volume",
            condition_id="C0",
            mask_seed=0,
            acs_width=16,
            min_lambda_lines=2,
            min_gamma_lines=2,
        )


def test_validator_rejects_overlap_and_missing_coverage() -> None:
    acquired = np.ones(64, dtype=bool)
    split = split_cartesian_mask(
        acquired,
        volume_id="invalid-volume",
        condition_id="C0",
        mask_seed=2,
        acs_width=8,
    )

    overlapping = CartesianMaskSplit(
        theta=np.array(split.theta, copy=True),
        lambda_opt=np.array(split.lambda_opt, copy=True),
        gamma_guard=np.array(split.gamma_guard, copy=True),
        seed=split.seed,
    )
    held_out_line = int(np.flatnonzero(overlapping.lambda_opt)[0])
    overlapping.theta[held_out_line] = True
    with pytest.raises(ValueError, match="disjoint"):
        validate_cartesian_split(acquired, overlapping, acs_width=8)

    missing = CartesianMaskSplit(
        theta=np.array(split.theta, copy=True),
        lambda_opt=np.array(split.lambda_opt, copy=True),
        gamma_guard=np.array(split.gamma_guard, copy=True),
        seed=split.seed,
    )
    missing_line = int(np.flatnonzero(missing.theta & ~_central_mask(64, 8))[0])
    missing.theta[missing_line] = False
    with pytest.raises(ValueError, match="union"):
        validate_cartesian_split(acquired, missing, acs_width=8)


def _central_mask(length: int, width: int) -> np.ndarray:
    """Return a centered Boolean mask for test fixture manipulation."""

    mask = np.zeros(length, dtype=bool)
    start = (length - width) // 2
    mask[start : start + width] = True
    return mask
