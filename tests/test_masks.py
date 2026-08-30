"""Tests for deterministic one-dimensional Cartesian mask generation."""

from __future__ import annotations

import pytest
import torch

from measure_before_adapt_mri.masks import (
    generate_cartesian_mask,
    generate_mask_from_condition,
)


@pytest.mark.parametrize("family", ["variable_density_random", "jittered_equispaced"])
def test_masks_are_deterministic_binary_and_preserve_contiguous_acs(family: str) -> None:
    mask_a, metadata_a = generate_cartesian_mask(128, 4, 0.08, 771, family=family)
    mask_b, metadata_b = generate_cartesian_mask(128, 4, 0.08, 771, family=family)

    assert mask_a.dtype == torch.bool
    assert torch.equal(mask_a, mask_b)
    assert metadata_a == metadata_b
    assert bool(mask_a[metadata_a.acs_start : metadata_a.acs_stop].all())
    assert metadata_a.acs_count == metadata_a.acs_stop - metadata_a.acs_start
    assert metadata_a.actual_sample_count == int(mask_a.sum())


@pytest.mark.parametrize(
    ("width", "acceleration", "acs_fraction"),
    [(96, 4, 0.08), (128, 6, 0.06), (160, 8, 0.04)],
)
@pytest.mark.parametrize("family", ["variable_density_random", "jittered_equispaced"])
def test_actual_acceleration_matches_discrete_target(
    family: str,
    width: int,
    acceleration: float,
    acs_fraction: float,
) -> None:
    mask, metadata = generate_cartesian_mask(
        width,
        acceleration,
        acs_fraction,
        13,
        family=family,
    )

    expected_count = round(width / acceleration)
    assert int(mask.sum()) == expected_count
    assert metadata.target_sample_count == expected_count
    assert metadata.actual_effective_acceleration == pytest.approx(width / expected_count)
    assert abs(metadata.actual_effective_acceleration - acceleration) <= 0.25


@pytest.mark.parametrize("family", ["variable_density_random", "jittered_equispaced"])
def test_seed_changes_non_acs_pattern(family: str) -> None:
    mask_a, metadata = generate_cartesian_mask(192, 5, 0.06, 21, family=family)
    mask_b, _ = generate_cartesian_mask(192, 5, 0.06, 22, family=family)
    non_acs = torch.ones(192, dtype=torch.bool)
    non_acs[metadata.acs_start : metadata.acs_stop] = False

    assert not torch.equal(mask_a[non_acs], mask_b[non_acs])


def test_family_changes_non_acs_pattern() -> None:
    vdr, metadata = generate_cartesian_mask(192, 5, 0.06, 21, family="variable_density_random")
    equispaced, _ = generate_cartesian_mask(192, 5, 0.06, 21, family="jittered_equispaced")
    non_acs = torch.ones(192, dtype=torch.bool)
    non_acs[metadata.acs_start : metadata.acs_stop] = False

    assert not torch.equal(vdr[non_acs], equispaced[non_acs])


def test_condition_mapping_matches_protocol_schema() -> None:
    condition = {
        "id": "C3",
        "family": "jittered_equispaced",
        "effective_acceleration": 8,
        "acs_fraction": 0.04,
    }
    mask, metadata = generate_mask_from_condition(160, condition, seed=904)

    assert mask.shape == (160,)
    assert metadata.family == condition["family"]
    assert metadata.requested_effective_acceleration == condition["effective_acceleration"]
    assert metadata.requested_acs_fraction == condition["acs_fraction"]


def test_source_condition_can_inherit_parent_family() -> None:
    source_condition = {"effective_acceleration": 6, "acs_fraction": 0.06}
    mask, metadata = generate_mask_from_condition(
        192,
        source_condition,
        seed=55,
        family="variable_density_random",
    )

    assert mask.shape == (192,)
    assert metadata.family == "variable_density_random"
    assert metadata.actual_sample_count == round(192 / 6)


@pytest.mark.parametrize(
    ("kwargs", "exception"),
    [
        ({"width": 1, "effective_acceleration": 4, "acs_fraction": 0.08}, ValueError),
        ({"width": 64, "effective_acceleration": 0, "acs_fraction": 0.08}, ValueError),
        ({"width": 64, "effective_acceleration": 8, "acs_fraction": 0.5}, ValueError),
    ],
)
def test_invalid_requests_fail_loudly(
    kwargs: dict[str, float | int], exception: type[Exception]
) -> None:
    with pytest.raises(exception):
        generate_cartesian_mask(**kwargs, seed=0, family="variable_density_random")
