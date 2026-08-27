"""Tests for deterministic, image-blind adaptation-slice selection."""

from __future__ import annotations

import pytest

from safetta_mri.slice_selection import select_adaptation_slices


def test_central_equispaced_rule_is_exact_deterministic_and_exhaustive() -> None:
    first = select_adaptation_slices(21, requested=8, edge_fraction=0.1)
    second = select_adaptation_slices(21, requested=8, edge_fraction=0.1)

    assert first == second
    assert first.edge_count == 2
    assert first.eligible_indices == tuple(range(2, 19))
    assert first.excluded_edge_indices == (0, 1, 19, 20)
    assert first.adaptation_indices == (2, 4, 7, 9, 11, 13, 16, 18)
    assert len(first.adaptation_indices) == len(set(first.adaptation_indices)) == 8
    assert set(first.adaptation_indices).isdisjoint(first.non_adaptation_indices)
    assert set(first.adaptation_indices) | set(first.non_adaptation_indices) == set(range(21))
    assert first.non_adaptation_indices == tuple(
        index for index in range(21) if index not in first.adaptation_indices
    )
    assert not first.short_volume_used_all_eligible


def test_short_volume_uses_all_eligible_slices_and_keeps_edges_in_complement() -> None:
    selection = select_adaptation_slices(5, requested=8, edge_fraction=0.2)

    assert selection.edge_count == 1
    assert selection.eligible_indices == (1, 2, 3)
    assert selection.adaptation_indices == (1, 2, 3)
    assert selection.non_adaptation_indices == (0, 4)
    assert selection.short_volume_used_all_eligible


def test_short_volume_can_fail_explicitly() -> None:
    with pytest.raises(ValueError, match="fewer than requested=8"):
        select_adaptation_slices(
            5,
            requested=8,
            edge_fraction=0.2,
            short_volume_policy="error",
        )


def test_single_requested_slice_uses_lower_discrete_center() -> None:
    selection = select_adaptation_slices(10, requested=1, edge_fraction=0.1)

    assert selection.eligible_indices == tuple(range(1, 9))
    assert selection.adaptation_indices == (4,)
    assert selection.non_adaptation_indices == (0, 1, 2, 3, 5, 6, 7, 8, 9)


@pytest.mark.parametrize(
    ("kwargs", "error_type", "message"),
    [
        ({"number_of_slices": 0}, ValueError, "positive integer"),
        ({"number_of_slices": True}, ValueError, "positive integer"),
        ({"number_of_slices": 8, "requested": 0}, ValueError, "positive integer"),
        (
            {"number_of_slices": 8, "edge_fraction": True},
            TypeError,
            "real number",
        ),
        (
            {"number_of_slices": 8, "edge_fraction": -0.01},
            ValueError,
            r"\[0, 0.5\)",
        ),
        (
            {"number_of_slices": 8, "edge_fraction": 0.5},
            ValueError,
            r"\[0, 0.5\)",
        ),
        (
            {"number_of_slices": 8, "short_volume_policy": "truncate"},
            ValueError,
            "short_volume_policy",
        ),
    ],
)
def test_invalid_selector_inputs_fail_closed(
    kwargs: dict[str, object],
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type, match=message):
        select_adaptation_slices(**kwargs)  # type: ignore[arg-type]
