from __future__ import annotations

from pathlib import Path

import pytest
import torch

from measure_before_adapt_mri.study import (
    assign_predictor_roles,
    load_study_definition,
    select_probe_mask,
)


def test_checked_in_study_locks_public_joint_training_baseline() -> None:
    root = Path(__file__).resolve().parents[1]
    definition = load_study_definition(root / "configs" / "study.yaml")
    assert definition.checkpoint_sha256 == "0753fa9723e4321fcb99ae961d685929c7fccfe559e9bd450d80901ee366af87"
    assert "MLI-lab/ttt_for_deep_learning_cs" in definition.public_tta_reference
    assert definition.official_tta.max_epochs == 2500
    assert definition.official_tta.window_size == 100
    assert len({condition.shift_family for condition in definition.conditions}) >= 2


def test_predictor_roles_are_deterministic_and_volume_disjoint() -> None:
    volume_ids = [f"volume-{index}" for index in range(10)]
    first = assign_predictor_roles(volume_ids, seed="locked-seed", test_fraction=0.3)
    second = assign_predictor_roles(list(reversed(volume_ids)), seed="locked-seed", test_fraction=0.3)
    assert first == second
    assert list(first.values()).count("predictor_test") == 3
    assert set(first) == set(volume_ids)


def test_probe_selection_is_deterministic_non_acs_and_leaves_input() -> None:
    acquired = torch.zeros(64, dtype=torch.bool)
    acquired[::2] = True
    acquired[28:36] = True
    first = select_probe_mask(
        acquired,
        acs_start=28,
        acs_stop=36,
        fraction=0.2,
        minimum_lines=4,
        seed=19,
    )
    second = select_probe_mask(
        acquired,
        acs_start=28,
        acs_stop=36,
        fraction=0.2,
        minimum_lines=4,
        seed=19,
    )
    torch.testing.assert_close(first, second)
    assert not first[28:36].any()
    assert not (first & ~acquired).any()
    assert (acquired & ~first).any()


def test_role_assignment_rejects_duplicate_volumes() -> None:
    with pytest.raises(ValueError, match="unique"):
        assign_predictor_roles(
            ["volume-a", "volume-b", "volume-c", "volume-a"],
            seed="seed",
            test_fraction=0.25,
        )
