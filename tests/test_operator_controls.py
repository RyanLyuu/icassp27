"""Tests for deterministic, measurement-isolated submission ablation controls."""

from __future__ import annotations

import re

import pytest
import torch

from safetta_mri.operator_controls import (
    DERANGEMENT_VERSION,
    OperatorCodeCondition,
    OperatorCodeDerangement,
    build_metadata_preserving_derangement,
    select_deranged_conditioner_code,
)


def _conditions() -> tuple[OperatorCodeCondition, ...]:
    return (
        OperatorCodeCondition("C0", 4.0, 0.08),
        OperatorCodeCondition("C1", 8.0, 0.04),
        OperatorCodeCondition("C2", 4.0, 0.08),
        OperatorCodeCondition("C3", 8.0, 0.04),
    )


def _codes(width: int = 32) -> dict[str, torch.Tensor]:
    codes = {}
    for index, condition_id in enumerate(("C0", "C1", "C2", "C3")):
        code = torch.zeros(width, dtype=torch.bool)
        code[index::4] = True
        codes[condition_id] = code
    return codes


def test_derangement_is_deterministic_canonical_and_has_no_fixed_points() -> None:
    first = build_metadata_preserving_derangement(_conditions(), seed=271828)
    repeated = build_metadata_preserving_derangement(tuple(reversed(_conditions())), seed=271828)

    assert first == repeated
    assert first.version == DERANGEMENT_VERSION
    assert dict(first.mapping) == {"C0": "C2", "C1": "C3", "C2": "C0", "C3": "C1"}
    assert all(source != target for source, target in first.mapping)
    metadata = {condition.condition_id: condition.metadata_key for condition in first.conditions}
    assert all(metadata[source] == metadata[target] for source, target in first.mapping)
    assert re.fullmatch(r"[0-9a-f]{64}", first.semantic_sha256)
    assert first.to_dict()["semantic_sha256"] == first.semantic_sha256


def test_wrong_code_selector_cannot_change_measurement_or_dc_masks() -> None:
    derangement = build_metadata_preserving_derangement(_conditions(), seed=1)
    codes = _codes()
    actual_measurement_mask = codes["C0"].clone()
    actual_dc_mask = actual_measurement_mask.clone()
    measurement_before = actual_measurement_mask.clone()
    dc_before = actual_dc_mask.clone()

    selected = select_deranged_conditioner_code("C0", codes, derangement)

    torch.testing.assert_close(selected, codes["C2"])
    assert selected.data_ptr() != codes["C2"].data_ptr()
    torch.testing.assert_close(actual_measurement_mask, measurement_before)
    torch.testing.assert_close(actual_dc_mask, dc_before)
    selected.logical_not_()
    assert not torch.equal(selected, codes["C2"])


def test_derangement_fail_closes_on_singletons_fixed_points_and_bad_codes() -> None:
    with pytest.raises(ValueError, match="no legal wrong-code partner"):
        build_metadata_preserving_derangement(
            (*_conditions(), OperatorCodeCondition("C4", 6.0, 0.06)),
            seed=3,
        )

    canonical = tuple(sorted(_conditions(), key=lambda item: item.condition_id))
    with pytest.raises(ValueError, match="fixed points"):
        OperatorCodeDerangement(
            version=DERANGEMENT_VERSION,
            seed=3,
            conditions=canonical,
            mapping=(("C0", "C0"), ("C1", "C3"), ("C2", "C2"), ("C3", "C1")),
        )

    derangement = build_metadata_preserving_derangement(_conditions(), seed=3)
    missing = _codes()
    missing.pop("C3")
    with pytest.raises(ValueError, match="exactly cover"):
        select_deranged_conditioner_code("C0", missing, derangement)
    nonbinary = _codes()
    nonbinary["C2"] = nonbinary["C2"].float()
    nonbinary["C2"][0] = 0.5
    with pytest.raises(ValueError, match="binary"):
        select_deranged_conditioner_code("C0", nonbinary, derangement)
