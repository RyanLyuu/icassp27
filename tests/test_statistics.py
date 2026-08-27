"""Tests for fixed-seed, acquisition-volume statistical analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from safetta_mri.statistics import (
    ANALYSIS_VERSION,
    FIXED_SEED_BOOTSTRAP_SCHEME,
    FIXED_SEED_INFERENTIAL_POPULATION,
    FIXED_SEED_ROLE,
    evaluate_minimum_improvement_gate,
    evaluate_no_harm_gate,
    factorial_interaction_log_ratios,
    holm_adjust,
    paired_sign_flip_pvalue,
    paired_volume_log_ratios,
    paired_volume_training_seed_log_ratios,
    studentized_wild_bootstrap_pvalue,
    summarize_factorial_interaction,
    summarize_paired_nmse,
    validate_metric_rows,
)


def _metrics(n_volumes: int = 12) -> pd.DataFrame:
    rows = []
    for volume in range(n_volumes):
        for condition_index, condition in enumerate(("C0", "C1", "C2", "C3")):
            for mask_seed in (0, 1):
                for training_seed in (11, 22, 33):
                    reference_nmse = 0.04 + volume * 0.001 + condition_index * 0.002
                    # I=(P-B5)-(B4-B3)=log(.90)-log(.98)
                    for method, ratio in (
                        ("B3", 1.0),
                        ("B4", 0.98),
                        ("B5", 1.0),
                        ("P", 0.90),
                    ):
                        rows.append(
                            {
                                "volume_id": f"volume-{volume:03d}",
                                "condition_id": condition,
                                "mask_seed": mask_seed,
                                "training_seed": training_seed,
                                "method": method,
                                "nmse": reference_nmse * ratio,
                            }
                        )
    return pd.DataFrame(rows)


def test_mask_repetitions_are_arithmetic_averaged_before_log_contrast() -> None:
    metrics = _metrics(2)
    target = (
        (metrics["volume_id"] == "volume-000")
        & (metrics["condition_id"] == "C1")
        & (metrics["training_seed"] == 11)
    )
    metrics.loc[target & (metrics["mask_seed"] == 0) & (metrics["method"] == "B5"), "nmse"] = 1.0
    metrics.loc[target & (metrics["mask_seed"] == 1) & (metrics["method"] == "B5"), "nmse"] = 3.0
    metrics.loc[target & (metrics["mask_seed"] == 0) & (metrics["method"] == "P"), "nmse"] = 0.5
    metrics.loc[target & (metrics["mask_seed"] == 1) & (metrics["method"] == "P"), "nmse"] = 2.5

    crossed = paired_volume_training_seed_log_ratios(
        metrics,
        method="P",
        reference="B5",
        conditions=("C1",),
        expected_mask_seeds=(0, 1),
        expected_training_seeds=(11, 22, 33),
    )
    assert crossed.loc[("volume-000", 11)] == pytest.approx(np.log(1.5 / 2.0))
    # This differs from averaging the two mask-level log ratios.
    assert crossed.loc[("volume-000", 11)] != pytest.approx(
        (np.log(0.5 / 1.0) + np.log(2.5 / 3.0)) / 2
    )


def test_conditions_are_equal_weight_and_crossed_cells_are_preserved() -> None:
    crossed = paired_volume_training_seed_log_ratios(
        _metrics(), method="P", reference="B5", conditions=("C1", "C2", "C3")
    )
    per_volume = paired_volume_log_ratios(
        _metrics(), method="P", reference="B5", conditions=("C1", "C2", "C3")
    )

    assert crossed.shape == (12 * 3,)
    assert crossed.index.names == ["volume_id", "training_seed"]
    np.testing.assert_allclose(crossed.to_numpy(), np.log(0.90), atol=1e-12)
    assert per_volume.shape == (12,)
    np.testing.assert_allclose(per_volume.to_numpy(), np.log(0.90), atol=1e-12)


def test_missing_one_side_or_both_sides_is_a_hard_error() -> None:
    metrics = _metrics(2)
    one_side = metrics.drop(
        metrics.index[
            (metrics["volume_id"] == "volume-000")
            & (metrics["condition_id"] == "C1")
            & (metrics["mask_seed"] == 0)
            & (metrics["training_seed"] == 11)
            & (metrics["method"] == "P")
        ][0]
    )
    with pytest.raises(ValueError, match="incomplete method/mask grid"):
        paired_volume_training_seed_log_ratios(
            one_side, method="P", reference="B5", conditions=("C1",)
        )

    both_missing = metrics[
        ~(
            (metrics["volume_id"] == "volume-000")
            & (metrics["condition_id"] == "C1")
            & (metrics["mask_seed"] == 0)
            & (metrics["training_seed"] == 11)
            & metrics["method"].isin(("P", "B5"))
        )
    ]
    with pytest.raises(ValueError, match="including cells where both sides are absent"):
        paired_volume_training_seed_log_ratios(
            both_missing,
            method="P",
            reference="B5",
            conditions=("C1",),
            expected_mask_seeds=(0, 1),
            expected_training_seeds=(11, 22, 33),
            expected_volume_ids=("volume-000", "volume-001"),
        )


def test_volume_bootstrap_keeps_seed_estimates_fixed_and_reports_named_tail_statistics() -> None:
    metrics = _metrics()
    seed_ratios = {11: 0.85, 22: 0.90, 33: 0.95}
    for training_seed, ratio in seed_ratios.items():
        selector = (metrics["training_seed"] == training_seed) & (metrics["method"] == "P")
        # Reset P relative to B5 without depending on its old value.
        keys = ["volume_id", "condition_id", "mask_seed", "training_seed"]
        references = metrics[metrics["method"] == "B5"].set_index(keys)["nmse"]
        metrics.loc[selector, "nmse"] = (
            metrics.loc[selector, keys].apply(tuple, axis=1).map(references) * ratio
        )

    result = summarize_paired_nmse(
        metrics,
        method="P",
        reference="B5",
        conditions=("C1", "C2", "C3"),
        bootstrap_replicates=500,
        seed=9,
    )

    assert result.n_volumes == 12
    assert result.n_training_seeds == 3
    assert result.n_volume_training_seed_cells == 36
    assert set(result.per_training_seed_relative_nmse_change) == {"11", "22", "33"}
    assert result.per_training_seed_relative_nmse_change == pytest.approx(
        {"11": -0.15, "22": -0.10, "33": -0.05}
    )
    assert result.training_seed_estimate_range == pytest.approx((-0.15, -0.05))
    assert result.training_seed_estimate_sd == pytest.approx(0.05)
    assert result.bootstrap_scheme == FIXED_SEED_BOOTSTRAP_SCHEME
    assert result.training_seed_role == FIXED_SEED_ROLE
    assert result.inferential_population == FIXED_SEED_INFERENTIAL_POPULATION
    assert "fixed prespecified algorithmic" in result.training_seed_limitation
    assert "do not estimate a training-seed population" in result.training_seed_limitation
    # Every volume has the same seed-averaged contrast. A volume-only bootstrap must
    # therefore be degenerate even though the three fixed seed effects differ.
    assert result.ci_low == pytest.approx(result.relative_nmse_change)
    assert result.ci_high == pytest.approx(result.relative_nmse_change)
    assert result.fraction_volume_seed_cells_degradation_above_threshold == 0.0
    assert result.fraction_degradation_ci_low == 0.0
    assert result.fraction_degradation_ci_high == 0.0
    assert result.p90_volume_seed_relative_nmse_change == pytest.approx(-0.05)
    assert "negative_adaptation_rate" not in result.to_dict()
    assert "worst_decile_relative_change" not in result.to_dict()
    # Deprecated properties remain for downstream compatibility only.
    assert result.negative_adaptation_rate == 0.0
    assert result.worst_decile_relative_change == pytest.approx(-0.05)


def test_factorial_interaction_matches_prespecified_definition() -> None:
    interaction = factorial_interaction_log_ratios(_metrics(), conditions=("C1", "C2", "C3"))
    expected = np.log(0.90) - np.log(0.98)
    np.testing.assert_allclose(interaction.to_numpy(), expected, atol=1e-12)

    summary = summarize_factorial_interaction(
        _metrics(),
        conditions=("C1", "C2", "C3"),
        bootstrap_replicates=200,
        seed=4,
    )
    assert summary.mean_log_nmse_interaction == pytest.approx(expected)
    assert summary.interaction_ci_low == pytest.approx(expected)
    assert summary.interaction_ci_high == pytest.approx(expected)
    assert summary.multiplicative_interaction == pytest.approx(0.90 / 0.98)
    assert summary.bootstrap_scheme == FIXED_SEED_BOOTSTRAP_SCHEME
    assert summary.training_seed_role == FIXED_SEED_ROLE
    assert summary.inferential_population == FIXED_SEED_INFERENTIAL_POPULATION


def test_improvement_and_no_harm_rules_are_distinct_and_explicit() -> None:
    result = summarize_paired_nmse(
        _metrics(),
        method="P",
        reference="B5",
        conditions=("C1", "C2", "C3"),
        bootstrap_replicates=200,
        seed=3,
    )
    improvement = evaluate_minimum_improvement_gate(result, minimum_improvement=0.03)
    no_harm = evaluate_no_harm_gate(result, maximum_nmse_ratio=1.02)

    assert improvement["protocol_default_rule"] == "point_at_least_minimum_and_ci_excludes_zero"
    assert improvement["protocol_default_status"] == "pass"
    assert improvement["entire_ci_exceeds_minimum"] == "pass"
    assert no_harm["decision_rule"] == ("upper_confidence_bound_nmse_ratio <= maximum_nmse_ratio")
    assert no_harm["status"] == "pass"


def test_validation_rejects_slice_split_seed_duplicates_and_bad_nmse() -> None:
    metrics = _metrics(2)
    with pytest.raises(ValueError, match="slice-level"):
        validate_metric_rows(metrics.assign(slice_id=3))
    with pytest.raises(ValueError, match="split_seed must not be supplied"):
        validate_metric_rows(metrics.assign(split_seed=9))
    with pytest.raises(ValueError, match="duplicate"):
        validate_metric_rows(pd.concat((metrics, metrics.iloc[[0]]), ignore_index=True))
    bad_nmse = metrics.copy()
    bad_nmse.loc[0, "nmse"] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        validate_metric_rows(bad_nmse)


def test_holm_adjustment_is_monotone_in_sorted_order() -> None:
    adjusted = holm_adjust({"primary_1": 0.01, "primary_2": 0.04, "exploratory": 0.03})
    assert adjusted == pytest.approx({"primary_1": 0.03, "primary_2": 0.06, "exploratory": 0.06})


def test_sign_flip_is_exact_for_small_samples_and_reproducible_for_large() -> None:
    assert paired_sign_flip_pvalue(np.full(6, -0.2)) == pytest.approx(2 / 64)
    values = np.linspace(-0.2, -0.01, 24)
    first = paired_sign_flip_pvalue(values, permutations=2_000, seed=17)
    second = paired_sign_flip_pvalue(values, permutations=2_000, seed=17)
    assert first == second
    assert 0.0 < first <= 1.0


def test_studentized_wild_bootstrap_is_reproducible_and_targets_volume_mean() -> None:
    values = np.linspace(-0.20, 0.04, 30)
    first = studentized_wild_bootstrap_pvalue(values, permutations=2_000, seed=51)
    second = studentized_wild_bootstrap_pvalue(values, permutations=2_000, seed=51)

    assert first == second
    assert 0.0 < first < 0.05
    assert studentized_wild_bootstrap_pvalue(
        np.zeros(6), permutations=100, seed=2
    ) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="at least three"):
        studentized_wild_bootstrap_pvalue([0.0, 0.1], permutations=100)


def test_v3_analysis_identity_is_explicit() -> None:
    assert ANALYSIS_VERSION == "3.0.0"
    assert "volume-only" in FIXED_SEED_BOOTSTRAP_SCHEME
    assert "conditional" in FIXED_SEED_INFERENTIAL_POPULATION


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
def test_holm_rejects_invalid_p_values(bad: float) -> None:
    with pytest.raises(ValueError, match="p-values"):
        holm_adjust({"a": bad})
