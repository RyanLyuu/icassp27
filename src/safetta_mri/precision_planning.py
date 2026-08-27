"""Prospective minimum-detectable-effect planning for the core paired estimands.

This module is intentionally a planning aid, not a post-hoc power calculator and
not a substitute for the prespecified bootstrap/wild-bootstrap analysis.  It uses
the exact noncentral-t power function for a paired standardized mean under a
conservative Bonferroni threshold for the three-test Holm family.  The result is
conditional on acquisition volumes behaving as independent analysis units.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from scipy.optimize import brentq
from scipy.stats import nct, t

__all__ = [
    "PrecisionPlan",
    "build_precision_plan",
    "paired_t_power",
    "standardized_paired_mde",
    "unique_volume_count_from_expected_design",
]


@dataclass(frozen=True)
class PrecisionPlan:
    volume_count: int
    familywise_alpha: float
    family_size: int
    planning_alpha: float
    target_power: float
    standardized_log_nmse_mde: float
    assumed_log_nmse_sd_scenarios: tuple[float, ...]
    relative_nmse_improvement_mde_scenarios: tuple[float, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "artifact_type": "safetta_mri_prospective_precision_plan_v1",
            "status": "planning_sensitivity_only",
            "analysis_unit": "acquisition_volume",
            "patient_disjointness": "unverified_without_authorized_grouping_key",
            "inferential_population": (
                "acquisition_volume_population_conditional_on_fixed_training_checkpoints"
            ),
            "method": "exact_noncentral_t_paired_standardized_mean",
            "planned_analysis_difference": (
                "final_inference_uses_volume_bootstrap_and_studentized_wild_bootstrap"
            ),
            "multiplicity_planning_rule": "bonferroni_worst_case_for_three_test_holm_family",
            "volume_count": self.volume_count,
            "familywise_alpha": self.familywise_alpha,
            "family_size": self.family_size,
            "planning_alpha": self.planning_alpha,
            "target_power": self.target_power,
            "standardized_log_nmse_mde": self.standardized_log_nmse_mde,
            "assumed_log_nmse_sd_scenarios": list(self.assumed_log_nmse_sd_scenarios),
            "relative_nmse_improvement_mde_scenarios": list(
                self.relative_nmse_improvement_mde_scenarios
            ),
            "observed_power_reported": False,
            "claim_limitations": [
                "planning approximation only; not a guarantee for the locked resampling test",
                "standardized MDE is conditional on acquisition-volume independence",
                "SD scenarios are prospective assumptions and are not observed test estimates",
                "no inference over a training-seed superpopulation is supported",
            ],
        }


def _probability(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result) or not 0.0 < result < 1.0:
        raise ValueError(f"{field} must be finite and strictly between zero and one")
    return result


def paired_t_power(*, standardized_effect: float, volume_count: int, alpha: float) -> float:
    """Return exact two-sided paired-t power under normal paired differences."""

    if isinstance(volume_count, bool) or not isinstance(volume_count, int) or volume_count < 2:
        raise ValueError("volume_count must be an integer of at least two")
    alpha = _probability(alpha, "alpha")
    if isinstance(standardized_effect, bool) or not isinstance(standardized_effect, (int, float)):
        raise TypeError("standardized_effect must be numeric")
    effect = abs(float(standardized_effect))
    if not math.isfinite(effect):
        raise ValueError("standardized_effect must be finite")
    degrees_freedom = volume_count - 1
    critical = float(t.ppf(1.0 - alpha / 2.0, degrees_freedom))
    noncentrality = effect * math.sqrt(volume_count)
    # The equivalent survival-function form is more stable than the far-left
    # noncentral-t CDF for large positive noncentrality in SciPy.
    lower = float(nct.sf(critical, degrees_freedom, -noncentrality))
    upper = float(nct.sf(critical, degrees_freedom, noncentrality))
    return lower + upper


def standardized_paired_mde(*, volume_count: int, alpha: float, target_power: float) -> float:
    """Solve the smallest positive standardized paired effect attaining target power."""

    target_power = _probability(target_power, "target_power")
    alpha = _probability(alpha, "alpha")
    if target_power <= alpha:
        raise ValueError("target_power must exceed alpha")

    def objective(effect: float) -> float:
        return (
            paired_t_power(
                standardized_effect=effect,
                volume_count=volume_count,
                alpha=alpha,
            )
            - target_power
        )

    upper = 1.0
    while objective(upper) < 0.0:
        upper *= 2.0
        if upper > 64.0:
            raise RuntimeError("unable to bracket standardized MDE")
    return float(brentq(objective, 0.0, upper, xtol=1.0e-12, rtol=1.0e-12))


def unique_volume_count_from_expected_design(expected_design: Mapping[str, object]) -> int:
    """Validate and count the immutable acquisition-volume IDs in a core design."""

    volume_ids = expected_design.get("volume_ids")
    cells = expected_design.get("cells")
    if not isinstance(volume_ids, Sequence) or isinstance(volume_ids, (str, bytes, bytearray)):
        raise ValueError("expected design volume_ids must be an array")
    if not isinstance(cells, Sequence) or isinstance(cells, (str, bytes, bytearray)):
        raise ValueError("expected design cells must be an array")
    normalized: list[str] = []
    for value in volume_ids:
        if not isinstance(value, str) or not value or "/" in value or "\\" in value:
            raise ValueError("expected design volume_ids must be path-free nonempty strings")
        normalized.append(value)
    if not normalized or len(normalized) != len(set(normalized)):
        raise ValueError("expected design volume_ids must be nonempty and unique")
    declared = set(normalized)
    observed: set[str] = set()
    for cell in cells:
        if not isinstance(cell, Mapping):
            raise ValueError("expected design cells must be mappings")
        volume_id = cell.get("volume_id")
        if not isinstance(volume_id, str) or volume_id not in declared:
            raise ValueError("expected design cell volume_id is not declared")
        observed.add(volume_id)
    if observed != declared:
        raise ValueError("expected design cells do not cover every declared volume")
    return len(declared)


def build_precision_plan(
    *,
    volume_count: int,
    familywise_alpha: float = 0.05,
    family_size: int = 3,
    target_power: float = 0.90,
    assumed_log_nmse_sds: Sequence[float] = (),
) -> PrecisionPlan:
    """Build a transparent MDE sensitivity plan without using observed outcomes."""

    familywise_alpha = _probability(familywise_alpha, "familywise_alpha")
    target_power = _probability(target_power, "target_power")
    if isinstance(family_size, bool) or not isinstance(family_size, int) or family_size != 3:
        raise ValueError("family_size must equal the prespecified three-test Holm family")
    planning_alpha = familywise_alpha / family_size
    mde = standardized_paired_mde(
        volume_count=volume_count,
        alpha=planning_alpha,
        target_power=target_power,
    )
    sd_values: list[float] = []
    relative_values: list[float] = []
    for value in assumed_log_nmse_sds:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("assumed log-NMSE SD values must be numeric")
        sd = float(value)
        if not math.isfinite(sd) or sd <= 0.0:
            raise ValueError("assumed log-NMSE SD values must be finite and positive")
        sd_values.append(sd)
        relative_values.append(1.0 - math.exp(-mde * sd))
    return PrecisionPlan(
        volume_count=volume_count,
        familywise_alpha=familywise_alpha,
        family_size=family_size,
        planning_alpha=planning_alpha,
        target_power=target_power,
        standardized_log_nmse_mde=mde,
        assumed_log_nmse_sd_scenarios=tuple(sd_values),
        relative_nmse_improvement_mde_scenarios=tuple(relative_values),
    )
