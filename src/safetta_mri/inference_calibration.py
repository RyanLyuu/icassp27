"""Fail-closed evidence builder for pre-seal inference calibration.

The six diagnostic scenario artifacts remain synthetic diagnostics. This module verifies their
byte bindings, schema, scenario coverage, Monte Carlo arithmetic, and prespecified Wilson gates;
it does not establish that the artifacts were honestly generated or that their synthetic data-
generating models represent real MRI data.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist

from safetta_mri.provenance import (
    canonical_config_hash,
    hash_artifact,
    load_config_file,
)
from safetta_mri.statistics import (
    ANALYSIS_VERSION,
    FIXED_SEED_BOOTSTRAP_SCHEME,
    FIXED_SEED_INFERENTIAL_POPULATION,
)

__all__ = [
    "build_inference_calibration_manifest",
    "validate_inference_calibration_manifest",
    "wilson_interval",
]

GENERATORS = ("gaussian", "student_t3", "centered_lognormal")
SEED_TARGETS = ("fixed_conditional", "random_superpopulation_stress")
FAMILY = ("P_vs_B5", "P_vs_B4", "factorial_interaction")
SCENARIO_KEYS = tuple((generator, target) for generator in GENERATORS for target in SEED_TARGETS)
P_VALUE_METHOD = "studentized_wild_bootstrap"
SOFTWARE_SCOPE = "integrity_wilson_recomputation_and_policy_binding_not_simulation_authenticity"
RANDOM_LIMITATION = "does not support inference to a training-seed population"
_HASH = re.compile(r"[0-9a-f]{64}")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_UNRESOLVED = {"missing", "pending", "required", "todo", "unresolved"}

_POLICY_FIELDS = {
    "script",
    "acceptance_artifact",
    "required_generators",
    "required_targets",
    "volume_count",
    "training_seed_count",
    "exact_simulations_per_scenario",
    "exact_bootstrap_replicates_per_simulation",
    "exact_pvalue_replicates_per_simulation",
    "scenario_rng_seeds",
    "data_generating_scales",
    "diagnostic_families",
    "fixed_conditional_acceptance",
    "acceptance_requires_all_generators",
    "acceptance_requires_human_statistical_review",
    "seed_superpopulation_claim",
}
_THRESHOLDS = {
    "marginal_coverage_wilson_lower_minimum": 0.925,
    "raw_type_i_wilson_upper_maximum": 0.07,
    "holm_type_i_wilson_upper_maximum": 0.07,
    "family_wise_error_wilson_upper_maximum": 0.07,
    "compound_gate_false_pass_wilson_upper_maximum": 0.05,
    "c0_boundary_error_wilson_upper_maximum": 0.07,
}
_DIAGNOSTIC_FAMILIES = (
    "marginal_ci_coverage",
    "raw_type_i",
    "holm_type_i",
    "family_wise_error",
    "compound_gate_false_pass",
    "c0_boundary_error",
)
_REPLICATE_COUNTS = {
    "simulations": 2000,
    "bootstrap_replicates": 2000,
    "pvalue_replicates": 5000,
}
_DGP_SCALES = {
    "volume_effect_sd": 0.03,
    "seed_effect_sd": 0.03,
    "volume_seed_effect_sd": 0.02,
}
_SCENARIO_RNG_SEEDS = {
    "gaussian": {
        "fixed_conditional": 420101,
        "random_superpopulation_stress": 420102,
    },
    "student_t3": {
        "fixed_conditional": 420201,
        "random_superpopulation_stress": 420202,
    },
    "centered_lognormal": {
        "fixed_conditional": 420301,
        "random_superpopulation_stress": 420302,
    },
}
_SCENARIO_FIELDS = {
    "schema_version",
    "analysis_version",
    "calibration_status",
    "formal_validation_permitted",
    "config",
    "inferential_target",
    "bootstrap_scheme",
    "factorial_data_generating_model",
    "rates",
    "limitations",
}
_SCENARIO_CONFIG_FIELDS = {
    "simulations",
    "volumes",
    "training_seeds",
    "bootstrap_replicates",
    "permutations",
    "confidence_level",
    "family_wise_alpha",
    "volume_effect_sd",
    "seed_effect_sd",
    "volume_seed_effect_sd",
    "distribution",
    "seed_target",
    "pvalue_method",
    "rng_seed",
}
_RATE_FIELDS = {
    "events",
    "trials",
    "estimate",
    "monte_carlo_confidence_level",
    "monte_carlo_ci_low",
    "monte_carlo_ci_high",
}


def _exact_mapping(value: object, *, fields: set[str], label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    missing = sorted(fields - set(value))
    extra = sorted(set(value) - fields)
    if missing or extra:
        raise ValueError(
            f"{label} fields do not match exactly; missing={missing}, unsupported={extra}"
        )
    return value


def _identifier(value: object, *, field: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"{field} must be a path-free identifier")
    return value


def _sha256(value: object, *, field: str) -> str:
    if not isinstance(value, str) or _HASH.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _utc(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be an ISO-8601 UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 UTC timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError(f"{field} must use UTC")
    return parsed.astimezone(UTC).isoformat(timespec="microseconds")


def _integer(value: object, *, field: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{field} must be at least {minimum}")
    return value


def _number(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def wilson_interval(
    events: int, trials: int, *, confidence_level: float = 0.95
) -> tuple[float, float]:
    """Return the two-sided Wilson interval used by the diagnostic generator."""

    events = _integer(events, field="events", minimum=0)
    trials = _integer(trials, field="trials", minimum=1)
    if events > trials:
        raise ValueError("events must not exceed trials")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")
    z = NormalDist().inv_cdf(0.5 + confidence_level / 2.0)
    estimate = events / trials
    denominator = 1.0 + z**2 / trials
    center = (estimate + z**2 / (2.0 * trials)) / denominator
    half_width = (
        z * math.sqrt(estimate * (1.0 - estimate) / trials + z**2 / (4.0 * trials**2))
    ) / denominator
    low = min(estimate, max(0.0, center - half_width))
    high = max(estimate, min(1.0, center + half_width))
    return float(low), float(high)


def _resolved_relative_path(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field} must be a trimmed non-empty relative path")
    tokens = set(filter(None, re.split(r"[^a-z0-9]+", value.lower())))
    if tokens & _UNRESOLVED:
        raise ValueError(f"{field} is unresolved")
    path = Path(value)
    if path.is_absolute() or re.match(r"(?i)^[a-z]:[\\/]", value):
        raise ValueError(f"{field} must be relative")
    if ".." in path.parts:
        raise ValueError(f"{field} must remain within the project")
    return path.as_posix()


def _calibration_policy(protocol: Mapping[str, object]) -> dict[str, object]:
    confirmatory = protocol.get("confirmatory_analysis")
    if not isinstance(confirmatory, Mapping):
        raise ValueError("protocol confirmatory_analysis must be a mapping")
    if confirmatory.get("pvalue_method") != P_VALUE_METHOD:
        raise ValueError("protocol pvalue_method must be studentized_wild_bootstrap")
    calibration = _exact_mapping(
        confirmatory.get("calibration"), fields=_POLICY_FIELDS, label="calibration policy"
    )
    if calibration.get("script") != "scripts/simulate_inference_calibration.py":
        raise ValueError("calibration policy script does not name the locked generator")
    acceptance_artifact = _resolved_relative_path(
        calibration.get("acceptance_artifact"),
        field="confirmatory_analysis.calibration.acceptance_artifact",
    )
    if calibration.get("required_generators") != list(GENERATORS):
        raise ValueError("calibration required_generators must equal the locked three generators")
    if calibration.get("required_targets") != list(SEED_TARGETS):
        raise ValueError("calibration required_targets must equal the locked two targets")
    if calibration.get("volume_count") != "exact_unique_volume_count_from_expected_design":
        raise ValueError("calibration volume_count policy is not exact expected-design volumes")
    training_seeds = _integer(
        calibration.get("training_seed_count"), field="calibration training_seed_count"
    )
    if training_seeds != 3:
        raise ValueError("calibration training_seed_count must equal 3")
    randomness = protocol.get("randomness")
    if not isinstance(randomness, Mapping):
        raise ValueError("protocol randomness must be a mapping")
    raw_training_seeds = randomness.get("training_seeds")
    if not isinstance(raw_training_seeds, list):
        raise ValueError("protocol randomness.training_seeds must be a list")
    locked_training_seeds = tuple(
        _integer(value, field="protocol randomness.training_seed") for value in raw_training_seeds
    )
    if len(locked_training_seeds) != 3 or len(set(locked_training_seeds)) != 3:
        raise ValueError("protocol must lock exactly three unique training seeds")
    replicate_counts = {
        "simulations": _integer(
            calibration.get("exact_simulations_per_scenario"),
            field="exact_simulations_per_scenario",
        ),
        "bootstrap_replicates": _integer(
            calibration.get("exact_bootstrap_replicates_per_simulation"),
            field="exact_bootstrap_replicates_per_simulation",
        ),
        "pvalue_replicates": _integer(
            calibration.get("exact_pvalue_replicates_per_simulation"),
            field="exact_pvalue_replicates_per_simulation",
        ),
    }
    if replicate_counts != _REPLICATE_COUNTS:
        raise ValueError("calibration replicate counts differ from the prespecified exact counts")
    raw_rng_seeds = _exact_mapping(
        calibration.get("scenario_rng_seeds"),
        fields=set(GENERATORS),
        label="calibration scenario_rng_seeds",
    )
    scenario_rng_seeds: dict[str, dict[str, int]] = {}
    for generator in GENERATORS:
        target_seeds = _exact_mapping(
            raw_rng_seeds.get(generator),
            fields=set(SEED_TARGETS),
            label=f"calibration scenario_rng_seeds.{generator}",
        )
        scenario_rng_seeds[generator] = {
            target: _integer(
                target_seeds.get(target),
                field=f"calibration scenario_rng_seeds.{generator}.{target}",
                minimum=0,
            )
            for target in SEED_TARGETS
        }
    if scenario_rng_seeds != _SCENARIO_RNG_SEEDS:
        raise ValueError("calibration scenario RNG seeds differ from the prespecified values")
    raw_scales = _exact_mapping(
        calibration.get("data_generating_scales"),
        fields=set(_DGP_SCALES),
        label="calibration data_generating_scales",
    )
    data_generating_scales = {
        field: _number(raw_scales.get(field), field=f"calibration data_generating_scales.{field}")
        for field in _DGP_SCALES
    }
    if data_generating_scales != _DGP_SCALES:
        raise ValueError("calibration data-generating scales differ from prespecified values")
    if calibration.get("diagnostic_families") != list(_DIAGNOSTIC_FAMILIES):
        raise ValueError("calibration diagnostic_families drift from the locked policy")
    thresholds = _exact_mapping(
        calibration.get("fixed_conditional_acceptance"),
        fields=set(_THRESHOLDS),
        label="fixed_conditional_acceptance",
    )
    normalized_thresholds = {
        key: _number(thresholds.get(key), field=f"fixed_conditional_acceptance.{key}")
        for key in _THRESHOLDS
    }
    if normalized_thresholds != _THRESHOLDS:
        raise ValueError("calibration Wilson thresholds differ from the prespecified values")
    if calibration.get("acceptance_requires_all_generators") is not True:
        raise ValueError("calibration must require all fixed-conditional generators")
    if calibration.get("acceptance_requires_human_statistical_review") is not True:
        raise ValueError("calibration must require accountable human statistical review")
    if calibration.get("seed_superpopulation_claim") != "forbidden":
        raise ValueError("training-seed superpopulation claims must remain forbidden")
    seal_requirements = protocol.get("seal_requirements")
    if not isinstance(seal_requirements, Mapping):
        raise ValueError("protocol seal_requirements must be a mapping")
    role_path = _resolved_relative_path(
        seal_requirements.get("inference_calibration"),
        field="seal_requirements.inference_calibration",
    )
    if role_path != acceptance_artifact:
        raise ValueError(
            "calibration acceptance_artifact must equal seal_requirements.inference_calibration"
        )
    if protocol.get("status") != "sealed" or protocol.get("sealed_test_locked") is not True:
        raise ValueError(
            "inference calibration evidence requires status='sealed' and sealed_test_locked=true"
        )
    return {
        "acceptance_artifact": acceptance_artifact,
        "training_seed_count": training_seeds,
        "training_seeds": locked_training_seeds,
        "replicate_counts": replicate_counts,
        "scenario_rng_seeds": scenario_rng_seeds,
        "data_generating_scales": data_generating_scales,
        "thresholds": normalized_thresholds,
        "confidence_level": _number(
            confirmatory.get("confidence_level"), field="confirmatory confidence_level"
        ),
        "family_wise_alpha": _number(
            confirmatory.get("family_wise_alpha"), field="confirmatory family_wise_alpha"
        ),
    }


def _expected_design_counts(design: Mapping[str, object]) -> tuple[int, tuple[int, ...]]:
    if design.get("schema_version") != 3:
        raise ValueError("expected design must use schema_version 3")
    volume_ids = design.get("volume_ids")
    if not isinstance(volume_ids, list) or not volume_ids:
        raise ValueError("expected design volume_ids must be non-empty")
    normalized_volumes = [
        _identifier(value, field="expected design volume_id") for value in volume_ids
    ]
    if len(normalized_volumes) != len(set(normalized_volumes)):
        raise ValueError("expected design volume_ids must be unique")
    seeds = design.get("training_seeds")
    if not isinstance(seeds, list):
        raise ValueError("expected design training_seeds must be a list")
    normalized_seeds = tuple(
        _integer(value, field="expected design training_seed") for value in seeds
    )
    if len(normalized_seeds) != 3 or len(set(normalized_seeds)) != 3:
        raise ValueError("expected design must contain exactly three unique training seeds")
    cells = design.get("cells")
    if not isinstance(cells, list) or not cells:
        raise ValueError("expected design cells must be non-empty")
    cell_volumes: set[str] = set()
    for index, cell in enumerate(cells):
        if not isinstance(cell, Mapping):
            raise ValueError(f"expected design cell {index} must be a mapping")
        cell_volumes.add(_identifier(cell.get("volume_id"), field="expected design cell volume_id"))
    if cell_volumes != set(normalized_volumes):
        raise ValueError("expected design cells and declared unique volumes disagree")
    return len(normalized_volumes), normalized_seeds


def _rate_record(value: object, *, simulations: int, label: str) -> dict[str, object]:
    record = _exact_mapping(value, fields=_RATE_FIELDS, label=label)
    events = _integer(record.get("events"), field=f"{label}.events", minimum=0)
    trials = _integer(record.get("trials"), field=f"{label}.trials", minimum=1)
    if trials != simulations:
        raise ValueError(f"{label}.trials must equal configured simulations")
    if events > trials:
        raise ValueError(f"{label}.events must not exceed trials")
    estimate = _number(record.get("estimate"), field=f"{label}.estimate")
    confidence = _number(
        record.get("monte_carlo_confidence_level"),
        field=f"{label}.monte_carlo_confidence_level",
    )
    low = _number(record.get("monte_carlo_ci_low"), field=f"{label}.monte_carlo_ci_low")
    high = _number(record.get("monte_carlo_ci_high"), field=f"{label}.monte_carlo_ci_high")
    expected_estimate = events / trials
    expected_low, expected_high = wilson_interval(events, trials, confidence_level=confidence)
    if confidence != 0.95:
        raise ValueError(f"{label} Monte Carlo confidence level must equal 0.95")
    for actual, expected, field in (
        (estimate, expected_estimate, "estimate"),
        (low, expected_low, "monte_carlo_ci_low"),
        (high, expected_high, "monte_carlo_ci_high"),
    ):
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{label}.{field} does not equal Wilson recomputation")
    return {
        "events": events,
        "trials": trials,
        "estimate": estimate,
        "monte_carlo_confidence_level": confidence,
        "monte_carlo_ci_low": low,
        "monte_carlo_ci_high": high,
    }


def _scenario_payload(
    payload: Mapping[str, object],
    *,
    generator: str,
    target: str,
    volume_count: int,
    policy: Mapping[str, object],
) -> tuple[dict[str, object], tuple[object, ...]]:
    scenario_id = f"{generator}.{target}"
    value = _exact_mapping(payload, fields=_SCENARIO_FIELDS, label=f"scenario {scenario_id}")
    if value.get("schema_version") != "safetta-inference-calibration-v1":
        raise ValueError(f"scenario {scenario_id} schema_version is unsupported")
    if value.get("analysis_version") != ANALYSIS_VERSION:
        raise ValueError(f"scenario {scenario_id} analysis_version drifted")
    if (
        value.get("calibration_status") != "diagnostic_only_no_acceptance_decision"
        or value.get("formal_validation_permitted") is not False
    ):
        raise ValueError(f"scenario {scenario_id} must remain diagnostic-only")
    config = _exact_mapping(
        value.get("config"), fields=_SCENARIO_CONFIG_FIELDS, label=f"scenario {scenario_id}.config"
    )
    replicate_counts = policy["replicate_counts"]
    if not isinstance(replicate_counts, Mapping):  # pragma: no cover - internal policy invariant
        raise AssertionError("calibration replicate counts were not normalized")
    simulations = _integer(
        config.get("simulations"),
        field=f"scenario {scenario_id} simulations",
    )
    if simulations != replicate_counts["simulations"]:
        raise ValueError(f"scenario {scenario_id} simulations must equal the prespecified count")
    if _integer(config.get("volumes"), field=f"scenario {scenario_id} volumes") != volume_count:
        raise ValueError(f"scenario {scenario_id} volume count differs from expected design")
    if _integer(
        config.get("training_seeds"), field=f"scenario {scenario_id} training_seeds"
    ) != int(policy["training_seed_count"]):
        raise ValueError(f"scenario {scenario_id} training seed count must equal 3")
    bootstrap_replicates = _integer(
        config.get("bootstrap_replicates"),
        field=f"scenario {scenario_id} bootstrap_replicates",
    )
    if bootstrap_replicates != replicate_counts["bootstrap_replicates"]:
        raise ValueError(
            f"scenario {scenario_id} bootstrap_replicates must equal the prespecified count"
        )
    pvalue_replicates = _integer(
        config.get("permutations"),
        field=f"scenario {scenario_id} permutations",
    )
    if pvalue_replicates != replicate_counts["pvalue_replicates"]:
        raise ValueError(f"scenario {scenario_id} permutations must equal the prespecified count")
    if config.get("distribution") != generator or config.get("seed_target") != target:
        raise ValueError(f"scenario {scenario_id} generator/target identity drifted")
    if config.get("pvalue_method") != P_VALUE_METHOD:
        raise ValueError(f"scenario {scenario_id} pvalue_method drifted")
    if _number(config.get("confidence_level"), field=f"scenario {scenario_id} confidence") != float(
        policy["confidence_level"]
    ):
        raise ValueError(f"scenario {scenario_id} confidence level drifted")
    if _number(config.get("family_wise_alpha"), field=f"scenario {scenario_id} alpha") != float(
        policy["family_wise_alpha"]
    ):
        raise ValueError(f"scenario {scenario_id} family-wise alpha drifted")
    scales = policy["data_generating_scales"]
    if not isinstance(scales, Mapping):  # pragma: no cover - internal policy invariant
        raise AssertionError("calibration DGP scales were not normalized")
    for field in _DGP_SCALES:
        if _number(config.get(field), field=f"scenario {scenario_id} {field}") != scales[field]:
            raise ValueError(f"scenario {scenario_id} {field} differs from the protocol")
    rng_seeds = policy["scenario_rng_seeds"]
    if not isinstance(rng_seeds, Mapping):  # pragma: no cover - internal policy invariant
        raise AssertionError("calibration RNG seeds were not normalized")
    generator_rng = rng_seeds.get(generator)
    if not isinstance(generator_rng, Mapping):  # pragma: no cover - internal policy invariant
        raise AssertionError("calibration generator RNG seeds were not normalized")
    if (
        _integer(config.get("rng_seed"), field=f"scenario {scenario_id} rng_seed")
        != generator_rng[target]
    ):
        raise ValueError(f"scenario {scenario_id} rng_seed differs from the protocol")
    if value.get("inferential_target") != FIXED_SEED_INFERENTIAL_POPULATION:
        raise ValueError(f"scenario {scenario_id} inferential target drifted")
    if value.get("bootstrap_scheme") != FIXED_SEED_BOOTSTRAP_SCHEME:
        raise ValueError(f"scenario {scenario_id} bootstrap scheme drifted")
    expected_model = {
        "B3": "base",
        "B4": "base + adaptation",
        "B5": "base + conditioning",
        "P": "base + adaptation + conditioning + interaction",
        "global_null": "all component means equal zero",
    }
    if value.get("factorial_data_generating_model") != expected_model:
        raise ValueError(f"scenario {scenario_id} factorial data-generating model drifted")
    limitations = value.get("limitations")
    if (
        not isinstance(limitations, list)
        or not limitations
        or any(not isinstance(item, str) or not item.strip() for item in limitations)
    ):
        raise ValueError(f"scenario {scenario_id} limitations must be non-empty strings")
    if target == "random_superpopulation_stress" and not any(
        RANDOM_LIMITATION in item for item in limitations
    ):
        raise ValueError(
            f"scenario {scenario_id} lacks the mandatory no-seed-population-claim limitation"
        )

    rates = _exact_mapping(
        value.get("rates"),
        fields={
            "raw_type_i",
            "holm_type_i",
            "holm_fwer",
            "marginal_ci_coverage",
            "compound_gate_false_pass",
            "all_factorial_gates_false_pass",
            "c0_boundary_ci_coverage",
            "c0_boundary_false_no_harm",
        },
        label=f"scenario {scenario_id}.rates",
    )
    normalized_rates: dict[str, object] = {}
    for group in (
        "raw_type_i",
        "holm_type_i",
        "marginal_ci_coverage",
        "compound_gate_false_pass",
    ):
        records = _exact_mapping(
            rates.get(group), fields=set(FAMILY), label=f"scenario {scenario_id}.{group}"
        )
        normalized_rates[group] = {
            name: _rate_record(
                records.get(name), simulations=simulations, label=f"{scenario_id}.{group}.{name}"
            )
            for name in FAMILY
        }
    for field in (
        "holm_fwer",
        "all_factorial_gates_false_pass",
        "c0_boundary_ci_coverage",
        "c0_boundary_false_no_harm",
    ):
        normalized_rates[field] = _rate_record(
            rates.get(field), simulations=simulations, label=f"{scenario_id}.{field}"
        )
    normalized_payload = {
        **dict(value),
        "config": dict(config),
        "rates": normalized_rates,
        "limitations": list(limitations),
    }
    shared_signature = tuple(
        config[field]
        for field in (
            "simulations",
            "volumes",
            "training_seeds",
            "bootstrap_replicates",
            "permutations",
            "confidence_level",
            "family_wise_alpha",
            "volume_effect_sd",
            "seed_effect_sd",
            "volume_seed_effect_sd",
            "pvalue_method",
        )
    )
    return normalized_payload, shared_signature


def _fixed_checks(
    rates: Mapping[str, object], thresholds: Mapping[str, object]
) -> list[dict[str, object]]:
    checks: list[dict[str, object]] = []

    def add(check_id: str, observed: float, comparator: str, threshold_key: str) -> None:
        threshold = float(thresholds[threshold_key])
        passed = observed >= threshold if comparator == "at_least" else observed <= threshold
        checks.append(
            {
                "check_id": check_id,
                "observed_wilson_bound": observed,
                "comparator": comparator,
                "threshold": threshold,
                "passed": passed,
            }
        )

    for name in FAMILY:
        add(
            f"marginal_ci_coverage.{name}.lower",
            float(rates["marginal_ci_coverage"][name]["monte_carlo_ci_low"]),
            "at_least",
            "marginal_coverage_wilson_lower_minimum",
        )
        add(
            f"raw_type_i.{name}.upper",
            float(rates["raw_type_i"][name]["monte_carlo_ci_high"]),
            "at_most",
            "raw_type_i_wilson_upper_maximum",
        )
        add(
            f"holm_type_i.{name}.upper",
            float(rates["holm_type_i"][name]["monte_carlo_ci_high"]),
            "at_most",
            "holm_type_i_wilson_upper_maximum",
        )
        add(
            f"compound_gate_false_pass.{name}.upper",
            float(rates["compound_gate_false_pass"][name]["monte_carlo_ci_high"]),
            "at_most",
            "compound_gate_false_pass_wilson_upper_maximum",
        )
    add(
        "holm_fwer.upper",
        float(rates["holm_fwer"]["monte_carlo_ci_high"]),
        "at_most",
        "family_wise_error_wilson_upper_maximum",
    )
    add(
        "all_factorial_gates_false_pass.upper",
        float(rates["all_factorial_gates_false_pass"]["monte_carlo_ci_high"]),
        "at_most",
        "compound_gate_false_pass_wilson_upper_maximum",
    )
    add(
        "c0_boundary_ci_coverage.lower",
        float(rates["c0_boundary_ci_coverage"]["monte_carlo_ci_low"]),
        "at_least",
        "marginal_coverage_wilson_lower_minimum",
    )
    add(
        "c0_boundary_false_no_harm.upper",
        float(rates["c0_boundary_false_no_harm"]["monte_carlo_ci_high"]),
        "at_most",
        "c0_boundary_error_wilson_upper_maximum",
    )
    return checks


def _scenario_source_map(
    scenarios: Mapping[tuple[str, str], Mapping[str, object]] | None,
) -> Mapping[tuple[str, str], Mapping[str, object]]:
    if scenarios is None:
        return {}
    if set(scenarios) != set(SCENARIO_KEYS):
        missing = sorted(set(SCENARIO_KEYS) - set(scenarios))
        extra = sorted(set(scenarios) - set(SCENARIO_KEYS))
        raise ValueError(
            f"scenario artifacts must exactly cover six scenarios; missing={missing}, extra={extra}"
        )
    return scenarios


def validate_inference_calibration_manifest(
    manifest: Mapping[str, object],
    *,
    protocol_config: Mapping[str, object],
    protocol_config_sha256: str,
    expected_design: Mapping[str, object],
    expected_design_sha256: str,
    implementation_manifest_sha256: str,
    source_scenarios: Mapping[tuple[str, str], Mapping[str, object]] | None = None,
    source_scenario_sha256: Mapping[tuple[str, str], str] | None = None,
    require_accepted: bool = True,
) -> dict[str, object]:
    """Recompute and validate the complete six-scenario calibration seal artifact."""

    fields = {
        "schema_version",
        "purpose",
        "software_validation_scope",
        "decision",
        "rejection_reasons",
        "protocol_config_sha256",
        "expected_design_sha256",
        "implementation_manifest_sha256",
        "analysis_version",
        "volume_count",
        "training_seed_count",
        "pvalue_method",
        "replicate_counts",
        "scenario_rng_seeds",
        "data_generating_scales",
        "acceptance_thresholds",
        "accountable_statistician",
        "scenarios",
        "all_required_scenarios_present",
        "all_fixed_generators_pass",
        "seed_superpopulation_claim",
        "manifest_sha256",
    }
    value = _exact_mapping(manifest, fields=fields, label="inference calibration manifest")
    if (
        value.get("schema_version") != 1
        or value.get("purpose") != "inference_calibration_seal_evidence_v1"
    ):
        raise ValueError("inference calibration manifest schema/purpose is unsupported")
    if value.get("software_validation_scope") != SOFTWARE_SCOPE:
        raise ValueError("inference calibration software validation scope is invalid")
    policy = _calibration_policy(protocol_config)
    protocol_hash = _sha256(protocol_config_sha256, field="expected protocol_config_sha256")
    if canonical_config_hash(protocol_config) != protocol_hash:
        raise ValueError("protocol_config_sha256 does not match the supplied protocol semantics")
    bindings = {
        "protocol_config_sha256": protocol_hash,
        "expected_design_sha256": _sha256(
            expected_design_sha256, field="expected expected_design_sha256"
        ),
        "implementation_manifest_sha256": _sha256(
            implementation_manifest_sha256,
            field="expected implementation_manifest_sha256",
        ),
    }
    for field, expected in bindings.items():
        if _sha256(value.get(field), field=f"calibration {field}") != expected:
            raise ValueError(f"inference calibration binds a different {field}")
    volume_count, training_seeds = _expected_design_counts(expected_design)
    if training_seeds != policy["training_seeds"]:
        raise ValueError("expected design training_seeds differ from the protocol")
    if value.get("analysis_version") != ANALYSIS_VERSION:
        raise ValueError("inference calibration analysis_version drifted")
    if value.get("volume_count") != volume_count:
        raise ValueError("inference calibration volume count differs from expected design")
    if value.get("training_seed_count") != len(training_seeds):
        raise ValueError("inference calibration training seed count differs from expected design")
    if value.get("pvalue_method") != P_VALUE_METHOD:
        raise ValueError("inference calibration pvalue_method drifted")
    if value.get("replicate_counts") != policy["replicate_counts"]:
        raise ValueError("inference calibration exact replicate counts drifted")
    if value.get("scenario_rng_seeds") != policy["scenario_rng_seeds"]:
        raise ValueError("inference calibration scenario RNG seeds drifted")
    if value.get("data_generating_scales") != policy["data_generating_scales"]:
        raise ValueError("inference calibration data-generating scales drifted")
    if value.get("acceptance_thresholds") != policy["thresholds"]:
        raise ValueError("inference calibration acceptance thresholds drifted post hoc")
    reviewer = _exact_mapping(
        value.get("accountable_statistician"),
        fields={
            "reviewer_id",
            "reviewer_role",
            "reviewed_at_utc",
            "human_statistical_review_completed",
        },
        label="accountable_statistician",
    )
    _identifier(reviewer.get("reviewer_id"), field="accountable statistician reviewer_id")
    _identifier(reviewer.get("reviewer_role"), field="accountable statistician reviewer_role")
    normalized_reviewed = _utc(
        reviewer.get("reviewed_at_utc"), field="accountable statistician reviewed_at_utc"
    )
    if reviewer.get("reviewed_at_utc") != normalized_reviewed:
        raise ValueError("accountable statistician timestamp must use canonical UTC formatting")
    if not isinstance(reviewer.get("human_statistical_review_completed"), bool):
        raise ValueError("human_statistical_review_completed must be boolean")

    scenarios = value.get("scenarios")
    if not isinstance(scenarios, list) or len(scenarios) != len(SCENARIO_KEYS):
        raise ValueError("inference calibration must contain exactly six scenarios")
    source_map = _scenario_source_map(source_scenarios)
    if (source_scenarios is None) != (source_scenario_sha256 is None):
        raise ValueError("source_scenarios and source_scenario_sha256 must be supplied together")
    if source_scenario_sha256 is not None and set(source_scenario_sha256) != set(SCENARIO_KEYS):
        raise ValueError("source scenario SHA-256 mapping must exactly cover six scenarios")
    scenario_ids: set[str] = set()
    shared_signature: tuple[object, ...] | None = None
    fixed_pass: dict[str, bool] = {}
    normalized_scenarios: list[dict[str, object]] = []
    for index, raw in enumerate(scenarios):
        entry = _exact_mapping(
            raw,
            fields={
                "scenario_id",
                "generator",
                "seed_target",
                "artifact_sha256",
                "artifact_payload",
                "fixed_conditional_checks",
                "fixed_conditional_pass",
                "random_superpopulation_role",
            },
            label=f"calibration scenario entry {index}",
        )
        generator = entry.get("generator")
        target = entry.get("seed_target")
        if generator not in GENERATORS or target not in SEED_TARGETS:
            raise ValueError("calibration scenario generator/target is unsupported")
        key = (str(generator), str(target))
        scenario_id = f"{generator}.{target}"
        if entry.get("scenario_id") != scenario_id or scenario_id in scenario_ids:
            raise ValueError("calibration scenario IDs must be unique and deterministic")
        scenario_ids.add(scenario_id)
        artifact_hash = _sha256(
            entry.get("artifact_sha256"), field=f"scenario {scenario_id} artifact_sha256"
        )
        payload = entry.get("artifact_payload")
        if not isinstance(payload, Mapping):
            raise ValueError(f"scenario {scenario_id} artifact_payload must be a mapping")
        normalized_payload, signature = _scenario_payload(
            payload,
            generator=str(generator),
            target=str(target),
            volume_count=volume_count,
            policy=policy,
        )
        if shared_signature is None:
            shared_signature = signature
        elif signature != shared_signature:
            raise ValueError("calibration scenarios drift in non-scenario configuration")
        if source_scenarios is not None:
            if dict(source_map[key]) != dict(payload):
                raise ValueError(f"scenario {scenario_id} embedded payload differs from source")
            assert source_scenario_sha256 is not None
            if artifact_hash != _sha256(
                source_scenario_sha256[key], field=f"source scenario {scenario_id} SHA-256"
            ):
                raise ValueError(f"scenario {scenario_id} artifact hash differs from source bytes")
        checks = (
            _fixed_checks(normalized_payload["rates"], policy["thresholds"])
            if target == "fixed_conditional"
            else []
        )
        passed: bool | None = (
            all(bool(check["passed"]) for check in checks)
            if target == "fixed_conditional"
            else None
        )
        role = (
            "not_applicable"
            if target == "fixed_conditional"
            else "mandatory_stress_only_no_seed_population_claim"
        )
        if entry.get("fixed_conditional_checks") != checks:
            raise ValueError(f"scenario {scenario_id} Wilson checks were not recomputed exactly")
        if entry.get("fixed_conditional_pass") is not passed:
            raise ValueError(f"scenario {scenario_id} pass flag differs from recomputation")
        if entry.get("random_superpopulation_role") != role:
            raise ValueError(f"scenario {scenario_id} random-superpopulation role is invalid")
        if target == "fixed_conditional":
            fixed_pass[str(generator)] = bool(passed)
        normalized_scenarios.append(
            {
                "scenario_id": scenario_id,
                "generator": generator,
                "seed_target": target,
                "artifact_sha256": artifact_hash,
                "artifact_payload": normalized_payload,
                "fixed_conditional_checks": checks,
                "fixed_conditional_pass": passed,
                "random_superpopulation_role": role,
            }
        )
    normalized_scenarios.sort(key=lambda item: str(item["scenario_id"]))
    if scenarios != normalized_scenarios:
        raise ValueError("calibration scenarios must use canonical sorted order")
    if scenario_ids != {f"{generator}.{target}" for generator, target in SCENARIO_KEYS}:
        raise ValueError("calibration manifest does not cover the exact six scenarios")
    all_fixed_pass = set(fixed_pass) == set(GENERATORS) and all(fixed_pass.values())
    if value.get("all_required_scenarios_present") is not True:
        raise ValueError("all_required_scenarios_present must be derived true")
    if value.get("all_fixed_generators_pass") is not all_fixed_pass:
        raise ValueError("all_fixed_generators_pass differs from scenario recomputation")
    if value.get("seed_superpopulation_claim") != "forbidden":
        raise ValueError("training-seed superpopulation claim must remain forbidden")
    reasons = [
        f"fixed_conditional_threshold_failure:{generator}"
        for generator in GENERATORS
        if not fixed_pass.get(generator, False)
    ]
    if reviewer.get("human_statistical_review_completed") is not True:
        reasons.append("human_statistical_review_incomplete")
    decision = "accepted" if not reasons else "rejected"
    if value.get("rejection_reasons") != reasons:
        raise ValueError("inference calibration rejection_reasons differ from recomputation")
    if value.get("decision") != decision:
        raise ValueError("inference calibration decision differs from recomputation")
    digest = _sha256(value.get("manifest_sha256"), field="calibration manifest_sha256")
    digest_payload = dict(value)
    digest_payload.pop("manifest_sha256")
    if canonical_config_hash(digest_payload) != digest:
        raise ValueError("inference calibration internal canonical digest is invalid")
    if require_accepted and decision != "accepted":
        raise ValueError("formal sealing requires accepted inference calibration")
    return dict(value)


def build_inference_calibration_manifest(
    *,
    protocol_config_path: Path | str,
    expected_design_path: Path | str,
    implementation_manifest_path: Path | str,
    scenario_paths: Mapping[tuple[str, str], Path | str],
    accountable_statistician: Mapping[str, object],
    output_path: Path | str | None = None,
    project_root: Path | str | None = None,
) -> dict[str, object]:
    """Build a v1 manifest without accepting a caller-supplied scientific decision."""

    protocol = load_config_file(protocol_config_path)
    design = load_config_file(expected_design_path)
    if not isinstance(protocol, Mapping) or not isinstance(design, Mapping):
        raise ValueError("protocol and expected-design roots must be mappings")
    policy = _calibration_policy(protocol)
    if (output_path is None) != (project_root is None):
        raise ValueError("output_path and project_root must be supplied together")
    if output_path is not None and project_root is not None:
        root = Path(project_root).resolve(strict=True)
        output = Path(output_path).resolve(strict=False)
        try:
            relative_output = output.relative_to(root).as_posix()
        except ValueError as exc:
            raise ValueError("inference calibration output must be under project_root") from exc
        if relative_output != policy["acceptance_artifact"]:
            raise ValueError("CLI output path differs from the protocol calibration artifact path")
    if set(scenario_paths) != set(SCENARIO_KEYS):
        missing = sorted(set(SCENARIO_KEYS) - set(scenario_paths))
        extra = sorted(set(scenario_paths) - set(SCENARIO_KEYS))
        raise ValueError(
            f"scenario paths must exactly cover six scenarios; missing={missing}, extra={extra}"
        )
    scenario_payloads: dict[tuple[str, str], Mapping[str, object]] = {}
    scenario_hashes: dict[tuple[str, str], str] = {}
    entries: list[dict[str, object]] = []
    volume_count, _ = _expected_design_counts(design)
    for key in SCENARIO_KEYS:
        loaded = load_config_file(scenario_paths[key])
        if not isinstance(loaded, Mapping):
            raise ValueError(f"scenario {key} root must be a mapping")
        scenario_payloads[key] = loaded
        scenario_hashes[key] = hash_artifact(scenario_paths[key])
        payload, _ = _scenario_payload(
            loaded,
            generator=key[0],
            target=key[1],
            volume_count=volume_count,
            policy=policy,
        )
        checks = (
            _fixed_checks(payload["rates"], policy["thresholds"])
            if key[1] == "fixed_conditional"
            else []
        )
        entries.append(
            {
                "scenario_id": f"{key[0]}.{key[1]}",
                "generator": key[0],
                "seed_target": key[1],
                "artifact_sha256": scenario_hashes[key],
                "artifact_payload": payload,
                "fixed_conditional_checks": checks,
                "fixed_conditional_pass": (
                    all(bool(check["passed"]) for check in checks)
                    if key[1] == "fixed_conditional"
                    else None
                ),
                "random_superpopulation_role": (
                    "not_applicable"
                    if key[1] == "fixed_conditional"
                    else "mandatory_stress_only_no_seed_population_claim"
                ),
            }
        )
    entries.sort(key=lambda item: str(item["scenario_id"]))
    fixed_by_generator = {
        str(entry["generator"]): bool(entry["fixed_conditional_pass"])
        for entry in entries
        if entry["seed_target"] == "fixed_conditional"
    }
    reviewer_input = _exact_mapping(
        accountable_statistician,
        fields={
            "reviewer_id",
            "reviewer_role",
            "reviewed_at_utc",
            "human_statistical_review_completed",
        },
        label="accountable_statistician",
    )
    reviewer = {
        "reviewer_id": _identifier(
            reviewer_input.get("reviewer_id"), field="accountable statistician reviewer_id"
        ),
        "reviewer_role": _identifier(
            reviewer_input.get("reviewer_role"), field="accountable statistician reviewer_role"
        ),
        "reviewed_at_utc": _utc(
            reviewer_input.get("reviewed_at_utc"),
            field="accountable statistician reviewed_at_utc",
        ),
        "human_statistical_review_completed": reviewer_input.get(
            "human_statistical_review_completed"
        ),
    }
    if not isinstance(reviewer["human_statistical_review_completed"], bool):
        raise ValueError("human_statistical_review_completed must be boolean")
    reviewer_complete = reviewer.get("human_statistical_review_completed") is True
    reasons = [
        f"fixed_conditional_threshold_failure:{generator}"
        for generator in GENERATORS
        if not fixed_by_generator.get(generator, False)
    ]
    if not reviewer_complete:
        reasons.append("human_statistical_review_incomplete")
    manifest: dict[str, object] = {
        "schema_version": 1,
        "purpose": "inference_calibration_seal_evidence_v1",
        "software_validation_scope": SOFTWARE_SCOPE,
        "decision": "accepted" if not reasons else "rejected",
        "rejection_reasons": reasons,
        "protocol_config_sha256": canonical_config_hash(protocol),
        "expected_design_sha256": hash_artifact(expected_design_path),
        "implementation_manifest_sha256": hash_artifact(implementation_manifest_path),
        "analysis_version": ANALYSIS_VERSION,
        "volume_count": volume_count,
        "training_seed_count": int(policy["training_seed_count"]),
        "pvalue_method": P_VALUE_METHOD,
        "replicate_counts": policy["replicate_counts"],
        "scenario_rng_seeds": policy["scenario_rng_seeds"],
        "data_generating_scales": policy["data_generating_scales"],
        "acceptance_thresholds": policy["thresholds"],
        "accountable_statistician": reviewer,
        "scenarios": entries,
        "all_required_scenarios_present": True,
        "all_fixed_generators_pass": all(fixed_by_generator.values()),
        "seed_superpopulation_claim": "forbidden",
    }
    manifest["manifest_sha256"] = canonical_config_hash(manifest)
    validate_inference_calibration_manifest(
        manifest,
        protocol_config=protocol,
        protocol_config_sha256=canonical_config_hash(protocol),
        expected_design=design,
        expected_design_sha256=hash_artifact(expected_design_path),
        implementation_manifest_sha256=hash_artifact(implementation_manifest_path),
        source_scenarios=scenario_payloads,
        source_scenario_sha256=scenario_hashes,
        require_accepted=False,
    )
    return manifest
