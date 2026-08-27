"""Run a diagnostic synthetic calibration of the fixed-seed v3 inference core.

This command never certifies the analysis. It reports Monte Carlo estimates and Wilson
intervals for a prespecified synthetic data-generating model so that type-I error, Holm
FWER, marginal interval coverage, and the C0 boundary rule can be inspected before the
real protocol is sealed.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Literal

import numpy as np

from safetta_mri.statistics import (
    ANALYSIS_VERSION,
    FIXED_SEED_BOOTSTRAP_SCHEME,
    FIXED_SEED_INFERENTIAL_POPULATION,
    _fixed_seed_volume_bootstrap,
    holm_adjust,
    paired_sign_flip_pvalue,
    studentized_wild_bootstrap_pvalue,
)

FAMILY = ("P_vs_B5", "P_vs_B4", "factorial_interaction")
Distribution = Literal["gaussian", "student_t3", "centered_lognormal"]
SeedTarget = Literal["fixed_conditional", "random_superpopulation_stress"]
PValueMethod = Literal["studentized_wild_bootstrap", "raw_sign_flip_sensitivity"]


@dataclass(frozen=True, slots=True)
class CalibrationConfig:
    """Inputs for one reproducible diagnostic calibration run."""

    simulations: int = 500
    volumes: int = 40
    training_seeds: int = 3
    bootstrap_replicates: int = 1_000
    permutations: int = 2_000
    confidence_level: float = 0.95
    family_wise_alpha: float = 0.05
    volume_effect_sd: float = 0.03
    seed_effect_sd: float = 0.03
    volume_seed_effect_sd: float = 0.02
    distribution: Distribution = "gaussian"
    seed_target: SeedTarget = "fixed_conditional"
    pvalue_method: PValueMethod = "studentized_wild_bootstrap"
    rng_seed: int = 20270818

    def validate(self) -> None:
        """Reject configurations that cannot exercise the inferential procedures."""

        for field, value, minimum in (
            ("simulations", self.simulations, 20),
            ("volumes", self.volumes, 3),
            ("training_seeds", self.training_seeds, 2),
            ("bootstrap_replicates", self.bootstrap_replicates, 100),
            ("permutations", self.permutations, 100),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{field} must be an integer of at least {minimum}")
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must lie strictly between zero and one")
        if not 0.0 < self.family_wise_alpha < 1.0:
            raise ValueError("family_wise_alpha must lie strictly between zero and one")
        for field, value in (
            ("volume_effect_sd", self.volume_effect_sd),
            ("seed_effect_sd", self.seed_effect_sd),
            ("volume_seed_effect_sd", self.volume_seed_effect_sd),
        ):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{field} must be finite and nonnegative")
        if self.distribution not in ("gaussian", "student_t3", "centered_lognormal"):
            raise ValueError("unsupported distribution")
        if self.seed_target not in ("fixed_conditional", "random_superpopulation_stress"):
            raise ValueError("unsupported seed_target")
        if self.pvalue_method not in (
            "studentized_wild_bootstrap",
            "raw_sign_flip_sensitivity",
        ):
            raise ValueError("unsupported pvalue_method")
        if isinstance(self.rng_seed, bool) or not isinstance(self.rng_seed, int):
            raise ValueError("rng_seed must be an integer")


def wilson_interval(
    events: int, trials: int, *, confidence_level: float = 0.95
) -> tuple[float, float]:
    """Return a Wilson score interval for a Monte Carlo event probability."""

    if isinstance(events, bool) or isinstance(trials, bool):
        raise ValueError("events and trials must be integers")
    if not isinstance(events, int) or not isinstance(trials, int) or not 0 <= events <= trials:
        raise ValueError("events and trials must be integers satisfying 0 <= events <= trials")
    if trials == 0:
        raise ValueError("trials must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")
    z = NormalDist().inv_cdf(0.5 + confidence_level / 2.0)
    estimate = events / trials
    denominator = 1.0 + z**2 / trials
    center = (estimate + z**2 / (2.0 * trials)) / denominator
    half_width = (
        z * np.sqrt(estimate * (1.0 - estimate) / trials + z**2 / (4.0 * trials**2)) / denominator
    )
    low = min(estimate, max(0.0, float(center - half_width)))
    high = max(estimate, min(1.0, float(center + half_width)))
    return low, high


def _rate_record(events: int, trials: int) -> dict[str, float | int]:
    low, high = wilson_interval(events, trials)
    return {
        "events": events,
        "trials": trials,
        "estimate": events / trials,
        "monte_carlo_confidence_level": 0.95,
        "monte_carlo_ci_low": low,
        "monte_carlo_ci_high": high,
    }


def _standard_draw(
    rng: np.random.Generator, shape: tuple[int, ...], distribution: Distribution
) -> np.ndarray:
    if distribution == "gaussian":
        return rng.normal(size=shape)
    if distribution == "student_t3":
        # Student-t(3) has variance 3; divide by sqrt(3) to make variance one.
        return rng.standard_t(df=3, size=shape) / np.sqrt(3.0)
    log_sd = 0.5
    raw = np.exp(rng.normal(0.0, log_sd, size=shape))
    mean = np.exp(log_sd**2 / 2.0)
    variance = (np.exp(log_sd**2) - 1.0) * np.exp(log_sd**2)
    return (raw - mean) / np.sqrt(variance)


def _effect_matrix(
    rng: np.random.Generator,
    config: CalibrationConfig,
    *,
    mean: float = 0.0,
) -> np.ndarray:
    volume = config.volume_effect_sd * _standard_draw(rng, (config.volumes, 1), config.distribution)
    seed = config.seed_effect_sd * _standard_draw(
        rng, (1, config.training_seeds), config.distribution
    )
    if config.seed_target == "fixed_conditional":
        # The inferential target is the mean over these fixed named checkpoints, so their
        # descriptive offsets are centered without treating them as sampled clusters.
        seed = seed - seed.mean(axis=1, keepdims=True)
    volume_seed = config.volume_seed_effect_sd * _standard_draw(
        rng, (config.volumes, config.training_seeds), config.distribution
    )
    return mean + volume + seed + volume_seed


def _factorial_null_contrasts(
    rng: np.random.Generator, config: CalibrationConfig
) -> dict[str, np.ndarray]:
    adaptation = _effect_matrix(rng, config)
    conditioning = _effect_matrix(rng, config)
    interaction = _effect_matrix(rng, config)
    b3 = np.zeros_like(adaptation)
    b4 = b3 + adaptation
    b5 = b3 + conditioning
    proposed = b3 + adaptation + conditioning + interaction
    return {
        "P_vs_B5": proposed - b5,
        "P_vs_B4": proposed - b4,
        "factorial_interaction": (proposed - b5) - (b4 - b3),
    }


def _derived_rng_seed(base: int, simulation: int, stream: int) -> int:
    state = np.random.SeedSequence([base, simulation, stream]).generate_state(1, dtype=np.uint32)
    return int(state[0])


def _mean_ci(matrix: np.ndarray, config: CalibrationConfig, *, seed: int) -> tuple[float, float]:
    result = _fixed_seed_volume_bootstrap(
        matrix,
        bootstrap_replicates=config.bootstrap_replicates,
        confidence_level=config.confidence_level,
        degradation_threshold=0.0,
        seed=seed,
    )["mean_log_ci"]
    return float(result[0]), float(result[1])


def _pvalue(values: np.ndarray, config: CalibrationConfig, *, seed: int) -> float:
    if config.pvalue_method == "studentized_wild_bootstrap":
        return studentized_wild_bootstrap_pvalue(
            values, permutations=config.permutations, seed=seed
        )
    return paired_sign_flip_pvalue(values, permutations=config.permutations, seed=seed)


def run_calibration(config: CalibrationConfig) -> dict[str, object]:
    """Execute the diagnostic calibration without making a pass/fail determination."""

    config.validate()
    rng = np.random.default_rng(config.rng_seed)
    raw_rejections = dict.fromkeys(FAMILY, 0)
    holm_rejections = dict.fromkeys(FAMILY, 0)
    coverage = dict.fromkeys(FAMILY, 0)
    gate_false_passes = dict.fromkeys(FAMILY, 0)
    fwer_events = 0
    all_factorial_gates_false_pass = 0
    c0_boundary_coverage = 0
    c0_false_no_harm = 0
    c0_margin_log_ratio = float(np.log(1.02))

    for simulation in range(config.simulations):
        contrasts = _factorial_null_contrasts(rng, config)
        raw_p: dict[str, float] = {}
        intervals: dict[str, tuple[float, float]] = {}
        means: dict[str, float] = {}
        for stream, name in enumerate(FAMILY):
            matrix = contrasts[name]
            volume_values = matrix.mean(axis=1)
            means[name] = float(volume_values.mean())
            raw_p[name] = _pvalue(
                volume_values,
                config,
                seed=_derived_rng_seed(config.rng_seed, simulation, 10 + stream),
            )
            intervals[name] = _mean_ci(
                matrix,
                config,
                seed=_derived_rng_seed(config.rng_seed, simulation, 20 + stream),
            )
            raw_rejections[name] += int(raw_p[name] < config.family_wise_alpha)
            low, high = intervals[name]
            coverage[name] += int(low <= 0.0 <= high)

        adjusted = holm_adjust(raw_p)
        for name in FAMILY:
            holm_rejections[name] += int(adjusted[name] < config.family_wise_alpha)
        fwer_events += int(any(adjusted[name] < config.family_wise_alpha for name in FAMILY))

        p_b5_gate = (
            1.0 - np.exp(means["P_vs_B5"]) >= 0.03
            and intervals["P_vs_B5"][1] < 0.0
            and adjusted["P_vs_B5"] < config.family_wise_alpha
        )
        p_b4_gate = (
            means["P_vs_B4"] < 0.0
            and intervals["P_vs_B4"][1] < 0.0
            and adjusted["P_vs_B4"] < config.family_wise_alpha
        )
        interaction_gate = (
            means["factorial_interaction"] < 0.0
            and intervals["factorial_interaction"][1] < 0.0
            and adjusted["factorial_interaction"] < config.family_wise_alpha
        )
        for name, passed in (
            ("P_vs_B5", p_b5_gate),
            ("P_vs_B4", p_b4_gate),
            ("factorial_interaction", interaction_gate),
        ):
            gate_false_passes[name] += int(passed)
        all_factorial_gates_false_pass += int(p_b5_gate and p_b4_gate and interaction_gate)

        c0 = _effect_matrix(rng, config, mean=c0_margin_log_ratio)
        c0_low, c0_high = _mean_ci(
            c0,
            config,
            seed=_derived_rng_seed(config.rng_seed, simulation, 30),
        )
        c0_boundary_coverage += int(c0_low <= c0_margin_log_ratio <= c0_high)
        c0_false_no_harm += int(c0_high <= c0_margin_log_ratio)

    return {
        "schema_version": "safetta-inference-calibration-v1",
        "analysis_version": ANALYSIS_VERSION,
        "calibration_status": "diagnostic_only_no_acceptance_decision",
        "formal_validation_permitted": False,
        "config": asdict(config),
        "inferential_target": FIXED_SEED_INFERENTIAL_POPULATION,
        "bootstrap_scheme": FIXED_SEED_BOOTSTRAP_SCHEME,
        "factorial_data_generating_model": {
            "B3": "base",
            "B4": "base + adaptation",
            "B5": "base + conditioning",
            "P": "base + adaptation + conditioning + interaction",
            "global_null": "all component means equal zero",
        },
        "rates": {
            "raw_type_i": {
                name: _rate_record(raw_rejections[name], config.simulations) for name in FAMILY
            },
            "holm_type_i": {
                name: _rate_record(holm_rejections[name], config.simulations) for name in FAMILY
            },
            "holm_fwer": _rate_record(fwer_events, config.simulations),
            "marginal_ci_coverage": {
                name: _rate_record(coverage[name], config.simulations) for name in FAMILY
            },
            "compound_gate_false_pass": {
                name: _rate_record(gate_false_passes[name], config.simulations) for name in FAMILY
            },
            "all_factorial_gates_false_pass": _rate_record(
                all_factorial_gates_false_pass, config.simulations
            ),
            "c0_boundary_ci_coverage": _rate_record(c0_boundary_coverage, config.simulations),
            "c0_boundary_false_no_harm": _rate_record(c0_false_no_harm, config.simulations),
        },
        "limitations": [
            "No rate in this diagnostic output constitutes a formal calibration pass.",
            "Monte Carlo conclusions are conditional on the configured synthetic distribution and variance components.",
            "The fixed_conditional target centers seed offsets and does not support inference to a training-seed population.",
            "The central percentile confidence interval and p-value procedure require separate pre-seal acceptance criteria.",
        ],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=int, default=500)
    parser.add_argument("--volumes", type=int, default=40)
    parser.add_argument("--training-seeds", type=int, default=3)
    parser.add_argument("--bootstrap-replicates", type=int, default=1_000)
    parser.add_argument("--permutations", type=int, default=2_000)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--family-wise-alpha", type=float, default=0.05)
    parser.add_argument("--volume-effect-sd", type=float, default=0.03)
    parser.add_argument("--seed-effect-sd", type=float, default=0.03)
    parser.add_argument("--volume-seed-effect-sd", type=float, default=0.02)
    parser.add_argument(
        "--distribution",
        choices=("gaussian", "student_t3", "centered_lognormal"),
        default="gaussian",
    )
    parser.add_argument(
        "--seed-target",
        choices=("fixed_conditional", "random_superpopulation_stress"),
        default="fixed_conditional",
    )
    parser.add_argument(
        "--pvalue-method",
        choices=("studentized_wild_bootstrap", "raw_sign_flip_sensitivity"),
        default="studentized_wild_bootstrap",
    )
    parser.add_argument("--rng-seed", type=int, default=20270818)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> None:
    args = _parser().parse_args()
    config = CalibrationConfig(
        simulations=args.simulations,
        volumes=args.volumes,
        training_seeds=args.training_seeds,
        bootstrap_replicates=args.bootstrap_replicates,
        permutations=args.permutations,
        confidence_level=args.confidence_level,
        family_wise_alpha=args.family_wise_alpha,
        volume_effect_sd=args.volume_effect_sd,
        seed_effect_sd=args.seed_effect_sd,
        volume_seed_effect_sd=args.volume_seed_effect_sd,
        distribution=args.distribution,
        seed_target=args.seed_target,
        pvalue_method=args.pvalue_method,
        rng_seed=args.rng_seed,
    )
    result = run_calibration(config)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(payload, end="")
        return
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)


if __name__ == "__main__":
    main()
