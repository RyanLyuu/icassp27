"""Synthetic, test-only inference-calibration seal fixtures."""

from __future__ import annotations

import json
from collections.abc import MutableMapping
from pathlib import Path

from safetta_mri.inference_calibration import (
    FAMILY,
    SCENARIO_KEYS,
    build_inference_calibration_manifest,
    wilson_interval,
)
from safetta_mri.provenance import load_config_file
from safetta_mri.statistics import (
    ANALYSIS_VERSION,
    FIXED_SEED_BOOTSTRAP_SCHEME,
    FIXED_SEED_INFERENTIAL_POPULATION,
)

CALIBRATION_RELATIVE_PATH = "evidence/inference-calibration.json"


def inference_calibration_policy(
    *, relative_path: str = CALIBRATION_RELATIVE_PATH
) -> dict[str, object]:
    """Return the exact locked policy used by test-only sealed configurations."""

    return {
        "script": "scripts/simulate_inference_calibration.py",
        "acceptance_artifact": relative_path,
        "required_generators": ["gaussian", "student_t3", "centered_lognormal"],
        "required_targets": ["fixed_conditional", "random_superpopulation_stress"],
        "volume_count": "exact_unique_volume_count_from_expected_design",
        "training_seed_count": 3,
        "exact_simulations_per_scenario": 2000,
        "exact_bootstrap_replicates_per_simulation": 2000,
        "exact_pvalue_replicates_per_simulation": 5000,
        "scenario_rng_seeds": {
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
        },
        "data_generating_scales": {
            "volume_effect_sd": 0.03,
            "seed_effect_sd": 0.03,
            "volume_seed_effect_sd": 0.02,
        },
        "diagnostic_families": [
            "marginal_ci_coverage",
            "raw_type_i",
            "holm_type_i",
            "family_wise_error",
            "compound_gate_false_pass",
            "c0_boundary_error",
        ],
        "fixed_conditional_acceptance": {
            "marginal_coverage_wilson_lower_minimum": 0.925,
            "raw_type_i_wilson_upper_maximum": 0.07,
            "holm_type_i_wilson_upper_maximum": 0.07,
            "family_wise_error_wilson_upper_maximum": 0.07,
            "compound_gate_false_pass_wilson_upper_maximum": 0.05,
            "c0_boundary_error_wilson_upper_maximum": 0.07,
        },
        "acceptance_requires_all_generators": True,
        "acceptance_requires_human_statistical_review": True,
        "seed_superpopulation_claim": "forbidden",
    }


def add_inference_calibration_policy(
    protocol: MutableMapping[str, object],
    *,
    relative_path: str = CALIBRATION_RELATIVE_PATH,
) -> None:
    """Add the locked v1 calibration policy to a mutable sealed-test fixture."""

    requirements = protocol.setdefault("seal_requirements", {})
    if not isinstance(requirements, MutableMapping):
        raise TypeError("fixture seal_requirements must be mutable")
    requirements["inference_calibration"] = relative_path
    confirmatory = protocol.setdefault("confirmatory_analysis", {})
    if not isinstance(confirmatory, MutableMapping):
        raise TypeError("fixture confirmatory_analysis must be mutable")
    confirmatory["pvalue_method"] = "studentized_wild_bootstrap"
    confirmatory["confidence_level"] = 0.95
    confirmatory["family_wise_alpha"] = 0.05
    confirmatory["calibration"] = inference_calibration_policy(relative_path=relative_path)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _rate(events: int, *, simulations: int) -> dict[str, object]:
    low, high = wilson_interval(events, simulations)
    return {
        "events": events,
        "trials": simulations,
        "estimate": events / simulations,
        "monte_carlo_confidence_level": 0.95,
        "monte_carlo_ci_low": low,
        "monte_carlo_ci_high": high,
    }


def _scenario(
    generator: str,
    seed_target: str,
    *,
    volume_count: int,
    simulations: int = 2000,
) -> dict[str, object]:
    def rate(events: int) -> dict[str, object]:
        return _rate(events, simulations=simulations)

    return {
        "schema_version": "safetta-inference-calibration-v1",
        "analysis_version": ANALYSIS_VERSION,
        "calibration_status": "diagnostic_only_no_acceptance_decision",
        "formal_validation_permitted": False,
        "config": {
            "simulations": simulations,
            "volumes": volume_count,
            "training_seeds": 3,
            "bootstrap_replicates": 2000,
            "permutations": 5000,
            "confidence_level": 0.95,
            "family_wise_alpha": 0.05,
            "volume_effect_sd": 0.03,
            "seed_effect_sd": 0.03,
            "volume_seed_effect_sd": 0.02,
            "distribution": generator,
            "seed_target": seed_target,
            "pvalue_method": "studentized_wild_bootstrap",
            "rng_seed": {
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
            }[generator][seed_target],
        },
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
            "raw_type_i": {name: rate(80) for name in FAMILY},
            "holm_type_i": {name: rate(60) for name in FAMILY},
            "holm_fwer": rate(90),
            "marginal_ci_coverage": {name: rate(1930) for name in FAMILY},
            "compound_gate_false_pass": {name: rate(10) for name in FAMILY},
            "all_factorial_gates_false_pass": rate(5),
            "c0_boundary_ci_coverage": rate(1930),
            "c0_boundary_false_no_harm": rate(60),
        },
        "limitations": [
            "Synthetic test fixture; no rate is formal evidence by itself.",
            "This stress diagnostic does not support inference to a training-seed population.",
        ],
    }


def write_inference_calibration_fixture(
    *,
    project_root: Path,
    protocol_config_path: Path,
    expected_design_path: Path,
    implementation_manifest_path: Path,
    relative_path: str = CALIBRATION_RELATIVE_PATH,
) -> Path:
    """Build a passing accepted artifact only inside a temporary test project."""

    design = load_config_file(expected_design_path)
    if not isinstance(design, dict) or not isinstance(design.get("volume_ids"), list):
        raise TypeError("fixture expected design must declare volume_ids")
    scenario_paths: dict[tuple[str, str], Path] = {}
    for generator, target in SCENARIO_KEYS:
        path = project_root / "evidence" / "calibration-scenarios" / f"{generator}-{target}.json"
        _write_json(
            path,
            _scenario(generator, target, volume_count=len(design["volume_ids"])),
        )
        scenario_paths[(generator, target)] = path
    output = project_root / relative_path
    manifest = build_inference_calibration_manifest(
        protocol_config_path=protocol_config_path,
        expected_design_path=expected_design_path,
        implementation_manifest_path=implementation_manifest_path,
        scenario_paths=scenario_paths,
        accountable_statistician={
            "reviewer_id": "fixture-statistician",
            "reviewer_role": "accountable_statistician",
            "reviewed_at_utc": "2026-08-18T03:00:00+00:00",
            "human_statistical_review_completed": True,
        },
        output_path=output,
        project_root=project_root,
    )
    _write_json(output, manifest)
    return output
