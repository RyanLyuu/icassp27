"""RQ4: interpretable repairability signals and intensity-scale confound checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from formal_experiments.config import FormalConfig, load_formal_config
from formal_experiments.io import load_master_records, write_csv
from formal_experiments.statistics import (
    complete_volume_bootstrap_indices,
    percentile_interval,
)
from measure_before_adapt_mri.benefit import load_benefit_ledger


def _enrich(records: list[dict[str, str]]) -> list[dict[str, object]]:
    epsilon = np.finfo(np.float64).eps
    enriched: list[dict[str, object]] = []
    for source in records:
        row: dict[str, object] = dict(source)
        q10 = float(source["image_magnitude_q10"])
        q50 = float(source["image_magnitude_q50"])
        q90 = float(source["image_magnitude_q90"])
        row["normalized_q10_q50"] = q10 / (q50 + epsilon)
        row["normalized_q10_q90"] = q10 / (q90 + epsilon)
        enriched.append(row)
    return enriched


def _pairs(
    records: list[dict[str, object]], x_name: str, y_name: str
) -> tuple[list[dict[str, object]], np.ndarray, np.ndarray]:
    selected: list[dict[str, object]] = []
    x_values: list[float] = []
    y_values: list[float] = []
    for row in records:
        try:
            x = float(row[x_name])
            y = float(row[y_name])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(x) and np.isfinite(y):
            selected.append(row)
            x_values.append(x)
            y_values.append(y)
    return selected, np.asarray(x_values), np.asarray(y_values)


def _correlation(
    records: list[dict[str, object]],
    x_name: str,
    y_name: str,
    *,
    scope: str,
    config: FormalConfig,
    seed: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    selected, x, y = _pairs(records, x_name, y_name)
    if len(selected) < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return (
            {
                "analysis": "spearman",
                "scope": scope,
                "feature": x_name,
                "outcome": y_name,
                "n": len(selected),
                "status": "insufficient_data",
            },
            [],
        )
    point = float(spearmanr(x, y).statistic)
    volume_ids = [str(row["volume_id"]) for row in selected]
    samples: list[dict[str, object]] = []
    for replicate, indices in enumerate(
        complete_volume_bootstrap_indices(
            volume_ids, replicates=config.bootstrap_replicates, seed=seed
        )
    ):
        statistic = float(spearmanr(x[indices], y[indices]).statistic)
        if np.isfinite(statistic):
            samples.append(
                {
                    "analysis": "spearman",
                    "scope": scope,
                    "feature": x_name,
                    "outcome": y_name,
                    "replicate": replicate,
                    "value": statistic,
                }
            )
    interval = percentile_interval([float(row["value"]) for row in samples])
    return (
        {
            "analysis": "spearman",
            "scope": scope,
            "feature": x_name,
            "outcome": y_name,
            "n": len(selected),
            "estimate": point,
            "ci_low": interval[0] if interval else "",
            "ci_high": interval[1] if interval else "",
            "status": "complete",
        },
        samples,
    )


def _linear_design(
    records: list[dict[str, object]], q10_name: str, conditions: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    names = (
        "intercept",
        q10_name,
        "image_slice_mean_variation",
        *(f"condition_{condition}" for condition in conditions[1:]),
    )
    matrix = np.asarray(
        [
            [
                1.0,
                float(row[q10_name]),
                float(row["image_slice_mean_variation"]),
                *(float(row["condition"] == condition) for condition in conditions[1:]),
            ]
            for row in records
        ],
        dtype=np.float64,
    )
    target = np.asarray([float(row["delta_psnr_db"]) for row in records])
    return matrix, target, names


def _linear_model(
    records: list[dict[str, object]],
    q10_name: str,
    config: FormalConfig,
    *,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    matrix, target, names = _linear_design(records, q10_name, config.formal_conditions)
    coefficients = np.linalg.pinv(matrix) @ target
    volume_ids = [str(row["volume_id"]) for row in records]
    samples_by_name: dict[str, list[float]] = {name: [] for name in names}
    bootstrap_rows: list[dict[str, object]] = []
    for replicate, indices in enumerate(
        complete_volume_bootstrap_indices(
            volume_ids, replicates=config.bootstrap_replicates, seed=seed
        )
    ):
        fitted = np.linalg.pinv(matrix[indices]) @ target[indices]
        for name, value in zip(names, fitted, strict=True):
            samples_by_name[name].append(float(value))
            bootstrap_rows.append(
                {
                    "analysis": f"linear_model:{q10_name}",
                    "coefficient": name,
                    "replicate": replicate,
                    "value": float(value),
                }
            )
    rows: list[dict[str, object]] = []
    for name, estimate in zip(names, coefficients, strict=True):
        interval = percentile_interval(samples_by_name[name])
        rows.append(
            {
                "analysis": f"linear_model:{q10_name}",
                "scope": "pooled_condition_fixed_effects",
                "feature": name,
                "outcome": "delta_psnr_db",
                "n": len(records),
                "estimate": float(estimate),
                "ci_low": interval[0] if interval else "",
                "ci_high": interval[1] if interval else "",
                "status": "complete",
            }
        )
    return rows, bootstrap_rows


def analyze_repairability(
    records: list[dict[str, str]], config: FormalConfig
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    enriched = _enrich(records)
    metrics: list[dict[str, object]] = [
        {
            "analysis": "preprocessing_audit",
            "scope": "feature_extraction",
            "feature": "intensity_normalization",
            "outcome": "not_applicable",
            "n": len(enriched),
            "status": "no_per_volume_intensity_normalization_before_feature_extraction",
        }
    ]
    bootstrap: list[dict[str, object]] = []
    confound_features = (
        "image_magnitude_q10",
        "normalized_q10_q50",
        "normalized_q10_q90",
        "image_magnitude_q50",
        "image_magnitude_q90",
        "image_magnitude_mean",
        "image_magnitude_std",
        "image_slice_mean_variation",
        "image_normalized_gradient_energy",
        "repair_high_frequency_energy",
    )
    correlation_index = 0
    for feature in confound_features:
        row, samples = _correlation(
            enriched,
            feature,
            "delta_psnr_db",
            scope="pooled",
            config=config,
            seed=config.bootstrap_seed + 900 + correlation_index,
        )
        metrics.append(row)
        bootstrap.extend(samples)
        correlation_index += 1
        for condition in config.formal_conditions:
            selected = [item for item in enriched if item["condition"] == condition]
            row, samples = _correlation(
                selected,
                feature,
                "delta_psnr_db",
                scope=f"condition:{condition}",
                config=config,
                seed=config.bootstrap_seed + 900 + correlation_index,
            )
            metrics.append(row)
            bootstrap.extend(samples)
            correlation_index += 1

    for q10_name in (
        "image_magnitude_q10",
        "normalized_q10_q50",
        "normalized_q10_q90",
    ):
        rows, samples = _linear_model(
            enriched,
            q10_name,
            config,
            seed=config.bootstrap_seed + 1200 + correlation_index,
        )
        metrics.extend(rows)
        bootstrap.extend(samples)
        correlation_index += 1

    trajectory_pairs = (
        ("image_magnitude_q10", "ttt_stopped_epoch_mean"),
        ("image_magnitude_q10", "ttt_validation_final_mean"),
        ("image_magnitude_q10", "delta_ssim"),
        ("image_magnitude_q10", "delta_nmse"),
        ("image_slice_mean_variation", "ttt_stopped_epoch_mean"),
    )
    for feature, outcome in trajectory_pairs:
        for scope, selected in (
            ("pooled_post_tta_interpretation", enriched),
            *(
                (
                    f"condition:{condition}:post_tta_interpretation",
                    [item for item in enriched if item["condition"] == condition],
                )
                for condition in config.formal_conditions
            ),
        ):
            row, samples = _correlation(
                selected,
                feature,
                outcome,
                scope=scope,
                config=config,
                seed=config.bootstrap_seed + 1500 + correlation_index,
            )
            metrics.append(row)
            bootstrap.extend(samples)
            correlation_index += 1

    explored_volume_ids = {
        row.volume_id for row in load_benefit_ledger(config.exploratory_reference_ledger)
    }
    current_volume_ids = {str(row["volume_id"]) for row in enriched}
    new_volumes = current_volume_ids - explored_volume_ids
    metrics.append(
        {
            "analysis": "compact_model_replication_audit",
            "scope": "independent_unique_volumes",
            "feature": "q10_plus_slice_variation",
            "outcome": "delta_psnr_db",
            "n": len(new_volumes),
            "status": (
                "independent_replication_available"
                if len(new_volumes) >= 20
                else "exploratory_only_no_independent_replication_cohort"
            ),
        }
    )
    return metrics, bootstrap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--master-ledger", type=Path, required=True)
    parser.add_argument("--metrics-output", type=Path, required=True)
    parser.add_argument("--bootstrap-output", type=Path, required=True)
    args = parser.parse_args()
    config = load_formal_config(args.config)
    records = load_master_records(args.master_ledger, config=config)
    metrics, bootstrap = analyze_repairability(records, config)
    write_csv(args.metrics_output, metrics)
    write_csv(args.bootstrap_output, bootstrap)


if __name__ == "__main__":
    main()
