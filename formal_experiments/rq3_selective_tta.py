"""RQ3: selective TTA evaluated only with strict OOF benefit predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from formal_experiments.config import FormalConfig, load_formal_config
from formal_experiments.io import load_csv, load_master_records, write_csv
from formal_experiments.statistics import (
    as_array,
    complete_volume_bootstrap_indices,
    percentile_interval,
)


def _strategy_metrics(
    records: list[dict[str, str]], selected: np.ndarray, config: FormalConfig
) -> dict[str, float | int | None]:
    if selected.dtype != np.bool_ or len(selected) != len(records):
        raise ValueError("selection vector must be a boolean aligned with records")
    baseline_psnr = as_array(records, "no_tta_psnr")
    baseline_ssim = as_array(records, "no_tta_ssim")
    baseline_nmse = as_array(records, "no_tta_nmse")
    adapted_psnr = as_array(records, "tta_psnr")
    adapted_ssim = as_array(records, "tta_ssim")
    adapted_nmse = as_array(records, "tta_nmse")
    delta = as_array(records, "delta_psnr_db")
    epochs = as_array(records, "tta_total_epochs")
    seconds = as_array(records, "tta_wall_clock_seconds")
    adapted_count = int(selected.sum())
    harmful = selected & (delta < config.harmful_threshold_db)
    return {
        "n": len(records),
        "final_psnr": float(np.mean(np.where(selected, adapted_psnr, baseline_psnr))),
        "final_ssim": float(np.mean(np.where(selected, adapted_ssim, baseline_ssim))),
        "final_nmse": float(np.mean(np.where(selected, adapted_nmse, baseline_nmse))),
        "delta_psnr_gain": float(np.mean(np.where(selected, delta, 0.0))),
        "delta_ssim_gain": float(np.mean(np.where(selected, adapted_ssim - baseline_ssim, 0.0))),
        "delta_nmse_change": float(np.mean(np.where(selected, adapted_nmse - baseline_nmse, 0.0))),
        "harmful_adaptation_rate": (
            float(harmful.sum() / adapted_count) if adapted_count else None
        ),
        "coverage": float(np.mean(selected)),
        "relative_tta_compute": float(epochs[selected].sum() / epochs.sum()),
        "relative_gpu_time": float(seconds[selected].sum() / seconds.sum()),
    }


def _fixed_strategy_with_ci(
    name: str,
    records: list[dict[str, str]],
    selected: np.ndarray,
    config: FormalConfig,
    *,
    seed: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    point = _strategy_metrics(records, selected, config)
    volume_ids = [row["volume_id"] for row in records]
    samples: list[dict[str, object]] = []
    for replicate, indices in enumerate(
        complete_volume_bootstrap_indices(
            volume_ids, replicates=config.bootstrap_replicates, seed=seed
        )
    ):
        sample_records = [records[index] for index in indices]
        sample_selection = selected[indices]
        values = _strategy_metrics(sample_records, sample_selection, config)
        samples.append(
            {
                "method": name,
                "replicate": replicate,
                **{key: value for key, value in values.items() if value is not None},
            }
        )
    row: dict[str, object] = {"method": name, **point}
    for metric in (
        "final_psnr",
        "final_ssim",
        "final_nmse",
        "delta_psnr_gain",
        "harmful_adaptation_rate",
        "coverage",
        "relative_tta_compute",
        "relative_gpu_time",
    ):
        interval = percentile_interval(
            [float(sample[metric]) for sample in samples if metric in sample]
        )
        row[f"{metric}_ci_low"] = interval[0] if interval else ""
        row[f"{metric}_ci_high"] = interval[1] if interval else ""
    return row, samples


def _random_selections(
    records: list[dict[str, str]], reference: np.ndarray, config: FormalConfig
) -> tuple[dict[str, object], list[dict[str, object]]]:
    rng = np.random.default_rng(config.selective_seed)
    conditions = np.asarray([row["condition"] for row in records], dtype=object)
    selection_probabilities = np.zeros(len(records), dtype=np.float64)
    for condition in config.formal_conditions:
        candidates = np.flatnonzero(conditions == condition)
        selection_probabilities[candidates] = reference[candidates].mean()
    random_repetition_metrics: list[dict[str, object]] = []
    for replicate in range(config.random_repetitions):
        selected = np.zeros(len(records), dtype=np.bool_)
        for condition in config.formal_conditions:
            candidates = np.flatnonzero(conditions == condition)
            count = int(reference[candidates].sum())
            if count:
                selected[rng.choice(candidates, count, replace=False)] = True
        values = _strategy_metrics(records, selected, config)
        random_repetition_metrics.append(
            {
                "method": "Random",
                "replicate": replicate,
                "sampling_scope": "1000_condition_stratified_random_selections",
                **{key: value for key, value in values.items() if value is not None},
            }
        )
    metrics = [
        key
        for key in random_repetition_metrics[0]
        if key not in {"method", "replicate", "sampling_scope"}
    ]
    row: dict[str, object] = {"method": "Random"}
    for metric in metrics:
        values = [float(sample[metric]) for sample in random_repetition_metrics if metric in sample]
        row[metric] = float(np.mean(values))
    volume_ids = [item["volume_id"] for item in records]
    volume_bootstrap: list[dict[str, object]] = []
    for replicate, indices in enumerate(
        complete_volume_bootstrap_indices(
            volume_ids,
            replicates=config.bootstrap_replicates,
            seed=config.bootstrap_seed + 706,
        )
    ):
        sample_records = [records[index] for index in indices]
        probabilities = selection_probabilities[indices]
        baseline_psnr = as_array(sample_records, "no_tta_psnr")
        baseline_ssim = as_array(sample_records, "no_tta_ssim")
        baseline_nmse = as_array(sample_records, "no_tta_nmse")
        delta_psnr = as_array(sample_records, "delta_psnr_db")
        delta_ssim = as_array(sample_records, "delta_ssim")
        delta_nmse = as_array(sample_records, "delta_nmse")
        epochs = as_array(sample_records, "tta_total_epochs")
        seconds = as_array(sample_records, "tta_wall_clock_seconds")
        expected_adapted = probabilities.sum()
        harmful = delta_psnr < config.harmful_threshold_db
        values = {
            "n": len(sample_records),
            "final_psnr": float(np.mean(baseline_psnr + probabilities * delta_psnr)),
            "final_ssim": float(np.mean(baseline_ssim + probabilities * delta_ssim)),
            "final_nmse": float(np.mean(baseline_nmse + probabilities * delta_nmse)),
            "delta_psnr_gain": float(np.mean(probabilities * delta_psnr)),
            "delta_ssim_gain": float(np.mean(probabilities * delta_ssim)),
            "delta_nmse_change": float(np.mean(probabilities * delta_nmse)),
            "harmful_adaptation_rate": (
                float(probabilities[harmful].sum() / expected_adapted) if expected_adapted else None
            ),
            "coverage": float(np.mean(probabilities)),
            "relative_tta_compute": float((probabilities * epochs).sum() / epochs.sum()),
            "relative_gpu_time": float((probabilities * seconds).sum() / seconds.sum()),
        }
        volume_bootstrap.append(
            {
                "method": "Random",
                "replicate": replicate,
                "sampling_scope": "complete_volume_expected_random_policy",
                **values,
            }
        )
    for metric in metrics:
        interval = percentile_interval(
            [
                float(sample[metric])
                for sample in volume_bootstrap
                if metric in sample and sample[metric] is not None
            ]
        )
        row[f"{metric}_ci_low"] = interval[0] if interval else ""
        row[f"{metric}_ci_high"] = interval[1] if interval else ""
    row["random_matching"] = "condition_stratified_exact_ours_coverage"
    return row, [*random_repetition_metrics, *volume_bootstrap]


def analyze_selective_tta(
    records: list[dict[str, str]],
    oof: list[dict[str, str]],
    config: FormalConfig,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    predictions = {
        (row["volume_id"], row["condition"]): float(row["predicted_initial_only"]) for row in oof
    }
    keys = [(row["volume_id"], row["condition"]) for row in records]
    if set(keys) != set(predictions):
        raise ValueError("OOF predictions do not exactly cover the formal master ledger")
    predicted = np.asarray([predictions[key] for key in keys], dtype=np.float64)
    actual = as_array(records, "delta_psnr_db")
    strategies = {
        "No-TTA": np.zeros(len(records), dtype=np.bool_),
        "Always-TTA": np.ones(len(records), dtype=np.bool_),
        "Ours": predicted > config.beneficial_threshold_db,
        "Oracle": actual > config.beneficial_threshold_db,
    }
    metrics: list[dict[str, object]] = []
    bootstrap: list[dict[str, object]] = []
    for index, (name, selection) in enumerate(strategies.items()):
        row, samples = _fixed_strategy_with_ci(
            name,
            records,
            selection,
            config,
            seed=config.bootstrap_seed + 700 + index,
        )
        metrics.append(row)
        bootstrap.extend(samples)
    random_row, random_samples = _random_selections(records, strategies["Ours"], config)
    metrics.insert(2, random_row)
    bootstrap.extend(random_samples)
    sweep: list[dict[str, object]] = []
    for threshold in config.selective_thresholds_db:
        sweep.append(
            {
                "threshold_db": threshold,
                **_strategy_metrics(records, predicted > threshold, config),
            }
        )
    return metrics, sweep, bootstrap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--master-ledger", type=Path, required=True)
    parser.add_argument("--prediction-oof", type=Path, required=True)
    parser.add_argument("--metrics-output", type=Path, required=True)
    parser.add_argument("--sweep-output", type=Path, required=True)
    parser.add_argument("--bootstrap-output", type=Path, required=True)
    args = parser.parse_args()
    config = load_formal_config(args.config)
    records = load_master_records(args.master_ledger, config=config)
    metrics, sweep, bootstrap = analyze_selective_tta(
        records, load_csv(args.prediction_oof), config
    )
    write_csv(args.metrics_output, metrics)
    write_csv(args.sweep_output, sweep)
    write_csv(args.bootstrap_output, bootstrap)


if __name__ == "__main__":
    main()
