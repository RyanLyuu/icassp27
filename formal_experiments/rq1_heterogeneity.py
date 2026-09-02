"""RQ1: within-condition volume-level TTA benefit heterogeneity."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from formal_experiments.config import FormalConfig, load_formal_config
from formal_experiments.io import load_master_records, write_csv
from formal_experiments.statistics import (
    as_array,
    complete_volume_bootstrap_indices,
    percentile_interval,
)


def _summary(values: np.ndarray, config: FormalConfig) -> dict[str, float | int]:
    beneficial = values > config.beneficial_threshold_db
    harmful = values < config.harmful_threshold_db
    negligible = ~(beneficial | harmful)
    q25, q75 = np.quantile(values, (0.25, 0.75))
    return {
        "n": len(values),
        "mean_delta_psnr": float(np.mean(values)),
        "median_delta_psnr": float(np.median(values)),
        "sd_delta_psnr": float(np.std(values, ddof=1)),
        "iqr_delta_psnr": float(q75 - q25),
        "q10_delta_psnr": float(np.quantile(values, 0.10)),
        "q90_delta_psnr": float(np.quantile(values, 0.90)),
        "min_delta_psnr": float(np.min(values)),
        "max_delta_psnr": float(np.max(values)),
        "beneficial_fraction": float(np.mean(beneficial)),
        "negligible_fraction": float(np.mean(negligible)),
        "harmful_fraction": float(np.mean(harmful)),
    }


def analyze_rq1(
    records: list[dict[str, str]], config: FormalConfig
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    volume_ids = [row["volume_id"] for row in records]
    bootstrap_indices = complete_volume_bootstrap_indices(
        volume_ids,
        replicates=config.bootstrap_replicates,
        seed=config.bootstrap_seed,
    )
    summaries: list[dict[str, object]] = []
    bootstrap_rows: list[dict[str, object]] = []
    for condition in config.formal_conditions:
        selected = [row for row in records if row["condition"] == condition]
        values = as_array(selected, "delta_psnr_db")
        row: dict[str, object] = {"condition": condition, **_summary(values, config)}
        samples = {
            name: [] for name in ("beneficial_fraction", "negligible_fraction", "harmful_fraction")
        }
        for replicate, indices in enumerate(bootstrap_indices):
            sample = [records[index] for index in indices]
            condition_sample = [item for item in sample if item["condition"] == condition]
            metrics = _summary(as_array(condition_sample, "delta_psnr_db"), config)
            bootstrap_row: dict[str, object] = {"replicate": replicate, "condition": condition}
            for name in samples:
                value = float(metrics[name])
                samples[name].append(value)
                bootstrap_row[name] = value
            bootstrap_rows.append(bootstrap_row)
        for name, values_list in samples.items():
            interval = percentile_interval(values_list)
            row[f"{name}_ci_low"] = interval[0] if interval else ""
            row[f"{name}_ci_high"] = interval[1] if interval else ""
        summaries.append(row)

    paired: list[dict[str, object]] = []
    by_key = {(row["volume_id"], row["condition"]): row for row in records}
    unique_volumes = sorted(set(volume_ids))
    rng = np.random.default_rng(config.bootstrap_seed + 1)
    for left, right in combinations(config.formal_conditions, 2):
        left_values = np.asarray(
            [float(by_key[(volume, left)]["delta_psnr_db"]) for volume in unique_volumes]
        )
        right_values = np.asarray(
            [float(by_key[(volume, right)]["delta_psnr_db"]) for volume in unique_volumes]
        )
        point = float(spearmanr(left_values, right_values).statistic)
        samples: list[float] = []
        for _ in range(config.bootstrap_replicates):
            indices = rng.integers(0, len(unique_volumes), len(unique_volumes))
            statistic = float(spearmanr(left_values[indices], right_values[indices]).statistic)
            if np.isfinite(statistic):
                samples.append(statistic)
        interval = percentile_interval(samples)
        paired.append(
            {
                "condition_a": left,
                "condition_b": right,
                "n_paired_volumes": len(unique_volumes),
                "spearman": point,
                "ci_low": interval[0] if interval else "",
                "ci_high": interval[1] if interval else "",
            }
        )
    return summaries, paired, bootstrap_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--master-ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paired-output", type=Path, required=True)
    parser.add_argument("--bootstrap-output", type=Path, required=True)
    args = parser.parse_args()
    config = load_formal_config(args.config)
    records = load_master_records(args.master_ledger, config=config)
    summary, paired, bootstrap = analyze_rq1(records, config)
    write_csv(args.output, summary)
    write_csv(args.paired_output, paired)
    write_csv(args.bootstrap_output, bootstrap)


if __name__ == "__main__":
    main()
