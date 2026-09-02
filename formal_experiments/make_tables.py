"""Materialize the locked paper tables as machine-readable CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

from formal_experiments.io import load_csv, write_csv

PREDICTION_ORDER = (
    "acquisition_only",
    "measurement_only",
    "initial_only",
    "acquisition_plus_initial",
    "initial_plus_measurement",
    "all_features",
)
SELECTIVE_ORDER = ("No-TTA", "Always-TTA", "Random", "Ours", "Oracle")


def make_tables(
    prediction_path: Path,
    selective_path: Path,
    cross_condition_path: Path,
    output_directory: Path,
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    prediction = load_csv(prediction_path)
    pooled = {row["feature_set"]: row for row in prediction if row["scope"] == "pooled_primary"}
    table1 = []
    for feature_set in PREDICTION_ORDER:
        row = pooled[feature_set]
        table1.append(
            {
                "feature_set": feature_set,
                **{
                    name: row[name]
                    for name in (
                        "spearman",
                        "spearman_ci_low",
                        "spearman_ci_high",
                        "mae",
                        "mae_ci_low",
                        "mae_ci_high",
                        "auroc",
                        "auroc_ci_low",
                        "auroc_ci_high",
                    )
                },
            }
        )
    write_csv(output_directory / "table1_benefit_prediction.csv", table1)

    selective = {row["method"]: row for row in load_csv(selective_path)}
    table2 = []
    for method in SELECTIVE_ORDER:
        row = selective[method]
        table2.append(
            {
                "method": method,
                **{
                    name: row.get(name, "")
                    for name in (
                        "final_psnr",
                        "final_ssim",
                        "final_nmse",
                        "delta_psnr_gain",
                        "harmful_adaptation_rate",
                        "coverage",
                        "relative_tta_compute",
                        "relative_gpu_time",
                    )
                },
            }
        )
    write_csv(output_directory / "table2_selective_tta.csv", table2)
    write_csv(
        output_directory / "table_cross_condition_generalization.csv",
        load_csv(cross_condition_path),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-metrics", type=Path, required=True)
    parser.add_argument("--selective-metrics", type=Path, required=True)
    parser.add_argument("--cross-condition-metrics", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    make_tables(
        args.prediction_metrics,
        args.selective_metrics,
        args.cross_condition_metrics,
        args.output_directory,
    )


if __name__ == "__main__":
    main()
