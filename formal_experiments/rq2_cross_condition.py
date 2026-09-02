"""RQ2B: generalization to an unseen condition and unseen volumes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from formal_experiments.config import FormalConfig, load_formal_config
from formal_experiments.io import load_master_records, write_csv
from formal_experiments.statistics import (
    ACQUISITION_FEATURES,
    INITIAL_FEATURES,
    MEASUREMENT_FEATURES,
    as_array,
    bootstrap_regression_metrics,
    feature_matrix,
    fit_ridge_predict,
    grouped_outer_folds,
    regression_metrics,
)

CROSS_CONDITION_FEATURES = {
    "initial_only": INITIAL_FEATURES,
    "acquisition_only": ACQUISITION_FEATURES,
    "initial_plus_measurement": INITIAL_FEATURES + MEASUREMENT_FEATURES,
}


def analyze_cross_condition(
    records: list[dict[str, str]], config: FormalConfig
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    unique_volumes = sorted({row["volume_id"] for row in records})
    outer_tests = grouped_outer_folds(
        unique_volumes,
        n_splits=config.n_splits,
        seed=config.prediction_seed,
    )
    oof_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    bootstrap_rows: list[dict[str, object]] = []
    for target_index, target_condition in enumerate(config.formal_conditions):
        target_records = [row for row in records if row["condition"] == target_condition]
        target_by_volume = {row["volume_id"]: row for row in target_records}
        ordered_target = [target_by_volume[volume] for volume in unique_volumes]
        actual = as_array(ordered_target, "delta_psnr_db")
        predictions = {
            name: np.full(len(unique_volumes), np.nan, dtype=np.float64)
            for name in CROSS_CONDITION_FEATURES
        }
        fold_ids = np.full(len(unique_volumes), -1, dtype=np.int64)
        for fold, test_indices in enumerate(outer_tests):
            test_volumes = {unique_volumes[index] for index in test_indices}
            training = [
                row
                for row in records
                if row["condition"] != target_condition and row["volume_id"] not in test_volumes
            ]
            testing = [ordered_target[index] for index in test_indices]
            if {row["volume_id"] for row in training} & test_volumes:
                raise RuntimeError("cross-condition split leaked held-out volumes")
            train_target = as_array(training, "delta_psnr_db")
            for model_name, features in CROSS_CONDITION_FEATURES.items():
                predictions[model_name][test_indices] = fit_ridge_predict(
                    feature_matrix(training, features),
                    train_target,
                    feature_matrix(testing, features),
                    penalty=config.ridge_penalty,
                )
            fold_ids[test_indices] = fold
        if np.any(fold_ids < 0) or any(
            not np.isfinite(values).all() for values in predictions.values()
        ):
            raise RuntimeError(f"cross-condition OOF coverage failed for {target_condition}")
        for index, volume_id in enumerate(unique_volumes):
            oof_rows.append(
                {
                    "target_condition": target_condition,
                    "volume_id": volume_id,
                    "outer_fold": int(fold_ids[index]),
                    "true_delta_psnr_db": actual[index],
                    **{f"predicted_{name}": values[index] for name, values in predictions.items()},
                }
            )
        for model_index, (model_name, predicted) in enumerate(predictions.items()):
            point = regression_metrics(
                actual,
                predicted,
                beneficial_threshold=config.beneficial_threshold_db,
            )
            intervals, samples = bootstrap_regression_metrics(
                actual,
                predicted,
                unique_volumes,
                beneficial_threshold=config.beneficial_threshold_db,
                replicates=config.bootstrap_replicates,
                seed=config.bootstrap_seed + 500 + target_index * 10 + model_index,
            )
            metric: dict[str, object] = {
                "target_condition": target_condition,
                "feature_set": model_name,
                **point,
            }
            for name in ("spearman", "mae"):
                interval = intervals[name]
                metric[f"{name}_ci_low"] = interval[0] if interval else ""
                metric[f"{name}_ci_high"] = interval[1] if interval else ""
            metric_rows.append(metric)
            bootstrap_rows.extend(
                {
                    "target_condition": target_condition,
                    "feature_set": model_name,
                    **sample,
                }
                for sample in samples
            )
    return oof_rows, metric_rows, bootstrap_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--master-ledger", type=Path, required=True)
    parser.add_argument("--oof-output", type=Path, required=True)
    parser.add_argument("--metrics-output", type=Path, required=True)
    parser.add_argument("--bootstrap-output", type=Path, required=True)
    args = parser.parse_args()
    config = load_formal_config(args.config)
    records = load_master_records(args.master_ledger, config=config)
    oof, metrics, bootstrap = analyze_cross_condition(records, config)
    write_csv(args.oof_output, oof)
    write_csv(args.metrics_output, metrics)
    write_csv(args.bootstrap_output, bootstrap)


if __name__ == "__main__":
    main()
