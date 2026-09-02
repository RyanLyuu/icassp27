"""RQ2: strict grouped OOF prediction and within-condition sanity checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from formal_experiments.config import FormalConfig, load_formal_config
from formal_experiments.io import load_master_records, write_csv
from formal_experiments.statistics import (
    FEATURE_SETS,
    INITIAL_FEATURES,
    as_array,
    bootstrap_regression_metrics,
    feature_matrix,
    fit_ridge_predict,
    grouped_outer_folds,
    paired_bootstrap_difference,
    regression_metrics,
    ridge_oof,
)

COMPACT_FEATURE_SETS = {
    "exploratory_q10_only": ("image_magnitude_q10",),
    "exploratory_q10_plus_slice_variation": (
        "image_magnitude_q10",
        "image_slice_mean_variation",
    ),
}


def _metric_row(
    *,
    scope: str,
    model: str,
    actual: np.ndarray,
    predicted: np.ndarray,
    volume_ids: list[str],
    config: FormalConfig,
    bootstrap_seed: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    point = regression_metrics(
        actual, predicted, beneficial_threshold=config.beneficial_threshold_db
    )
    intervals, samples = bootstrap_regression_metrics(
        actual,
        predicted,
        volume_ids,
        beneficial_threshold=config.beneficial_threshold_db,
        replicates=config.bootstrap_replicates,
        seed=bootstrap_seed,
    )
    row: dict[str, object] = {"scope": scope, "feature_set": model, **point}
    for metric, interval in intervals.items():
        row[f"{metric}_ci_low"] = interval[0] if interval else ""
        row[f"{metric}_ci_high"] = interval[1] if interval else ""
    bootstrap = [{"scope": scope, "feature_set": model, **sample} for sample in samples]
    return row, bootstrap


def _condition_demeaned_oof(
    records: list[dict[str, str]], config: FormalConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = feature_matrix(records, INITIAL_FEATURES)
    targets = as_array(records, "delta_psnr_db")
    groups = [row["volume_id"] for row in records]
    conditions = np.asarray([row["condition"] for row in records], dtype=object)
    predictions = np.full(len(records), np.nan)
    residual_targets = np.full(len(records), np.nan)
    folds = np.full(len(records), -1, dtype=np.int64)
    for fold, test in enumerate(
        grouped_outer_folds(groups, n_splits=config.n_splits, seed=config.prediction_seed)
    ):
        train = np.setdiff1d(np.arange(len(records)), test)
        means = {
            condition: float(np.mean(targets[train][conditions[train] == condition]))
            for condition in config.formal_conditions
        }
        train_residual = targets[train] - np.asarray(
            [means[str(condition)] for condition in conditions[train]]
        )
        residual_targets[test] = targets[test] - np.asarray(
            [means[str(condition)] for condition in conditions[test]]
        )
        predictions[test] = fit_ridge_predict(
            matrix[train], train_residual, matrix[test], penalty=config.ridge_penalty
        )
        folds[test] = fold
    if not np.isfinite(predictions).all() or not np.isfinite(residual_targets).all():
        raise RuntimeError("condition-demeaned OOF analysis is incomplete")
    return residual_targets, predictions, folds


def analyze_rq2(
    records: list[dict[str, str]], config: FormalConfig
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    targets = as_array(records, "delta_psnr_db")
    volume_ids = [row["volume_id"] for row in records]
    oof_rows: list[dict[str, object]] = [
        {
            "volume_id": row["volume_id"],
            "condition": row["condition"],
            "true_delta_psnr_db": target,
        }
        for row, target in zip(records, targets, strict=True)
    ]
    metrics: list[dict[str, object]] = []
    bootstrap: list[dict[str, object]] = []
    predictions_by_model: dict[str, np.ndarray] = {}
    for model_index, (model_name, features) in enumerate(FEATURE_SETS.items()):
        predicted, folds = ridge_oof(
            records,
            features,
            target="delta_psnr_db",
            groups=volume_ids,
            n_splits=config.n_splits,
            penalty=config.ridge_penalty,
            seed=config.prediction_seed,
        )
        predictions_by_model[model_name] = predicted
        for row, prediction, fold in zip(oof_rows, predicted, folds, strict=True):
            row[f"predicted_{model_name}"] = prediction
            row["group_fold"] = int(fold)
        metric, samples = _metric_row(
            scope="pooled_primary",
            model=model_name,
            actual=targets,
            predicted=predicted,
            volume_ids=volume_ids,
            config=config,
            bootstrap_seed=config.bootstrap_seed + model_index,
        )
        metric["n_features"] = len(features)
        metrics.append(metric)
        bootstrap.extend(samples)

    point, intervals, samples = paired_bootstrap_difference(
        targets,
        predictions_by_model["initial_only"],
        predictions_by_model["initial_plus_measurement"],
        volume_ids,
        beneficial_threshold=config.beneficial_threshold_db,
        replicates=config.bootstrap_replicates,
        seed=config.bootstrap_seed + 100,
    )
    comparison: dict[str, object] = {
        "scope": "paired_primary",
        "feature_set": "initial_plus_measurement_minus_initial",
        "n": len(records),
        **point,
    }
    for metric, interval in intervals.items():
        comparison[f"{metric}_ci_low"] = interval[0] if interval else ""
        comparison[f"{metric}_ci_high"] = interval[1] if interval else ""
    metrics.append(comparison)
    bootstrap.extend(
        {
            "scope": "paired_primary",
            "feature_set": "initial_plus_measurement_minus_initial",
            **sample,
        }
        for sample in samples
    )

    for condition_index, condition in enumerate(config.formal_conditions):
        selected = [row for row in records if row["condition"] == condition]
        selected_ids = [row["volume_id"] for row in selected]
        actual = as_array(selected, "delta_psnr_db")
        predicted, _ = ridge_oof(
            selected,
            INITIAL_FEATURES,
            target="delta_psnr_db",
            groups=selected_ids,
            n_splits=config.n_splits,
            penalty=config.ridge_penalty,
            seed=config.prediction_seed,
        )
        metric, sample_rows = _metric_row(
            scope=f"within_condition:{condition}",
            model="initial_only",
            actual=actual,
            predicted=predicted,
            volume_ids=selected_ids,
            config=config,
            bootstrap_seed=config.bootstrap_seed + 200 + condition_index,
        )
        metrics.append(metric)
        bootstrap.extend(sample_rows)

    residual_targets, residual_predictions, _ = _condition_demeaned_oof(records, config)
    metric, sample_rows = _metric_row(
        scope="condition_demeaned_target",
        model="initial_only",
        actual=residual_targets,
        predicted=residual_predictions,
        volume_ids=volume_ids,
        config=config,
        bootstrap_seed=config.bootstrap_seed + 300,
    )
    metrics.append(metric)
    bootstrap.extend(sample_rows)

    for compact_index, (model_name, features) in enumerate(COMPACT_FEATURE_SETS.items()):
        predicted, _ = ridge_oof(
            records,
            features,
            target="delta_psnr_db",
            groups=volume_ids,
            n_splits=config.n_splits,
            penalty=config.ridge_penalty,
            seed=config.prediction_seed,
        )
        metric, sample_rows = _metric_row(
            scope="posthoc_exploratory_compact",
            model=model_name,
            actual=targets,
            predicted=predicted,
            volume_ids=volume_ids,
            config=config,
            bootstrap_seed=config.bootstrap_seed + 400 + compact_index,
        )
        metric["n_features"] = len(features)
        metrics.append(metric)
        bootstrap.extend(sample_rows)
    return oof_rows, metrics, bootstrap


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
    oof, metrics, bootstrap = analyze_rq2(records, config)
    write_csv(args.oof_output, oof)
    write_csv(args.metrics_output, metrics)
    write_csv(args.bootstrap_output, bootstrap)


if __name__ == "__main__":
    main()
