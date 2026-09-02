"""Volume-grouped prediction and complete-volume bootstrap primitives."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ACQUISITION_FEATURES = (
    "acq_acs_fraction",
    "acq_effective_acceleration",
    "acq_log_acceleration",
    "acq_mask_transition_rate",
    "acq_num_coils",
    "acq_num_slices",
    "acq_probe_fraction",
    "acq_sampling_density",
)
INITIAL_FEATURES = (
    "image_magnitude_mean",
    "image_magnitude_q10",
    "image_magnitude_q50",
    "image_magnitude_q90",
    "image_magnitude_std",
    "image_normalized_gradient_energy",
    "image_slice_mean_variation",
)
MEASUREMENT_FEATURES = (
    "probe_band_0_line_count",
    "probe_band_0_relative_l2",
    "probe_band_1_line_count",
    "probe_band_1_relative_l2",
    "probe_band_2_line_count",
    "probe_band_2_relative_l2",
    "probe_band_3_line_count",
    "probe_band_3_relative_l2",
    "probe_coil_error_max",
    "probe_coil_error_mean",
    "probe_coil_error_std",
    "probe_relative_l2",
    "probe_slice_error_max",
    "probe_slice_error_mean",
    "probe_slice_error_std",
)

FEATURE_SETS = {
    "acquisition_only": ACQUISITION_FEATURES,
    "measurement_only": MEASUREMENT_FEATURES,
    "initial_only": INITIAL_FEATURES,
    "acquisition_plus_initial": ACQUISITION_FEATURES + INITIAL_FEATURES,
    "initial_plus_measurement": INITIAL_FEATURES + MEASUREMENT_FEATURES,
    "all_features": ACQUISITION_FEATURES + INITIAL_FEATURES + MEASUREMENT_FEATURES,
}


def as_array(records: Sequence[Mapping[str, object]], field: str) -> np.ndarray:
    try:
        values = np.asarray([float(row[field]) for row in records], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"formal records lack finite numeric field {field!r}") from error
    if not np.isfinite(values).all():
        raise ValueError(f"formal field {field!r} contains non-finite values")
    return values


def feature_matrix(records: Sequence[Mapping[str, object]], features: Sequence[str]) -> np.ndarray:
    return np.column_stack([as_array(records, feature) for feature in features])


def regression_metrics(
    actual: np.ndarray, predicted: np.ndarray, *, beneficial_threshold: float
) -> dict[str, float | int | None]:
    if len(actual) != len(predicted) or not len(actual):
        raise ValueError("actual and predicted arrays must be non-empty and aligned")
    if np.std(actual) <= 1e-12 or np.std(predicted) <= 1e-12:
        spearman = None
    else:
        statistic = float(spearmanr(actual, predicted).statistic)
        spearman = statistic if np.isfinite(statistic) else None
    labels = actual > beneficial_threshold
    auroc = float(roc_auc_score(labels, predicted)) if np.unique(labels).size == 2 else None
    return {
        "n": len(actual),
        "spearman": spearman,
        "mae": float(np.mean(np.abs(actual - predicted))),
        "rmse": float(np.sqrt(np.mean(np.square(actual - predicted)))),
        "auroc": auroc,
    }


def ridge_oof(
    records: Sequence[Mapping[str, object]],
    features: Sequence[str],
    *,
    target: str,
    groups: Sequence[str],
    n_splits: int,
    penalty: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate predictions only from models that never saw the held-out volume."""

    matrix = feature_matrix(records, features)
    targets = as_array(records, target)
    return ridge_oof_values(
        matrix,
        targets,
        groups=groups,
        n_splits=n_splits,
        penalty=penalty,
        seed=seed,
    )


def fit_ridge_predict(
    train_matrix: np.ndarray,
    train_targets: np.ndarray,
    test_matrix: np.ndarray,
    *,
    penalty: float,
) -> np.ndarray:
    """Fit all preprocessing on the training partition and predict a held-out partition."""

    model = Pipeline(
        [
            ("standardize", StandardScaler()),
            ("ridge", Ridge(alpha=penalty)),
        ]
    )
    model.fit(train_matrix, train_targets)
    return np.asarray(model.predict(test_matrix), dtype=np.float64)


def ridge_oof_values(
    matrix: np.ndarray,
    targets: np.ndarray,
    *,
    groups: Sequence[str],
    n_splits: int,
    penalty: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """OOF Ridge for an explicitly supplied target vector."""

    group_values = np.asarray(groups, dtype=object)
    if len(set(groups)) < n_splits:
        raise ValueError("fewer unique volumes than GroupKFold splits")
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    if matrix.shape[0] != len(targets) or len(targets) != len(groups):
        raise ValueError("matrix, targets, and groups must have matching rows")
    predictions = np.full(len(targets), np.nan, dtype=np.float64)
    fold_ids = np.full(len(targets), -1, dtype=np.int64)
    for fold, (train, test) in enumerate(splitter.split(matrix, targets, group_values)):
        if set(group_values[train]) & set(group_values[test]):
            raise RuntimeError("GroupKFold leaked a volume across train and test")
        predictions[test] = fit_ridge_predict(
            matrix[train], targets[train], matrix[test], penalty=penalty
        )
        fold_ids[test] = fold
    if not np.isfinite(predictions).all() or np.any(fold_ids < 0):
        raise RuntimeError("OOF prediction coverage is incomplete")
    return predictions, fold_ids


def grouped_outer_folds(
    groups: Sequence[str], *, n_splits: int, seed: int
) -> tuple[np.ndarray, ...]:
    values = np.asarray(groups, dtype=object)
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dummy = np.zeros((len(groups), 1), dtype=np.float64)
    return tuple(test for _, test in splitter.split(dummy, groups=values))


def complete_volume_bootstrap_indices(
    volume_ids: Sequence[str], *, replicates: int, seed: int
) -> tuple[np.ndarray, ...]:
    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    unique = np.asarray(sorted(set(volume_ids)), dtype=object)
    if len(unique) < 2:
        raise ValueError("complete-volume bootstrap requires at least two volumes")
    groups = {
        volume_id: np.flatnonzero(np.asarray(volume_ids, dtype=object) == volume_id)
        for volume_id in unique
    }
    rng = np.random.default_rng(seed)
    return tuple(
        np.concatenate([groups[item] for item in rng.choice(unique, len(unique), replace=True)])
        for _ in range(replicates)
    )


def percentile_interval(values: Sequence[float]) -> tuple[float, float] | None:
    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=np.float64)
    if not len(finite):
        return None
    return float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))


def bootstrap_regression_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    volume_ids: Sequence[str],
    *,
    beneficial_threshold: float,
    replicates: int,
    seed: int,
) -> tuple[dict[str, tuple[float, float] | None], list[dict[str, float | int]]]:
    samples: list[dict[str, float | int]] = []
    for replicate, indices in enumerate(
        complete_volume_bootstrap_indices(volume_ids, replicates=replicates, seed=seed)
    ):
        metrics = regression_metrics(
            actual[indices], predicted[indices], beneficial_threshold=beneficial_threshold
        )
        samples.append(
            {
                "replicate": replicate,
                **{name: value for name, value in metrics.items() if value is not None},
            }
        )
    intervals = {
        name: percentile_interval([float(row[name]) for row in samples if name in row])
        for name in ("spearman", "mae", "rmse", "auroc")
    }
    return intervals, samples


def paired_bootstrap_difference(
    actual: np.ndarray,
    baseline: np.ndarray,
    augmented: np.ndarray,
    volume_ids: Sequence[str],
    *,
    beneficial_threshold: float,
    replicates: int,
    seed: int,
) -> tuple[
    dict[str, float | None], dict[str, tuple[float, float] | None], list[dict[str, float | int]]
]:
    point_baseline = regression_metrics(actual, baseline, beneficial_threshold=beneficial_threshold)
    point_augmented = regression_metrics(
        actual, augmented, beneficial_threshold=beneficial_threshold
    )

    def difference(name: str, *, lower_is_better: bool = False) -> float | None:
        left, right = point_baseline[name], point_augmented[name]
        if left is None or right is None:
            return None
        return float(left) - float(right) if lower_is_better else float(right) - float(left)

    point = {
        "delta_spearman": difference("spearman"),
        "delta_mae": difference("mae", lower_is_better=True),
        "delta_auroc": difference("auroc"),
    }
    samples: list[dict[str, float | int]] = []
    for replicate, indices in enumerate(
        complete_volume_bootstrap_indices(volume_ids, replicates=replicates, seed=seed)
    ):
        left = regression_metrics(
            actual[indices], baseline[indices], beneficial_threshold=beneficial_threshold
        )
        right = regression_metrics(
            actual[indices], augmented[indices], beneficial_threshold=beneficial_threshold
        )
        row: dict[str, float | int] = {
            "replicate": replicate,
            "delta_mae": float(left["mae"]) - float(right["mae"]),
        }
        if left["spearman"] is not None and right["spearman"] is not None:
            row["delta_spearman"] = float(right["spearman"]) - float(left["spearman"])
        if left["auroc"] is not None and right["auroc"] is not None:
            row["delta_auroc"] = float(right["auroc"]) - float(left["auroc"])
        samples.append(row)
    intervals = {
        name: percentile_interval([float(row[name]) for row in samples if name in row])
        for name in point
    }
    return point, intervals, samples


def bootstrap_statistic(
    records: Sequence[Mapping[str, object]],
    volume_ids: Sequence[str],
    statistic: Callable[[Sequence[Mapping[str, object]]], float | None],
    *,
    replicates: int,
    seed: int,
) -> tuple[tuple[float, float] | None, list[float]]:
    values: list[float] = []
    for indices in complete_volume_bootstrap_indices(volume_ids, replicates=replicates, seed=seed):
        result = statistic([records[index] for index in indices])
        if result is not None and np.isfinite(result):
            values.append(float(result))
    return percentile_interval(values), values
