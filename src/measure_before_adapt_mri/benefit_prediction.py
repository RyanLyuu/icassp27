"""Stage-I heterogeneity and Stage-II/III leave-one-shift-family-out analysis."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import rankdata, spearmanr

from measure_before_adapt_mri.benefit import BenefitObservation, validate_benefit_observations

__all__ = [
    "BenefitStudyConfig",
    "analyze_benefit_study",
    "analyze_delta_psnr_prediction",
    "evaluate_benefit_heterogeneity",
    "leave_one_shift_family_out",
]


@dataclass(frozen=True, slots=True)
class BenefitStudyConfig:
    """Development-locked thresholds for the staged go/no-go design."""

    worthwhile_benefit: float = 0.01
    harmful_benefit: float = -0.01
    ridge_penalty: float = 1.0
    stage1_minimum_volumes_per_condition: int = 8
    stage1_minimum_within_condition_sd: float = 0.02
    stage1_minimum_harmful_fraction: float = 0.10
    stage1_minimum_worthwhile_fraction: float = 0.10
    stage1_minimum_eligible_conditions: int = 1
    stage1_worthwhile_delta_psnr_db: float = 0.01
    stage1_harmful_delta_psnr_db: float = -0.01
    stage2_minimum_mean_spearman: float = 0.25
    stage2_minimum_spearman_gain_over_best_baseline: float = 0.05

    def __post_init__(self) -> None:
        finite_fields = (
            "worthwhile_benefit",
            "harmful_benefit",
            "ridge_penalty",
            "stage1_minimum_within_condition_sd",
            "stage1_minimum_harmful_fraction",
            "stage1_minimum_worthwhile_fraction",
            "stage1_worthwhile_delta_psnr_db",
            "stage1_harmful_delta_psnr_db",
            "stage2_minimum_mean_spearman",
            "stage2_minimum_spearman_gain_over_best_baseline",
        )
        for field in finite_fields:
            if not math.isfinite(float(getattr(self, field))):
                raise ValueError(f"{field} must be finite")
        if self.harmful_benefit >= self.worthwhile_benefit:
            raise ValueError("harmful_benefit must be below worthwhile_benefit")
        if self.stage1_harmful_delta_psnr_db >= self.stage1_worthwhile_delta_psnr_db:
            raise ValueError("stage1_harmful_delta_psnr_db must be below its worthwhile threshold")
        if self.ridge_penalty < 0.0:
            raise ValueError("ridge_penalty must be nonnegative")
        for field in (
            "stage1_minimum_volumes_per_condition",
            "stage1_minimum_eligible_conditions",
        ):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        for field in (
            "stage1_minimum_harmful_fraction",
            "stage1_minimum_worthwhile_fraction",
        ):
            if not 0.0 <= getattr(self, field) <= 1.0:
                raise ValueError(f"{field} must lie in [0, 1]")


@dataclass(frozen=True, slots=True)
class _Ridge:
    names: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray

    def predict(self, rows: tuple[BenefitObservation, ...]) -> np.ndarray:
        matrix = _feature_matrix(rows, self.names)
        standardized = (matrix - self.mean) / self.scale
        design = np.column_stack((np.ones(len(rows)), standardized))
        return design @ self.coefficients


def _feature_names(rows: tuple[BenefitObservation, ...], prefixes: tuple[str, ...]) -> tuple[str, ...]:
    names = tuple(sorted(rows[0].features))
    selected = tuple(name for name in names if name.startswith(prefixes))
    if not selected:
        raise ValueError(f"no features matched prefixes {prefixes}")
    return selected


def _feature_matrix(rows: tuple[BenefitObservation, ...], names: tuple[str, ...]) -> np.ndarray:
    return np.asarray([[row.features[name] for name in names] for row in rows], dtype=np.float64)


def _targets(rows: tuple[BenefitObservation, ...]) -> np.ndarray:
    return np.asarray([row.relative_nmse_benefit for row in rows], dtype=np.float64)


def _fit_ridge(
    rows: tuple[BenefitObservation, ...],
    names: tuple[str, ...],
    targets: np.ndarray,
    penalty: float,
) -> _Ridge:
    matrix = _feature_matrix(rows, names)
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    standardized = (matrix - mean) / scale
    design = np.column_stack((np.ones(len(rows)), standardized))
    regularizer = np.eye(design.shape[1], dtype=np.float64) * penalty
    regularizer[0, 0] = 0.0
    coefficients = np.linalg.pinv(design.T @ design + regularizer) @ design.T @ targets
    return _Ridge(names=names, mean=mean, scale=scale, coefficients=coefficients)


def _fit_scalar_ridge(train_values: np.ndarray, targets: np.ndarray, penalty: float) -> tuple[float, float, np.ndarray]:
    mean = float(train_values.mean())
    scale = float(train_values.std()) or 1.0
    design = np.column_stack((np.ones(len(train_values)), (train_values - mean) / scale))
    regularizer = np.diag([0.0, penalty])
    coefficients = np.linalg.pinv(design.T @ design + regularizer) @ design.T @ targets
    return mean, scale, coefficients


def _predict_scalar(values: np.ndarray, fitted: tuple[float, float, np.ndarray]) -> np.ndarray:
    mean, scale, coefficients = fitted
    return np.column_stack((np.ones(len(values)), (values - mean) / scale)) @ coefficients


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    ranks = rankdata(scores, method="average")
    positive_rank_sum = float(ranks[labels].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _regression_metrics(actual: np.ndarray, predicted: np.ndarray, worthwhile: float) -> dict[str, object]:
    if len(actual) < 2 or np.std(actual) <= 1e-12 or np.std(predicted) <= 1e-12:
        spearman = None
    else:
        spearman = float(spearmanr(actual, predicted).statistic)
    return {
        "n": len(actual),
        "mae": float(np.mean(np.abs(predicted - actual))),
        "rmse": float(np.sqrt(np.mean((predicted - actual) ** 2))),
        "spearman": spearman,
        "worthwhile_auroc": _auroc(actual > worthwhile, predicted),
    }


def _bootstrap_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    volume_ids: tuple[str, ...],
    worthwhile: float,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, object]:
    """Return percentile CIs while resampling complete volumes."""

    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive")
    unique_volume_ids, indices_by_volume = _bootstrap_groups(volume_ids)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {"mae": [], "rmse": [], "spearman": [], "worthwhile_auroc": []}
    for _ in range(n_bootstrap):
        sampled_ids = rng.choice(unique_volume_ids, size=len(unique_volume_ids), replace=True)
        sample_indices = np.concatenate([indices_by_volume[value] for value in sampled_ids])
        metrics = _regression_metrics(actual[sample_indices], predicted[sample_indices], worthwhile)
        for name in samples:
            value = metrics[name]
            if value is not None:
                samples[name].append(float(value))
    confidence_intervals: dict[str, list[float] | None] = {}
    for name, values in samples.items():
        confidence_intervals[name] = (
            [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
            if values
            else None
        )
    return {
        "method": "volume_bootstrap_percentile",
        "n_bootstrap": n_bootstrap,
        "confidence_level": 0.95,
        "seed": seed,
        "ci95": confidence_intervals,
    }


def _bootstrap_groups(
    volume_ids: tuple[str, ...],
) -> tuple[tuple[str, ...], dict[str, np.ndarray]]:
    unique_volume_ids = tuple(sorted(set(volume_ids)))
    if len(unique_volume_ids) < 2:
        raise ValueError("bootstrap confidence intervals require at least two volumes")
    indices_by_volume = {
        volume_id: np.asarray(
            [index for index, value in enumerate(volume_ids) if value == volume_id],
            dtype=np.int64,
        )
        for volume_id in unique_volume_ids
    }
    return unique_volume_ids, indices_by_volume


def _paired_bootstrap_comparison(
    actual: np.ndarray,
    baseline_prediction: np.ndarray,
    augmented_prediction: np.ndarray,
    volume_ids: tuple[str, ...],
    worthwhile: float,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, object]:
    """Compare nested predictors on identical volume bootstrap samples."""

    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive")
    unique_volume_ids, indices_by_volume = _bootstrap_groups(volume_ids)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {
        "mae_gain": [],
        "spearman_gain": [],
        "worthwhile_auroc_gain": [],
    }
    for _ in range(n_bootstrap):
        sampled_ids = rng.choice(unique_volume_ids, size=len(unique_volume_ids), replace=True)
        sample_indices = np.concatenate([indices_by_volume[value] for value in sampled_ids])
        baseline = _regression_metrics(
            actual[sample_indices], baseline_prediction[sample_indices], worthwhile
        )
        augmented = _regression_metrics(
            actual[sample_indices], augmented_prediction[sample_indices], worthwhile
        )
        samples["mae_gain"].append(float(baseline["mae"]) - float(augmented["mae"]))
        if baseline["spearman"] is not None and augmented["spearman"] is not None:
            samples["spearman_gain"].append(
                float(augmented["spearman"]) - float(baseline["spearman"])
            )
        if baseline["worthwhile_auroc"] is not None and augmented["worthwhile_auroc"] is not None:
            samples["worthwhile_auroc_gain"].append(
                float(augmented["worthwhile_auroc"])
                - float(baseline["worthwhile_auroc"])
            )
    confidence_intervals = {
        name: (
            [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
            if values
            else None
        )
        for name, values in samples.items()
    }
    return {
        "method": "paired_volume_bootstrap_percentile",
        "n_bootstrap": n_bootstrap,
        "confidence_level": 0.95,
        "seed": seed,
        "ci95": confidence_intervals,
    }


def _delta_psnr_targets(rows: tuple[BenefitObservation, ...]) -> np.ndarray:
    return np.asarray([row.delta_psnr_db for row in rows], dtype=np.float64)


def _volume_folds(rows: tuple[BenefitObservation, ...], n_splits: int) -> tuple[np.ndarray, ...]:
    if n_splits < 2:
        raise ValueError("n_splits must be at least two")
    volume_ids = sorted({row.volume_id for row in rows})
    if len(volume_ids) < n_splits:
        raise ValueError("n_splits cannot exceed the number of unique volumes")
    assignments = {volume_id: index % n_splits for index, volume_id in enumerate(volume_ids)}
    return tuple(
        np.asarray(
            [index for index, row in enumerate(rows) if assignments[row.volume_id] == fold],
            dtype=np.int64,
        )
        for fold in range(n_splits)
    )


def analyze_delta_psnr_prediction(
    observations: tuple[BenefitObservation, ...] | list[BenefitObservation],
    config: BenefitStudyConfig | None = None,
    *,
    n_splits: int = 5,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 20260829,
) -> dict[str, object]:
    """Evaluate pre-TTA feature controls against volume-level delta PSNR.

    Every fold holds out complete volume IDs.  The target is deliberately PSNR-only;
    SSIM and NMSE remain available in the ledger for auxiliary analysis.
    """

    settings = config or BenefitStudyConfig()
    rows = validate_benefit_observations(observations)
    if len(rows) < n_splits:
        raise ValueError("delta-PSNR prediction requires at least n_splits observations")
    names = tuple(sorted(rows[0].features))
    groups = {
        "acquisition_only": tuple(name for name in names if name.startswith("acq_")),
        "initial_quality_only": tuple(name for name in names if name.startswith("image_")),
        "measurement_only": tuple(name for name in names if name.startswith("probe_")),
        "acquisition_plus_initial": tuple(
            name for name in names if name.startswith(("acq_", "image_"))
        ),
        "initial_plus_measurement": tuple(
            name for name in names if name.startswith(("image_", "probe_"))
        ),
        "all_features": names,
    }
    if any(not selected for selected in groups.values()):
        raise ValueError("ledger is missing one or more pre-TTA feature groups")
    targets = _delta_psnr_targets(rows)
    folds = _volume_folds(rows, n_splits)
    model_reports: dict[str, object] = {}
    prediction_vectors: dict[str, np.ndarray] = {}
    for model_name, feature_names in groups.items():
        predictions = np.full(len(rows), np.nan, dtype=np.float64)
        fold_reports: list[dict[str, object]] = []
        for fold, test_indices in enumerate(folds):
            train_indices = np.concatenate(
                [indices for index, indices in enumerate(folds) if index != fold]
            )
            train_rows = tuple(rows[index] for index in train_indices)
            test_rows = tuple(rows[index] for index in test_indices)
            fitted = _fit_ridge(
                train_rows,
                feature_names,
                targets[train_indices],
                settings.ridge_penalty,
            )
            fold_prediction = fitted.predict(test_rows)
            predictions[test_indices] = fold_prediction
            fold_reports.append(
                {
                    "fold": fold,
                    "n_train_volumes": len(train_rows),
                    "n_test_volumes": len(test_rows),
                    "metrics": _regression_metrics(
                        targets[test_indices],
                        fold_prediction,
                        settings.stage1_worthwhile_delta_psnr_db,
                    ),
                }
            )
        if not np.isfinite(predictions).all():
            raise RuntimeError(f"incomplete cross-validation predictions for {model_name}")
        prediction_vectors[model_name] = predictions
        model_reports[model_name] = {
            "model": "ridge",
            "n_features": len(feature_names),
            "feature_names": feature_names,
            "folds": fold_reports,
            "pooled": _regression_metrics(
                targets,
                predictions,
                settings.stage1_worthwhile_delta_psnr_db,
            ),
            "bootstrap": _bootstrap_metrics(
                targets,
                predictions,
                tuple(row.volume_id for row in rows),
                settings.stage1_worthwhile_delta_psnr_db,
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed,
            ),
        }
    initial_report = model_reports["initial_quality_only"]["pooled"]
    initial_measurement_report = model_reports["initial_plus_measurement"]["pooled"]
    initial_prediction = prediction_vectors["initial_quality_only"]
    initial_measurement_prediction = prediction_vectors["initial_plus_measurement"]
    return {
        "target": "delta_psnr_db",
        "worthwhile_threshold_db": settings.stage1_worthwhile_delta_psnr_db,
        "n_volumes": len(rows),
        "n_splits": n_splits,
        "n_bootstrap": n_bootstrap,
        "bootstrap_seed": bootstrap_seed,
        "volume_level_folds": True,
        "models": model_reports,
        "primary_comparison": {
            "null": "measurement adds no information beyond initial features",
            "baseline": "initial_quality_only",
            "augmented": "initial_plus_measurement",
            "point_difference": {
                "mae_gain": float(initial_report["mae"])
                - float(initial_measurement_report["mae"]),
                "spearman_gain": (
                    float(initial_measurement_report["spearman"])
                    - float(initial_report["spearman"])
                    if initial_report["spearman"] is not None
                    and initial_measurement_report["spearman"] is not None
                    else None
                ),
                "worthwhile_auroc_gain": (
                    float(initial_measurement_report["worthwhile_auroc"])
                    - float(initial_report["worthwhile_auroc"])
                    if initial_report["worthwhile_auroc"] is not None
                    and initial_measurement_report["worthwhile_auroc"] is not None
                    else None
                ),
            },
            "paired_bootstrap": _paired_bootstrap_comparison(
                targets,
                initial_prediction,
                initial_measurement_prediction,
                tuple(row.volume_id for row in rows),
                settings.stage1_worthwhile_delta_psnr_db,
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed,
            ),
        },
    }


def _policy_metrics(
    rows: tuple[BenefitObservation, ...],
    predicted: np.ndarray,
    config: BenefitStudyConfig,
) -> dict[str, object]:
    actual = _targets(rows)
    selected = predicted > config.worthwhile_benefit
    selected_count = int(selected.sum())
    deployed_nmse = np.asarray(
        [row.adapted.nmse if use_tta else row.baseline.nmse for row, use_tta in zip(rows, selected, strict=True)]
    )
    deployed_psnr = np.asarray(
        [row.adapted.psnr_db if use_tta else row.baseline.psnr_db for row, use_tta in zip(rows, selected, strict=True)]
    )
    policy_benefit = np.where(selected, actual, 0.0)
    harmful_selected = int(np.sum(selected & (actual < config.harmful_benefit)))
    return {
        "adaptation_coverage": float(selected.mean()),
        "selected_count": selected_count,
        "harmful_selected_count": harmful_selected,
        "harm_rate_among_adapted": (
            float(harmful_selected / selected_count) if selected_count else None
        ),
        "mean_deployed_nmse": float(deployed_nmse.mean()),
        "mean_deployed_psnr_db": float(deployed_psnr.mean()),
        "mean_realized_relative_nmse_benefit": float(policy_benefit.mean()),
        "adaptation_seconds": float(
            sum(row.adaptation_seconds for row, use_tta in zip(rows, selected, strict=True) if use_tta)
        ),
    }


def evaluate_benefit_heterogeneity(
    observations: tuple[BenefitObservation, ...] | list[BenefitObservation],
    config: BenefitStudyConfig,
) -> dict[str, object]:
    rows = validate_benefit_observations(observations)
    # Stage I is a descriptive within-condition check.  Predictor roles are
    # reserved for later held-out prediction and must not discard observations here.
    development = rows
    conditions: dict[str, object] = {}
    eligible_count = 0
    for condition in sorted({row.condition_id for row in development}):
        group = tuple(row for row in development if row.condition_id == condition)
        values = np.asarray([row.delta_psnr_db for row in group], dtype=np.float64)
        harmful_fraction = float(np.mean(values < config.stage1_harmful_delta_psnr_db))
        worthwhile_fraction = float(np.mean(values > config.stage1_worthwhile_delta_psnr_db))
        standard_deviation = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        eligible = (
            len(group) >= config.stage1_minimum_volumes_per_condition
            and standard_deviation >= config.stage1_minimum_within_condition_sd
            and harmful_fraction >= config.stage1_minimum_harmful_fraction
            and worthwhile_fraction >= config.stage1_minimum_worthwhile_fraction
        )
        eligible_count += int(eligible)
        conditions[condition] = {
            "shift_family": group[0].shift_family,
            "n_volumes": len(group),
            "mean": float(values.mean()),
            "sd": standard_deviation,
            "q10": float(np.quantile(values, 0.10)),
            "q50": float(np.quantile(values, 0.50)),
            "q90": float(np.quantile(values, 0.90)),
            "harmful_fraction": harmful_fraction,
            "worthwhile_fraction": worthwhile_fraction,
            "eligible": eligible,
        }
    return {
        "decision": "go" if eligible_count >= config.stage1_minimum_eligible_conditions else "no_go",
        "eligible_condition_count": eligible_count,
        "required_eligible_condition_count": config.stage1_minimum_eligible_conditions,
        "conditions": conditions,
    }


def _fold_predictions(
    train: tuple[BenefitObservation, ...],
    test: tuple[BenefitObservation, ...],
    config: BenefitStudyConfig,
) -> dict[str, np.ndarray]:
    targets = _targets(train)
    groups = {
        "acquisition_only": _feature_names(train, ("acq_",)),
        "image_only": _feature_names(train, ("image_",)),
        "simple_probe": ("probe_relative_l2",),
        "measurement_grounded": tuple(sorted(train[0].features)),
    }
    predictions = {
        name: _fit_ridge(train, names, targets, config.ridge_penalty).predict(test)
        for name, names in groups.items()
    }

    # OOD severity is a scalar distance to the known-shift training centroid.
    ood_names = _feature_names(train, ("acq_", "image_"))
    train_matrix = _feature_matrix(train, ood_names)
    test_matrix = _feature_matrix(test, ood_names)
    center = train_matrix.mean(axis=0)
    scale = np.where(train_matrix.std(axis=0) > 1e-12, train_matrix.std(axis=0), 1.0)
    train_ood = np.sqrt(np.mean(((train_matrix - center) / scale) ** 2, axis=1))
    test_ood = np.sqrt(np.mean(((test_matrix - center) / scale) ** 2, axis=1))
    predictions["ood_score"] = _predict_scalar(
        test_ood, _fit_scalar_ridge(train_ood, targets, config.ridge_penalty)
    )

    # A learned no-GT quality estimator predicts baseline error, then uses only
    # that scalar estimate to predict incremental benefit.
    all_names = tuple(sorted(train[0].features))
    log_baseline_nmse = np.log(np.asarray([row.baseline.nmse for row in train]))
    quality_model = _fit_ridge(train, all_names, log_baseline_nmse, config.ridge_penalty)
    train_quality = quality_model.predict(train)
    test_quality = quality_model.predict(test)
    predictions["learned_initial_quality"] = _predict_scalar(
        test_quality, _fit_scalar_ridge(train_quality, targets, config.ridge_penalty)
    )

    # Analysis-only upper control: even true initial quality is not the target.
    train_oracle_quality = np.log(np.asarray([row.baseline.nmse for row in train]))
    test_oracle_quality = np.log(np.asarray([row.baseline.nmse for row in test]))
    predictions["oracle_initial_quality"] = _predict_scalar(
        test_oracle_quality,
        _fit_scalar_ridge(train_oracle_quality, targets, config.ridge_penalty),
    )
    return predictions


def leave_one_shift_family_out(
    observations: tuple[BenefitObservation, ...] | list[BenefitObservation],
    config: BenefitStudyConfig,
) -> dict[str, object]:
    rows = validate_benefit_observations(observations)
    held_families = sorted(
        {row.shift_family for row in rows if row.predictor_role == "predictor_test"}
    )
    if len(held_families) < 2:
        raise ValueError("LOSO requires predictor_test observations from at least two shift families")
    folds: dict[str, object] = {}
    pooled: dict[str, list[float]] = {}
    pooled_actual: list[float] = []
    pooled_rows: list[BenefitObservation] = []
    for held in held_families:
        train = tuple(
            row
            for row in rows
            if row.predictor_role == "predictor_train" and row.shift_family != held
        )
        test = tuple(
            row
            for row in rows
            if row.predictor_role == "predictor_test" and row.shift_family == held
        )
        if len(train) < 3 or len(test) < 2:
            raise ValueError(f"held family {held!r} has insufficient train/test observations")
        overlap = {row.volume_id for row in train} & {row.volume_id for row in test}
        if overlap:
            raise ValueError(
                f"volume leakage in held family {held!r}: {sorted(overlap)[:5]}"
            )
        prediction_sets = _fold_predictions(train, test, config)
        actual = _targets(test)
        fold_models = {}
        for name, predicted in prediction_sets.items():
            fold_models[name] = {
                "prediction": _regression_metrics(
                    actual, predicted, config.worthwhile_benefit
                ),
                "selective_policy": _policy_metrics(test, predicted, config),
            }
            pooled.setdefault(name, []).extend(predicted.tolist())
        oracle_prediction = actual.copy()
        always_prediction = np.full_like(actual, np.inf)
        never_prediction = np.full_like(actual, -np.inf)
        folds[held] = {
            "n_train": len(train),
            "n_test": len(test),
            "models": fold_models,
            "policies": {
                "always_tta": _policy_metrics(test, always_prediction, config),
                "never_tta": _policy_metrics(test, never_prediction, config),
                "oracle": _policy_metrics(test, oracle_prediction, config),
            },
        }
        pooled_actual.extend(actual.tolist())
        pooled_rows.extend(test)

    all_actual = np.asarray(pooled_actual, dtype=np.float64)
    all_rows = tuple(pooled_rows)
    pooled_models = {}
    for name, values in pooled.items():
        predicted = np.asarray(values, dtype=np.float64)
        policy = _policy_metrics(all_rows, predicted, config)
        oracle_policy = _policy_metrics(all_rows, all_actual, config)
        policy["oracle_gap_mean_relative_nmse_benefit"] = (
            oracle_policy["mean_realized_relative_nmse_benefit"]
            - policy["mean_realized_relative_nmse_benefit"]
        )
        pooled_models[name] = {
            "prediction": _regression_metrics(
                all_actual, predicted, config.worthwhile_benefit
            ),
            "selective_policy": policy,
        }
    return {
        "folds": folds,
        "pooled": {
            "n": len(all_rows),
            "models": pooled_models,
            "policies": {
                "always_tta": _policy_metrics(
                    all_rows, np.full_like(all_actual, np.inf), config
                ),
                "never_tta": _policy_metrics(
                    all_rows, np.full_like(all_actual, -np.inf), config
                ),
                "oracle": _policy_metrics(all_rows, all_actual, config),
            },
        },
    }


def analyze_benefit_study(
    observations: tuple[BenefitObservation, ...] | list[BenefitObservation],
    config: BenefitStudyConfig | None = None,
) -> dict[str, object]:
    settings = config or BenefitStudyConfig()
    rows = validate_benefit_observations(observations)
    stage1 = evaluate_benefit_heterogeneity(rows, settings)
    report: dict[str, object] = {
        "schema_version": 1,
        "study": "measure_before_you_adapt_mri",
        "config": asdict(settings),
        "stage1_heterogeneity": stage1,
    }
    if stage1["decision"] != "go":
        report["stage2_prediction"] = {
            "decision": "not_run",
            "reason": "stage1_no_go",
        }
        return report
    if len({row.shift_family for row in rows}) < 2:
        report["stage2_prediction"] = {
            "decision": "not_run",
            "reason": "requires_at_least_two_shift_families",
        }
        return report
    loso = leave_one_shift_family_out(rows, settings)
    models = loso["pooled"]["models"]  # type: ignore[index]
    baseline_names = (
        "acquisition_only",
        "image_only",
        "simple_probe",
        "ood_score",
        "learned_initial_quality",
        "oracle_initial_quality",
    )
    folds = loso["folds"]  # type: ignore[index]

    def mean_fold_spearman(model_name: str) -> float | None:
        values = [
            fold["models"][model_name]["prediction"]["spearman"]
            for fold in folds.values()
            if fold["models"][model_name]["prediction"]["spearman"] is not None
        ]
        return float(np.mean(values)) if values else None

    full_spearman = mean_fold_spearman("measurement_grounded")
    baseline_fold_spearman = {
        name: mean_fold_spearman(name) for name in baseline_names
    }
    available_baselines = [
        value for value in baseline_fold_spearman.values() if value is not None
    ]
    best_baseline = max(available_baselines) if available_baselines else -1.0
    passes = (
        full_spearman is not None
        and full_spearman >= settings.stage2_minimum_mean_spearman
        and full_spearman - best_baseline
        >= settings.stage2_minimum_spearman_gain_over_best_baseline
    )
    report["stage2_prediction"] = {
        "decision": "go" if passes else "no_go",
        "measurement_grounded_mean_fold_spearman": full_spearman,
        "best_baseline_mean_fold_spearman": best_baseline,
        "baseline_mean_fold_spearman": baseline_fold_spearman,
        "measurement_grounded_pooled_spearman": models["measurement_grounded"][
            "prediction"
        ]["spearman"],  # type: ignore[index]
        "loso": loso,
    }
    return report
