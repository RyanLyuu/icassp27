"""Prespecified fixed-seed, acquisition-volume inference for SafeTTA-MRI.

The confirmatory unit is an acquisition volume. The three named training seeds are fixed,
prespecified algorithmic replicates rather than a sample from a training-seed population.
Technical mask repetitions are averaged with equal weight *before* a method contrast is
formed, conditions are then averaged with equal weight, and training seeds are averaged
within each volume before confirmatory uncertainty is estimated by resampling volumes only.
Per-seed estimates remain descriptive diagnostics.

This module intentionally rejects slice rows, implicit dropping of incomplete cells, and
an independently supplied ``split_seed``. The measurement split is deterministically
derived from ``(volume_id, condition_id, mask_seed)`` by the experiment protocol.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

ANALYSIS_VERSION = "3.0.0"
FIXED_SEED_BOOTSTRAP_SCHEME = (
    "volume-only resampling after averaging fixed prespecified training seeds"
)
FIXED_SEED_INFERENTIAL_POPULATION = (
    "acquisition-volume population conditional on the fixed prespecified training checkpoints"
)
FIXED_SEED_ROLE = "fixed_prespecified_algorithmic_replicates"
REQUIRED_COLUMNS = frozenset(
    {"volume_id", "condition_id", "mask_seed", "training_seed", "method", "nmse"}
)
PAIR_KEYS = ["volume_id", "condition_id", "mask_seed", "training_seed"]
CELL_KEYS = ["volume_id", "training_seed", "condition_id"]

__all__ = [
    "ANALYSIS_VERSION",
    "FIXED_SEED_BOOTSTRAP_SCHEME",
    "FIXED_SEED_INFERENTIAL_POPULATION",
    "FIXED_SEED_ROLE",
    "FactorialInteractionResult",
    "PairedBootstrapResult",
    "evaluate_minimum_improvement_gate",
    "evaluate_no_harm_gate",
    "factorial_interaction_log_ratios",
    "holm_adjust",
    "paired_sign_flip_pvalue",
    "paired_volume_log_ratios",
    "paired_volume_training_seed_log_ratios",
    "studentized_wild_bootstrap_pvalue",
    "summarize_factorial_interaction",
    "summarize_paired_nmse",
    "validate_metric_rows",
]


@dataclass(frozen=True, slots=True)
class PairedBootstrapResult:
    """Paired NMSE contrast conditional on fixed seeds, with volume uncertainty."""

    method: str
    reference: str
    conditions: tuple[str, ...]
    n_volumes: int
    n_training_seeds: int
    n_volume_training_seed_cells: int
    mean_log_ratio: float
    nmse_ratio: float
    relative_nmse_change: float
    ratio_ci_low: float
    ratio_ci_high: float
    ci_low: float
    ci_high: float
    confidence_level: float
    bootstrap_replicates: int
    bootstrap_scheme: str
    training_seed_role: str
    inferential_population: str
    per_training_seed_relative_nmse_change: dict[str, float]
    training_seed_estimate_range: tuple[float, float]
    training_seed_estimate_sd: float
    training_seed_limitation: str
    degradation_threshold: float
    fraction_volume_seed_cells_degradation_above_threshold: float
    fraction_degradation_ci_low: float
    fraction_degradation_ci_high: float
    p90_volume_seed_relative_nmse_change: float
    p90_relative_change_ci_low: float
    p90_relative_change_ci_high: float

    @property
    def negative_adaptation_rate(self) -> float:
        """Deprecated compatibility alias for the explicitly named degradation fraction."""

        return self.fraction_volume_seed_cells_degradation_above_threshold

    @property
    def worst_decile_relative_change(self) -> float:
        """Deprecated compatibility alias for the empirical 90th percentile."""

        return self.p90_volume_seed_relative_nmse_change

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable record using unambiguous v3 field names."""

        return asdict(self)


@dataclass(frozen=True, slots=True)
class FactorialInteractionResult:
    """Fixed-seed volume-bootstrap result for the factorial log-NMSE interaction."""

    definition: str
    conditions: tuple[str, ...]
    n_volumes: int
    n_training_seeds: int
    n_volume_training_seed_cells: int
    mean_log_nmse_interaction: float
    multiplicative_interaction: float
    log_interaction_ci_low: float
    log_interaction_ci_high: float
    multiplicative_interaction_ci_low: float
    multiplicative_interaction_ci_high: float
    confidence_level: float
    bootstrap_replicates: int
    bootstrap_scheme: str
    training_seed_role: str
    inferential_population: str
    per_training_seed_log_interaction: dict[str, float]
    training_seed_estimate_range: tuple[float, float]
    training_seed_estimate_sd: float
    training_seed_limitation: str

    @property
    def interaction_ci_low(self) -> float:
        """Deprecated compatibility alias for the log-scale lower confidence bound."""

        return self.log_interaction_ci_low

    @property
    def interaction_ci_high(self) -> float:
        """Deprecated compatibility alias for the log-scale upper confidence bound."""

        return self.log_interaction_ci_high

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable record."""

        return asdict(self)


def validate_metric_rows(metrics: pd.DataFrame) -> None:
    """Validate identifiers and values required for confirmatory inference."""

    if not isinstance(metrics, pd.DataFrame):
        raise TypeError("metrics must be a pandas.DataFrame")
    missing = sorted(REQUIRED_COLUMNS - set(metrics.columns))
    if missing:
        raise ValueError(f"metrics is missing required columns: {missing}")
    if "slice_id" in metrics.columns:
        raise ValueError("slice-level rows are forbidden; aggregate within volume first")
    if "split_seed" in metrics.columns:
        raise ValueError(
            "split_seed must not be supplied: the split is derived from "
            "(volume_id, condition_id, mask_seed)"
        )
    if metrics.empty:
        raise ValueError("metrics must contain at least one row")

    for column in ("volume_id", "condition_id", "method"):
        values = metrics[column]
        if values.isna().any() or (values.astype(str).str.strip().str.len() == 0).any():
            raise ValueError(f"{column} must contain non-empty identifiers")
    for column in ("mask_seed", "training_seed"):
        numeric = pd.to_numeric(metrics[column], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(numeric)) or not np.all(np.equal(numeric, np.floor(numeric))):
            raise ValueError(f"{column} must contain finite integers")

    nmse = pd.to_numeric(metrics["nmse"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(nmse)) or np.any(nmse <= 0.0):
        raise ValueError("nmse values must be finite and strictly positive")

    duplicate_keys = [*PAIR_KEYS, "method"]
    if metrics.duplicated(duplicate_keys, keep=False).any():
        raise ValueError(f"duplicate metric rows for keys {duplicate_keys}")


def _normalized_ids(values: Sequence[str], *, name: str) -> tuple[str, ...]:
    normalized = tuple(dict.fromkeys(str(value).strip() for value in values))
    if not normalized or any(not value for value in normalized):
        raise ValueError(f"{name} must contain at least one non-empty identifier")
    return normalized


def _normalize_seed_expectations(
    selected: pd.DataFrame,
    conditions: tuple[str, ...],
    expected_mask_seeds: Sequence[int] | Mapping[str, Sequence[int]] | None,
) -> dict[str, tuple[int, ...]]:
    if expected_mask_seeds is None:
        inferred: dict[str, tuple[int, ...]] = {}
        for condition in conditions:
            seeds = sorted(
                pd.to_numeric(selected.loc[selected["condition_id"] == condition, "mask_seed"])
                .astype(int)
                .unique()
            )
            if not seeds:
                raise ValueError(f"no mask repetitions found for condition {condition!r}")
            inferred[condition] = tuple(int(seed) for seed in seeds)
        return inferred

    if isinstance(expected_mask_seeds, Mapping):
        if set(expected_mask_seeds) != set(conditions):
            raise ValueError("expected_mask_seeds mapping must exactly cover requested conditions")
        raw = {condition: expected_mask_seeds[condition] for condition in conditions}
    else:
        raw = {condition: expected_mask_seeds for condition in conditions}

    normalized = {}
    for condition, seeds in raw.items():
        numeric = np.asarray(list(seeds), dtype=np.float64)
        if (
            numeric.ndim != 1
            or numeric.size == 0
            or not np.all(np.isfinite(numeric))
            or not np.all(np.equal(numeric, np.floor(numeric)))
        ):
            raise ValueError(f"expected mask seeds for {condition!r} must be finite integers")
        integers = tuple(int(value) for value in numeric)
        if len(integers) != len(set(integers)):
            raise ValueError(f"expected mask seeds for {condition!r} must be unique")
        normalized[condition] = tuple(sorted(integers))
    return normalized


def _balanced_method_cells(
    metrics: pd.DataFrame,
    *,
    methods: Sequence[str],
    conditions: Sequence[str],
    expected_mask_seeds: Sequence[int] | Mapping[str, Sequence[int]] | None = None,
    expected_training_seeds: Sequence[int] | None = None,
    expected_volume_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return mask-averaged NMSE after proving the full requested grid is present."""

    validate_metric_rows(metrics)
    requested_methods = _normalized_ids(methods, name="methods")
    requested_conditions = _normalized_ids(conditions, name="conditions")
    selected = metrics[
        metrics["condition_id"].astype(str).isin(requested_conditions)
        & metrics["method"].astype(str).isin(requested_methods)
    ].copy()
    present_methods = set(selected["method"].astype(str))
    if present_methods != set(requested_methods):
        raise ValueError(
            "all requested methods are required; "
            f"expected={sorted(requested_methods)}, present={sorted(present_methods)}"
        )

    if expected_volume_ids is None:
        volumes = tuple(sorted(selected["volume_id"].astype(str).unique()))
    else:
        volumes = tuple(sorted(_normalized_ids(expected_volume_ids, name="expected_volume_ids")))
    if expected_training_seeds is None:
        training_seeds = tuple(
            sorted(pd.to_numeric(selected["training_seed"]).astype(int).unique().tolist())
        )
    else:
        numeric = np.asarray(list(expected_training_seeds), dtype=np.float64)
        if (
            numeric.ndim != 1
            or numeric.size == 0
            or not np.all(np.isfinite(numeric))
            or not np.all(np.equal(numeric, np.floor(numeric)))
        ):
            raise ValueError("expected_training_seeds must contain finite integers")
        training_seeds = tuple(sorted(int(value) for value in numeric))
        if len(training_seeds) != len(set(training_seeds)):
            raise ValueError("expected_training_seeds must be unique")
    mask_seeds_by_condition = _normalize_seed_expectations(
        selected, requested_conditions, expected_mask_seeds
    )

    expected_records = [
        (volume, condition, mask_seed, training_seed, method)
        for volume in volumes
        for condition in requested_conditions
        for mask_seed in mask_seeds_by_condition[condition]
        for training_seed in training_seeds
        for method in requested_methods
    ]
    expected_index = pd.MultiIndex.from_tuples(expected_records, names=[*PAIR_KEYS, "method"])
    actual = selected.assign(
        volume_id=selected["volume_id"].astype(str),
        condition_id=selected["condition_id"].astype(str),
        mask_seed=pd.to_numeric(selected["mask_seed"]).astype(int),
        training_seed=pd.to_numeric(selected["training_seed"]).astype(int),
        method=selected["method"].astype(str),
    ).set_index([*PAIR_KEYS, "method"])["nmse"]
    unexpected = actual.index.difference(expected_index)
    missing = expected_index.difference(actual.index)
    if len(unexpected):
        preview = [tuple(item) for item in unexpected[:5]]
        raise ValueError(f"unexpected requested-design metric cells: {preview}")
    if len(missing):
        preview = [tuple(item) for item in missing[:5]]
        raise ValueError(
            "incomplete method/mask grid (including cells where both sides are absent); "
            f"missing_count={len(missing)}, examples={preview}"
        )

    complete = actual.reindex(expected_index).rename("nmse").reset_index()
    # Arithmetic NMSE means across technical repetitions precede log contrasts.
    return (
        complete.groupby([*CELL_KEYS, "method"], observed=True, sort=True)["nmse"]
        .mean()
        .unstack("method")
        .sort_index()
    )


def paired_volume_training_seed_log_ratios(
    metrics: pd.DataFrame,
    *,
    method: str,
    reference: str,
    conditions: Sequence[str],
    expected_mask_seeds: Sequence[int] | Mapping[str, Sequence[int]] | None = None,
    expected_training_seeds: Sequence[int] | None = None,
    expected_volume_ids: Sequence[str] | None = None,
) -> pd.Series:
    """Return one equal-condition-weight log NMSE ratio per volume and training seed."""

    if not method or not reference or method == reference:
        raise ValueError("method and reference must be distinct non-empty identifiers")
    requested_conditions = _normalized_ids(conditions, name="conditions")
    cells = _balanced_method_cells(
        metrics,
        methods=(method, reference),
        conditions=requested_conditions,
        expected_mask_seeds=expected_mask_seeds,
        expected_training_seeds=expected_training_seeds,
        expected_volume_ids=expected_volume_ids,
    )
    per_condition = np.log(cells[method]) - np.log(cells[reference])
    per_volume_seed = per_condition.groupby(
        ["volume_id", "training_seed"], observed=True, sort=True
    ).mean()
    per_volume_seed.name = "log_nmse_ratio"
    return per_volume_seed


def paired_volume_log_ratios(
    metrics: pd.DataFrame,
    *,
    method: str,
    reference: str,
    conditions: Sequence[str],
    expected_mask_seeds: Sequence[int] | Mapping[str, Sequence[int]] | None = None,
    expected_training_seeds: Sequence[int] | None = None,
    expected_volume_ids: Sequence[str] | None = None,
) -> pd.Series:
    """Compatibility view with training seeds averaged within each volume."""

    crossed = paired_volume_training_seed_log_ratios(
        metrics,
        method=method,
        reference=reference,
        conditions=conditions,
        expected_mask_seeds=expected_mask_seeds,
        expected_training_seeds=expected_training_seeds,
        expected_volume_ids=expected_volume_ids,
    )
    result = crossed.groupby("volume_id", observed=True, sort=True).mean()
    result.name = "log_nmse_ratio"
    return result


def factorial_interaction_log_ratios(
    metrics: pd.DataFrame,
    *,
    conditions: Sequence[str],
    expected_mask_seeds: Sequence[int] | Mapping[str, Sequence[int]] | None = None,
    expected_training_seeds: Sequence[int] | None = None,
    expected_volume_ids: Sequence[str] | None = None,
) -> pd.Series:
    """Return ``(P-B5) - (B4-B3)`` log-NMSE interactions per volume and seed."""

    requested_conditions = _normalized_ids(conditions, name="conditions")
    cells = _balanced_method_cells(
        metrics,
        methods=("B3", "B4", "B5", "P"),
        conditions=requested_conditions,
        expected_mask_seeds=expected_mask_seeds,
        expected_training_seeds=expected_training_seeds,
        expected_volume_ids=expected_volume_ids,
    )
    per_condition = (np.log(cells["P"]) - np.log(cells["B5"])) - (
        np.log(cells["B4"]) - np.log(cells["B3"])
    )
    result = per_condition.groupby(["volume_id", "training_seed"], observed=True, sort=True).mean()
    result.name = "log_nmse_factorial_interaction"
    return result


def _contrast_matrix(values: pd.Series) -> tuple[np.ndarray, tuple[str, ...], tuple[int, ...]]:
    if not isinstance(values.index, pd.MultiIndex) or values.index.names != [
        "volume_id",
        "training_seed",
    ]:
        raise ValueError("contrast must be indexed by (volume_id, training_seed)")
    wide = values.unstack("training_seed").sort_index(axis=0).sort_index(axis=1)
    if wide.isna().any().any():
        raise ValueError("volume-by-training-seed contrast matrix must be complete")
    matrix = wide.to_numpy(dtype=np.float64)
    if matrix.shape[0] < 2:
        raise ValueError("volume inference requires at least two acquisition-volume analysis units")
    if matrix.shape[1] < 2:
        raise ValueError("fixed-seed inference requires at least two training-seed replicates")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("contrast values must be finite")
    return (
        matrix,
        tuple(str(value) for value in wide.index),
        tuple(int(value) for value in wide.columns),
    )


def _validate_inference_options(
    bootstrap_replicates: int, confidence_level: float, degradation_threshold: float
) -> None:
    if (
        isinstance(bootstrap_replicates, bool)
        or not isinstance(bootstrap_replicates, (int, np.integer))
        or bootstrap_replicates < 100
    ):
        raise ValueError("bootstrap_replicates must be an integer of at least 100")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")
    if degradation_threshold < 0.0:
        raise ValueError("degradation_threshold must be nonnegative")


def _fixed_seed_volume_bootstrap(
    matrix: np.ndarray,
    *,
    bootstrap_replicates: int,
    confidence_level: float,
    degradation_threshold: float,
    seed: int,
) -> dict[str, np.ndarray]:
    """Resample independent volumes while retaining every fixed seed in each draw."""

    rng = np.random.default_rng(seed)
    n_volumes, _ = matrix.shape
    mean_log = np.empty(bootstrap_replicates, dtype=np.float64)
    degradation_fraction = np.empty(bootstrap_replicates, dtype=np.float64)
    p90_relative = np.empty(bootstrap_replicates, dtype=np.float64)
    chunk_size = min(256, bootstrap_replicates)
    relative = np.expm1(matrix)
    for start in range(0, bootstrap_replicates, chunk_size):
        stop = min(start + chunk_size, bootstrap_replicates)
        count = stop - start
        volume_indices = rng.integers(0, n_volumes, size=(count, n_volumes))
        log_sample = matrix[volume_indices]
        relative_sample = relative[volume_indices]
        mean_log[start:stop] = log_sample.mean(axis=(1, 2))
        degradation_fraction[start:stop] = (relative_sample > degradation_threshold).mean(
            axis=(1, 2)
        )
        p90_relative[start:stop] = np.quantile(relative_sample, 0.90, axis=(1, 2))
    alpha = 1.0 - confidence_level
    quantiles = [alpha / 2.0, 1.0 - alpha / 2.0]
    return {
        "mean_log_ci": np.quantile(mean_log, quantiles),
        "degradation_fraction_ci": np.quantile(degradation_fraction, quantiles),
        "p90_relative_ci": np.quantile(p90_relative, quantiles),
    }


def _training_seed_summary(
    matrix: np.ndarray, seeds: tuple[int, ...], *, transform: str
) -> tuple[dict[str, float], tuple[float, float], float, str]:
    per_seed_log = matrix.mean(axis=0)
    estimates = np.expm1(per_seed_log) if transform == "relative" else per_seed_log
    result = {str(seed): float(value) for seed, value in zip(seeds, estimates, strict=True)}
    return (
        result,
        (float(estimates.min()), float(estimates.max())),
        float(np.std(estimates, ddof=1)),
        f"The {len(seeds)} named training seeds are fixed prespecified algorithmic "
        "replicates. Confirmatory inference is conditional on these checkpoints; the "
        "per-seed range and SD are descriptive and do not estimate a training-seed "
        "population.",
    )


def summarize_paired_nmse(
    metrics: pd.DataFrame,
    *,
    method: str,
    reference: str,
    conditions: Sequence[str],
    bootstrap_replicates: int = 10_000,
    confidence_level: float = 0.95,
    negative_adaptation_threshold: float = 0.10,
    seed: int = 20270818,
    expected_mask_seeds: Sequence[int] | Mapping[str, Sequence[int]] | None = None,
    expected_training_seeds: Sequence[int] | None = None,
    expected_volume_ids: Sequence[str] | None = None,
) -> PairedBootstrapResult:
    """Summarize a paired contrast using fixed-seed, volume-only inference."""

    _validate_inference_options(
        bootstrap_replicates, confidence_level, negative_adaptation_threshold
    )
    requested_conditions = _normalized_ids(conditions, name="conditions")
    contrast = paired_volume_training_seed_log_ratios(
        metrics,
        method=method,
        reference=reference,
        conditions=requested_conditions,
        expected_mask_seeds=expected_mask_seeds,
        expected_training_seeds=expected_training_seeds,
        expected_volume_ids=expected_volume_ids,
    )
    matrix, volumes, seeds = _contrast_matrix(contrast)
    bootstrap = _fixed_seed_volume_bootstrap(
        matrix,
        bootstrap_replicates=int(bootstrap_replicates),
        confidence_level=confidence_level,
        degradation_threshold=negative_adaptation_threshold,
        seed=seed,
    )
    mean_log = float(matrix.mean())
    log_ci = bootstrap["mean_log_ci"]
    ratio_ci = np.exp(log_ci)
    relative = np.expm1(matrix)
    per_seed, seed_range, seed_sd, limitation = _training_seed_summary(
        matrix, seeds, transform="relative"
    )
    fraction_ci = bootstrap["degradation_fraction_ci"]
    p90_ci = bootstrap["p90_relative_ci"]
    return PairedBootstrapResult(
        method=method,
        reference=reference,
        conditions=requested_conditions,
        n_volumes=len(volumes),
        n_training_seeds=len(seeds),
        n_volume_training_seed_cells=int(matrix.size),
        mean_log_ratio=mean_log,
        nmse_ratio=float(np.exp(mean_log)),
        relative_nmse_change=float(np.expm1(mean_log)),
        ratio_ci_low=float(ratio_ci[0]),
        ratio_ci_high=float(ratio_ci[1]),
        ci_low=float(np.expm1(log_ci[0])),
        ci_high=float(np.expm1(log_ci[1])),
        confidence_level=float(confidence_level),
        bootstrap_replicates=int(bootstrap_replicates),
        bootstrap_scheme=FIXED_SEED_BOOTSTRAP_SCHEME,
        training_seed_role=FIXED_SEED_ROLE,
        inferential_population=FIXED_SEED_INFERENTIAL_POPULATION,
        per_training_seed_relative_nmse_change=per_seed,
        training_seed_estimate_range=seed_range,
        training_seed_estimate_sd=seed_sd,
        training_seed_limitation=limitation,
        degradation_threshold=float(negative_adaptation_threshold),
        fraction_volume_seed_cells_degradation_above_threshold=float(
            np.mean(relative > negative_adaptation_threshold)
        ),
        fraction_degradation_ci_low=float(fraction_ci[0]),
        fraction_degradation_ci_high=float(fraction_ci[1]),
        p90_volume_seed_relative_nmse_change=float(np.quantile(relative, 0.90)),
        p90_relative_change_ci_low=float(p90_ci[0]),
        p90_relative_change_ci_high=float(p90_ci[1]),
    )


def summarize_factorial_interaction(
    metrics: pd.DataFrame,
    *,
    conditions: Sequence[str],
    bootstrap_replicates: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 20270818,
    expected_mask_seeds: Sequence[int] | Mapping[str, Sequence[int]] | None = None,
    expected_training_seeds: Sequence[int] | None = None,
    expected_volume_ids: Sequence[str] | None = None,
) -> FactorialInteractionResult:
    """Summarize the prespecified 2x2 log-NMSE interaction."""

    _validate_inference_options(bootstrap_replicates, confidence_level, 0.0)
    requested_conditions = _normalized_ids(conditions, name="conditions")
    contrast = factorial_interaction_log_ratios(
        metrics,
        conditions=requested_conditions,
        expected_mask_seeds=expected_mask_seeds,
        expected_training_seeds=expected_training_seeds,
        expected_volume_ids=expected_volume_ids,
    )
    matrix, volumes, seeds = _contrast_matrix(contrast)
    bootstrap = _fixed_seed_volume_bootstrap(
        matrix,
        bootstrap_replicates=int(bootstrap_replicates),
        confidence_level=confidence_level,
        degradation_threshold=0.0,
        seed=seed,
    )
    log_ci = bootstrap["mean_log_ci"]
    per_seed, seed_range, seed_sd, limitation = _training_seed_summary(
        matrix, seeds, transform="identity"
    )
    mean_interaction = float(matrix.mean())
    return FactorialInteractionResult(
        definition="(log NMSE_P - log NMSE_B5) - (log NMSE_B4 - log NMSE_B3)",
        conditions=requested_conditions,
        n_volumes=len(volumes),
        n_training_seeds=len(seeds),
        n_volume_training_seed_cells=int(matrix.size),
        mean_log_nmse_interaction=mean_interaction,
        multiplicative_interaction=float(np.exp(mean_interaction)),
        log_interaction_ci_low=float(log_ci[0]),
        log_interaction_ci_high=float(log_ci[1]),
        multiplicative_interaction_ci_low=float(np.exp(log_ci[0])),
        multiplicative_interaction_ci_high=float(np.exp(log_ci[1])),
        confidence_level=float(confidence_level),
        bootstrap_replicates=int(bootstrap_replicates),
        bootstrap_scheme=FIXED_SEED_BOOTSTRAP_SCHEME,
        training_seed_role=FIXED_SEED_ROLE,
        inferential_population=FIXED_SEED_INFERENTIAL_POPULATION,
        per_training_seed_log_interaction=per_seed,
        training_seed_estimate_range=seed_range,
        training_seed_estimate_sd=seed_sd,
        training_seed_limitation=limitation,
    )


def evaluate_minimum_improvement_gate(
    result: PairedBootstrapResult, *, minimum_improvement: float = 0.03
) -> dict[str, object]:
    """Evaluate both candidate 3% rules and identify the protocol-default rule."""

    if not 0.0 <= minimum_improvement < 1.0:
        raise ValueError("minimum_improvement must lie in [0, 1)")
    point_improvement = 1.0 - result.nmse_ratio
    lower_confidence_improvement = 1.0 - result.ratio_ci_high
    point_and_excludes_zero = (
        point_improvement >= minimum_improvement and result.ratio_ci_high < 1.0
    )
    ci_exceeds_minimum = result.ratio_ci_high <= 1.0 - minimum_improvement
    return {
        "minimum_improvement": float(minimum_improvement),
        "point_estimate_improvement": float(point_improvement),
        "lower_confidence_bound_improvement": float(lower_confidence_improvement),
        "point_at_least_minimum_and_ci_excludes_zero": (
            "pass" if point_and_excludes_zero else "fail"
        ),
        "entire_ci_exceeds_minimum": "pass" if ci_exceeds_minimum else "fail",
        "protocol_default_rule": "point_at_least_minimum_and_ci_excludes_zero",
        "protocol_default_status": "pass" if point_and_excludes_zero else "fail",
    }


def evaluate_no_harm_gate(
    result: PairedBootstrapResult, *, maximum_nmse_ratio: float = 1.02
) -> dict[str, object]:
    """Evaluate C0 no-harm using the upper confidence bound on the NMSE ratio."""

    if not np.isfinite(maximum_nmse_ratio) or maximum_nmse_ratio <= 0.0:
        raise ValueError("maximum_nmse_ratio must be finite and positive")
    passed = result.ratio_ci_high <= maximum_nmse_ratio
    return {
        "maximum_nmse_ratio": float(maximum_nmse_ratio),
        "observed_nmse_ratio": float(result.nmse_ratio),
        "upper_confidence_bound_nmse_ratio": float(result.ratio_ci_high),
        "decision_rule": "upper_confidence_bound_nmse_ratio <= maximum_nmse_ratio",
        "status": "pass" if passed else "fail",
    }


def paired_sign_flip_pvalue(
    volume_log_ratios: Sequence[float] | pd.Series,
    *,
    permutations: int = 100_000,
    seed: int = 20270818,
) -> float:
    """Return a raw two-sided sign-flip p-value for independent volume contrasts.

    This compatibility test is exact only under an exchangeable sharp null or a symmetric
    contrast distribution. V3 confirmatory analyses should prefer
    :func:`studentized_wild_bootstrap_pvalue` and retain this function as a sensitivity
    analysis unless the stronger raw-sign-flip assumptions were prespecified.
    """

    values = np.asarray(volume_log_ratios, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("volume_log_ratios must contain at least two one-dimensional values")
    if not np.all(np.isfinite(values)):
        raise ValueError("volume_log_ratios must be finite")
    if (
        isinstance(permutations, bool)
        or not isinstance(permutations, (int, np.integer))
        or permutations < 100
    ):
        raise ValueError("permutations must be an integer of at least 100")
    observed = abs(float(values.mean()))
    tolerance = np.finfo(np.float64).eps * max(1.0, observed) * 8.0
    if values.size <= 18:
        assignments = np.arange(1 << values.size, dtype=np.uint32)[:, np.newaxis]
        bit_positions = np.arange(values.size, dtype=np.uint32)
        signs = 1.0 - 2.0 * ((assignments >> bit_positions) & 1).astype(np.float64)
        permuted = np.abs((signs * values).mean(axis=1))
        return float(np.mean(permuted >= observed - tolerance))
    rng = np.random.default_rng(seed)
    extreme = 0
    completed = 0
    chunk_size = min(10_000, permutations)
    while completed < permutations:
        count = min(chunk_size, permutations - completed)
        signs = rng.integers(0, 2, size=(count, values.size), dtype=np.int8)
        signs = signs.astype(np.float64) * 2.0 - 1.0
        permuted = np.abs((signs * values).mean(axis=1))
        extreme += int(np.count_nonzero(permuted >= observed - tolerance))
        completed += count
    return float((extreme + 1) / (permutations + 1))


def studentized_wild_bootstrap_pvalue(
    volume_log_ratios: Sequence[float] | pd.Series,
    *,
    permutations: int = 100_000,
    seed: int = 20270818,
) -> float:
    """Return a two-sided studentized wild-bootstrap p-value for a volume mean.

    The input must contain one seed-averaged contrast per independent acquisition volume.
    Residuals are centered under the mean-zero null, multiplied by independent Rademacher
    weights, and studentized in every replicate. This targets the acquisition-volume mean
    conditional on the fixed prespecified training checkpoints. It is asymptotic rather
    than an exact randomization test, so synthetic calibration remains a pre-seal gate.
    """

    values = np.asarray(volume_log_ratios, dtype=np.float64)
    if values.ndim != 1 or values.size < 3:
        raise ValueError("volume_log_ratios must contain at least three one-dimensional values")
    if not np.all(np.isfinite(values)):
        raise ValueError("volume_log_ratios must be finite")
    if (
        isinstance(permutations, bool)
        or not isinstance(permutations, (int, np.integer))
        or permutations < 100
    ):
        raise ValueError("permutations must be an integer of at least 100")

    n_volumes = values.size
    observed_mean = float(values.mean())
    observed_sd = float(np.std(values, ddof=1))
    tolerance = np.finfo(np.float64).eps * max(1.0, abs(observed_mean)) * 8.0
    if observed_sd <= tolerance:
        return 1.0 if abs(observed_mean) <= tolerance else float(1.0 / (permutations + 1))
    observed_t = abs(observed_mean) / (observed_sd / np.sqrt(n_volumes))
    residuals = values - observed_mean

    rng = np.random.default_rng(seed)
    extreme = 0
    completed = 0
    chunk_size = min(10_000, int(permutations))
    while completed < permutations:
        count = min(chunk_size, int(permutations) - completed)
        signs = rng.integers(0, 2, size=(count, n_volumes), dtype=np.int8)
        wild = (signs.astype(np.float64) * 2.0 - 1.0) * residuals
        wild_means = wild.mean(axis=1)
        wild_sd = wild.std(axis=1, ddof=1)
        wild_se = wild_sd / np.sqrt(n_volumes)
        wild_t = np.zeros(count, dtype=np.float64)
        regular = wild_se > tolerance
        wild_t[regular] = np.abs(wild_means[regular]) / wild_se[regular]
        degenerate_nonzero = ~regular & (np.abs(wild_means) > tolerance)
        wild_t[degenerate_nonzero] = np.inf
        extreme += int(np.count_nonzero(wild_t >= observed_t - tolerance))
        completed += count
    return float((extreme + 1) / (permutations + 1))


def holm_adjust(p_values: Mapping[str, float] | Iterable[tuple[str, float]]) -> dict[str, float]:
    """Return Holm family-wise-error adjusted p-values keyed by comparison name."""

    items = list(p_values.items() if isinstance(p_values, Mapping) else p_values)
    if not items:
        raise ValueError("at least one p-value is required")
    names = [name for name, _ in items]
    if len(names) != len(set(names)):
        raise ValueError("comparison names must be unique")
    raw = np.asarray([value for _, value in items], dtype=np.float64)
    if not np.all(np.isfinite(raw)) or np.any((raw < 0.0) | (raw > 1.0)):
        raise ValueError("p-values must be finite and lie in [0, 1]")
    order = np.argsort(raw, kind="stable")
    adjusted_sorted = np.empty_like(raw)
    running_max = 0.0
    count = len(raw)
    for rank, original_index in enumerate(order):
        candidate = min(1.0, (count - rank) * raw[original_index])
        running_max = max(running_max, candidate)
        adjusted_sorted[rank] = running_max
    adjusted = np.empty_like(raw)
    adjusted[order] = adjusted_sorted
    return {name: float(value) for name, value in zip(names, adjusted, strict=True)}
