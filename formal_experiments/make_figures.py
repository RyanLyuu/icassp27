"""Generate the three locked manuscript figures as PDF and PNG."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from formal_experiments.config import FormalConfig, load_formal_config
from formal_experiments.io import load_csv, load_master_records

COLORS = ("#0B6E69", "#D1495B", "#D99A2B")


def _save(figure: object, output_directory: Path, stem: str) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_directory / f"{stem}.png", dpi=300, bbox_inches="tight")
    figure.savefig(output_directory / f"{stem}.pdf", bbox_inches="tight")


def _trend(axis: object, x: np.ndarray, y: np.ndarray, color: str) -> None:
    if len(x) < 2 or np.std(x) <= 1e-12:
        return
    coefficients = np.polyfit(x, y, 1)
    grid = np.linspace(float(np.min(x)), float(np.max(x)), 100)
    axis.plot(grid, np.polyval(coefficients, grid), color=color, linewidth=1.8)


def make_figures(
    records: list[dict[str, str]],
    oof: list[dict[str, str]],
    heterogeneity: list[dict[str, str]],
    prediction_metrics: list[dict[str, str]],
    config: FormalConfig,
    output_directory: Path,
) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    rng = np.random.default_rng(config.prediction_seed)
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    distributions = [
        np.asarray(
            [float(row["delta_psnr_db"]) for row in records if row["condition"] == condition]
        )
        for condition in config.formal_conditions
    ]
    violins = axis.violinplot(distributions, showmeans=False, showmedians=True)
    for body, color in zip(violins["bodies"], COLORS, strict=True):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.25)
    summary_by_condition = {row["condition"]: row for row in heterogeneity}
    for position, (condition, values, color) in enumerate(
        zip(config.formal_conditions, distributions, COLORS, strict=True), start=1
    ):
        jitter = rng.uniform(-0.16, 0.16, len(values))
        axis.scatter(
            position + jitter,
            values,
            s=14,
            color=color,
            alpha=0.72,
            edgecolors="white",
            linewidths=0.25,
        )
        summary = summary_by_condition[condition]
        label = (
            f"mean {float(summary['mean_delta_psnr']):.2f} dB\n"
            f"beneficial {100 * float(summary['beneficial_fraction']):.1f}% | "
            f"harmful {100 * float(summary['harmful_fraction']):.1f}%"
        )
        axis.text(position, axis.get_ylim()[1], label, ha="center", va="bottom", fontsize=8)
    axis.axhline(0.0, color="#303030", linewidth=1.0)
    axis.axhline(config.beneficial_threshold_db, color="#287D3C", linestyle="--", linewidth=1.0)
    axis.axhline(config.harmful_threshold_db, color="#B02A37", linestyle="--", linewidth=1.0)
    axis.set_xticks(range(1, len(config.formal_conditions) + 1), config.formal_conditions)
    axis.set_ylabel("TTA benefit: Delta PSNR (dB)")
    axis.set_xlabel("Acquisition condition")
    axis.margins(y=0.16)
    figure.tight_layout()
    _save(figure, output_directory, "figure1_delta_psnr_heterogeneity")
    plt.close(figure)

    oof_by_key = {(row["volume_id"], row["condition"]): row for row in oof}
    figure, axis = plt.subplots(figsize=(5.1, 4.6))
    all_true: list[float] = []
    all_predicted: list[float] = []
    for condition, color in zip(config.formal_conditions, COLORS, strict=True):
        selected = [row for row in records if row["condition"] == condition]
        true = np.asarray([float(row["delta_psnr_db"]) for row in selected])
        predicted = np.asarray(
            [
                float(oof_by_key[(row["volume_id"], condition)]["predicted_initial_only"])
                for row in selected
            ]
        )
        all_true.extend(true)
        all_predicted.extend(predicted)
        axis.scatter(true, predicted, s=22, alpha=0.72, color=color, label=condition)
    lower = min(*all_true, *all_predicted)
    upper = max(*all_true, *all_predicted)
    axis.plot([lower, upper], [lower, upper], color="#555555", linestyle=":", linewidth=1.0)
    axis.axvline(config.beneficial_threshold_db, color="#999999", linestyle="--", linewidth=0.8)
    axis.axhline(config.beneficial_threshold_db, color="#999999", linestyle="--", linewidth=0.8)
    axis.set_xlabel("True Delta PSNR (dB)")
    axis.set_ylabel("OOF predicted Delta PSNR (dB)")
    initial_metrics = next(
        row
        for row in prediction_metrics
        if row["scope"] == "pooled_primary" and row["feature_set"] == "initial_only"
    )
    axis.text(
        0.03,
        0.97,
        "Spearman "
        f"{float(initial_metrics['spearman']):.3f} "
        f"[{float(initial_metrics['spearman_ci_low']):.3f}, "
        f"{float(initial_metrics['spearman_ci_high']):.3f}]\n"
        f"MAE {float(initial_metrics['mae']):.3f} dB "
        f"[{float(initial_metrics['mae_ci_low']):.3f}, "
        f"{float(initial_metrics['mae_ci_high']):.3f}]",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )
    axis.legend(frameon=False)
    figure.tight_layout()
    _save(figure, output_directory, "figure2_oof_true_vs_predicted")
    plt.close(figure)

    enriched: list[dict[str, object]] = []
    epsilon = np.finfo(np.float64).eps
    for row in records:
        item: dict[str, object] = dict(row)
        item["normalized_q10_q50"] = float(row["image_magnitude_q10"]) / (
            float(row["image_magnitude_q50"]) + epsilon
        )
        enriched.append(item)
    figure, axes = plt.subplots(1, 3, figsize=(10.2, 3.3), sharey=True)
    panels = (
        ("image_magnitude_q10", "Raw magnitude q10"),
        ("normalized_q10_q50", "q10 / median"),
        ("image_slice_mean_variation", "Slice mean variation"),
    )
    for axis_index, (axis, (feature, label)) in enumerate(zip(axes, panels, strict=True)):
        for condition, color in zip(config.formal_conditions, COLORS, strict=True):
            selected = [row for row in enriched if row["condition"] == condition]
            x = np.asarray([float(row[feature]) for row in selected])
            y = np.asarray([float(row["delta_psnr_db"]) for row in selected])
            axis.scatter(
                x,
                y,
                s=14,
                alpha=0.6,
                color=color,
                label=condition if axis_index == 0 else None,
            )
            _trend(axis, x, y, color)
        axis.axhline(0.0, color="#444444", linewidth=0.8)
        axis.set_xlabel(label)
    axes[0].set_ylabel("Delta PSNR (dB)")
    axes[0].legend(frameon=False, fontsize=7)
    figure.tight_layout()
    _save(figure, output_directory, "figure3_repairability_signals")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--master-ledger", type=Path, required=True)
    parser.add_argument("--prediction-oof", type=Path, required=True)
    parser.add_argument("--prediction-metrics", type=Path, required=True)
    parser.add_argument("--heterogeneity-summary", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    config = load_formal_config(args.config)
    make_figures(
        load_master_records(args.master_ledger, config=config),
        load_csv(args.prediction_oof),
        load_csv(args.heterogeneity_summary),
        load_csv(args.prediction_metrics),
        config,
        args.output_directory,
    )


if __name__ == "__main__":
    main()
