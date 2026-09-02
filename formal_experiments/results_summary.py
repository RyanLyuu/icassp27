"""Generate an evidence-led Markdown summary without suppressing negative results."""

from __future__ import annotations

import argparse
from pathlib import Path

from formal_experiments.io import load_csv


def _number(row: dict[str, str], name: str, digits: int = 3) -> str:
    value = row.get(name, "")
    return "NA" if value == "" else f"{float(value):.{digits}f}"


def _interval(row: dict[str, str], name: str, digits: int = 3) -> str:
    low, high = row.get(f"{name}_ci_low", ""), row.get(f"{name}_ci_high", "")
    return (
        "CI unavailable"
        if low == "" or high == ""
        else f"95% CI [{float(low):.{digits}f}, {float(high):.{digits}f}]"
    )


def make_summary(
    heterogeneity_path: Path,
    prediction_path: Path,
    cross_condition_path: Path,
    selective_path: Path,
    repairability_path: Path,
    output: Path,
) -> None:
    heterogeneity = load_csv(heterogeneity_path)
    prediction = load_csv(prediction_path)
    cross = load_csv(cross_condition_path)
    selective = load_csv(selective_path)
    repairability = load_csv(repairability_path)
    lines = ["# Formal Experiment Results", "", "## RQ1", ""]
    for row in heterogeneity:
        lines.append(
            f"- `{row['condition']}`: n={row['n']}, mean Delta PSNR "
            f"{_number(row, 'mean_delta_psnr')} dB, SD {_number(row, 'sd_delta_psnr')} dB; "
            f"beneficial {100 * float(row['beneficial_fraction']):.1f}% "
            f"({_interval(row, 'beneficial_fraction')}), harmful "
            f"{100 * float(row['harmful_fraction']):.1f}% "
            f"({_interval(row, 'harmful_fraction')})."
        )
    lines.extend(["", "## RQ2", ""])
    pooled = [row for row in prediction if row["scope"] == "pooled_primary"]
    for row in pooled:
        lines.append(
            f"- `{row['feature_set']}`: Spearman {_number(row, 'spearman')} "
            f"({_interval(row, 'spearman')}), MAE {_number(row, 'mae')} dB "
            f"({_interval(row, 'mae')}), AUROC {_number(row, 'auroc')}."
        )
    comparison = next(row for row in prediction if row["scope"] == "paired_primary")
    lines.append(
        "- Locked measurement incremental test (`initial + measurement` minus `initial`): "
        f"Delta Spearman {_number(comparison, 'delta_spearman')} "
        f"({_interval(comparison, 'delta_spearman')}), MAE improvement "
        f"{_number(comparison, 'delta_mae')} dB ({_interval(comparison, 'delta_mae')}). "
        "Intervals crossing or falling below zero are retained as unsupported/negative results."
    )
    lines.extend(["", "## Selective TTA", ""])
    for row in selective:
        lines.append(
            f"- `{row['method']}`: gain {_number(row, 'delta_psnr_gain')} dB, "
            f"harmful rate {_number(row, 'harmful_adaptation_rate')}, coverage "
            f"{_number(row, 'coverage')}, relative epoch compute "
            f"{_number(row, 'relative_tta_compute')}."
        )
    lines.extend(["", "## Repairability", ""])
    for feature in (
        "image_magnitude_q10",
        "normalized_q10_q50",
        "normalized_q10_q90",
        "image_slice_mean_variation",
    ):
        row = next(
            item
            for item in repairability
            if item["analysis"] == "spearman"
            and item["scope"] == "pooled"
            and item["feature"] == feature
            and item["outcome"] == "delta_psnr_db"
        )
        lines.append(
            f"- `{feature}` vs Delta PSNR: Spearman {_number(row, 'estimate')} "
            f"(95% CI [{_number(row, 'ci_low')}, {_number(row, 'ci_high')}])."
        )
    replication = next(
        row for row in repairability if row["analysis"] == "compact_model_replication_audit"
    )
    lines.append(
        f"- Compact two-feature model status: `{replication['status']}` "
        f"(new independent unique volumes: {replication['n']})."
    )
    lines.extend(["", "## Robustness Checks", ""])
    for row in prediction:
        if (
            row["scope"].startswith("within_condition:")
            or row["scope"] == "condition_demeaned_target"
        ):
            lines.append(
                f"- `{row['scope']}`: Spearman {_number(row, 'spearman')} "
                f"({_interval(row, 'spearman')}), MAE {_number(row, 'mae')} dB."
            )
    for row in cross:
        if row["feature_set"] == "initial_only":
            lines.append(
                f"- Unseen `{row['target_condition']}` with unseen volumes, initial-only: "
                f"Spearman {_number(row, 'spearman')}, MAE {_number(row, 'mae')} dB."
            )
    lines.extend(
        [
            "",
            "All reported predictor values are OOF. The independence unit and bootstrap unit are "
            "the complete volume; multiple acquisition conditions are never split across train/test "
            "or independently resampled.",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heterogeneity", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--cross-condition", type=Path, required=True)
    parser.add_argument("--selective", type=Path, required=True)
    parser.add_argument("--repairability", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    make_summary(
        args.heterogeneity,
        args.prediction,
        args.cross_condition,
        args.selective,
        args.repairability,
        args.output,
    )


if __name__ == "__main__":
    main()
