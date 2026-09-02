"""Run every locked CPU-side formal analysis from a complete master ledger."""

from __future__ import annotations

import argparse
from pathlib import Path

from formal_experiments.config import load_formal_config
from formal_experiments.io import load_master_records, write_csv
from formal_experiments.make_figures import make_figures
from formal_experiments.make_tables import make_tables
from formal_experiments.results_summary import make_summary
from formal_experiments.rq1_heterogeneity import analyze_rq1
from formal_experiments.rq2_cross_condition import analyze_cross_condition
from formal_experiments.rq2_prediction import analyze_rq2
from formal_experiments.rq3_selective_tta import analyze_selective_tta
from formal_experiments.rq4_repairability import analyze_repairability


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--master-ledger", type=Path, required=True)
    args = parser.parse_args()
    config = load_formal_config(args.config)
    output = config.output_root
    bootstrap = output / "bootstrap_results"
    records = load_master_records(args.master_ledger, config=config)

    heterogeneity, paired, rq1_bootstrap = analyze_rq1(records, config)
    write_csv(output / "heterogeneity_summary.csv", heterogeneity)
    write_csv(output / "paired_condition_correlations.csv", paired)
    write_csv(bootstrap / "rq1_heterogeneity.csv", rq1_bootstrap)

    prediction_oof, prediction_metrics, rq2_bootstrap = analyze_rq2(records, config)
    write_csv(output / "prediction_oof.csv", prediction_oof)
    write_csv(output / "prediction_metrics.csv", prediction_metrics)
    write_csv(bootstrap / "rq2_prediction.csv", rq2_bootstrap)

    cross_oof, cross_metrics, cross_bootstrap = analyze_cross_condition(records, config)
    write_csv(output / "cross_condition_oof.csv", cross_oof)
    write_csv(output / "cross_condition_metrics.csv", cross_metrics)
    write_csv(bootstrap / "rq2_cross_condition.csv", cross_bootstrap)

    selective, sweep, selective_bootstrap = analyze_selective_tta(records, prediction_oof, config)
    write_csv(output / "selective_tta_metrics.csv", selective)
    write_csv(output / "selective_tta_threshold_sweep.csv", sweep)
    write_csv(bootstrap / "rq3_selective_tta.csv", selective_bootstrap)

    repairability, repairability_bootstrap = analyze_repairability(records, config)
    write_csv(output / "repairability_metrics.csv", repairability)
    write_csv(bootstrap / "rq4_repairability.csv", repairability_bootstrap)

    make_tables(
        output / "prediction_metrics.csv",
        output / "selective_tta_metrics.csv",
        output / "cross_condition_metrics.csv",
        output / "tables",
    )
    make_figures(
        records,
        prediction_oof,
        heterogeneity,
        prediction_metrics,
        config,
        output / "figures",
    )
    make_summary(
        output / "heterogeneity_summary.csv",
        output / "prediction_metrics.csv",
        output / "cross_condition_metrics.csv",
        output / "selective_tta_metrics.csv",
        output / "repairability_metrics.csv",
        output / "RESULTS_SUMMARY.md",
    )


if __name__ == "__main__":
    main()
