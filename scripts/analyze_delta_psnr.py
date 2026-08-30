"""Run the first pre-TTA predictor feasibility test on a benefit ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from measure_before_adapt_mri.benefit import load_benefit_ledger
from measure_before_adapt_mri.benefit_prediction import (
    BenefitStudyConfig,
    analyze_delta_psnr_prediction,
    evaluate_benefit_heterogeneity,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--analysis-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260829)
    args = parser.parse_args()
    value = yaml.safe_load(args.analysis_config.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.pop("schema_version", None) != 1:
        raise ValueError("analysis config must be a schema_version 1 mapping")
    settings = BenefitStudyConfig(**value)
    rows = load_benefit_ledger(args.ledger)
    report = {
        "schema_version": 1,
        "study": "measure_before_you_adapt_mri",
        "stage1_heterogeneity": evaluate_benefit_heterogeneity(rows, settings),
        "delta_psnr_prediction": analyze_delta_psnr_prediction(
            rows,
            settings,
            n_splits=args.splits,
            n_bootstrap=args.bootstrap_replicates,
            bootstrap_seed=args.bootstrap_seed,
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
