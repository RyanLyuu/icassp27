"""Analyze Stage I heterogeneity and strict LOSO benefit prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from measure_before_adapt_mri.benefit import load_benefit_ledger
from measure_before_adapt_mri.benefit_prediction import BenefitStudyConfig, analyze_benefit_study


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--analysis-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = yaml.safe_load(args.analysis_config.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.pop("schema_version", None) != 1:
        raise ValueError("analysis config must be a schema_version 1 mapping")
    settings = BenefitStudyConfig(**value)
    report = analyze_benefit_study(load_benefit_ledger(args.ledger), settings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
