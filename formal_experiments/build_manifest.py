"""Build the locked 85-volume cohort and an explicit missing-job manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

from formal_experiments.config import load_formal_config
from formal_experiments.io import (
    build_formal_records,
    expected_manifest_rows,
    merge_analysis_sidecars,
    write_csv,
    write_json,
)
from measure_before_adapt_mri.study import load_study_definition


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, action="append", required=True)
    parser.add_argument("--analysis-sidecar", type=Path, action="append", default=[])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--missing-manifest", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--master-ledger", type=Path)
    args = parser.parse_args()
    config = load_formal_config(args.config)
    study = load_study_definition(config.study_config)
    records, observations = build_formal_records(args.ledger, config=config, study=study)
    records = merge_analysis_sidecars(records, args.analysis_sidecar)
    manifest = expected_manifest_rows(observations, config=config, study=study)
    missing = [row for row in manifest if row["job_status"] == "missing_ttt_job"]
    write_csv(args.manifest, manifest)
    write_csv(args.missing_manifest, missing, fieldnames=tuple(manifest[0]))
    if args.master_ledger is not None:
        write_csv(args.master_ledger, records)
    completed_by_condition = {
        condition: sum(
            row["condition"] == condition and row["job_status"] == "completed_reusable"
            for row in manifest
        )
        for condition in config.formal_conditions
    }
    write_json(
        args.status,
        {
            "expected_unique_volumes": config.expected_unique_volumes,
            "expected_records": len(manifest),
            "completed_records": len(records),
            "missing_records": len(missing),
            "completed_by_condition": completed_by_condition,
            "formal_analysis_ready": not missing,
        },
    )


if __name__ == "__main__":
    main()
