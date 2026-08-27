"""Transactionally materialize sealed JSONL and an exact-byte result-bundle manifest."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from safetta_mri.results import (
    load_raw_outcomes_jsonl,
    materialize_results,
    publish_materialized_results,
    verify_result_bindings,
)


def _utc_datetime(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("timestamp must be valid ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise argparse.ArgumentTypeError("timestamp must include the UTC offset")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--seal-manifest", required=True, type=Path)
    parser.add_argument("--planned-design", required=True, type=Path)
    parser.add_argument("--raw-outcomes", required=True, type=Path)
    parser.add_argument("--result-bundle", required=True, type=Path)
    parser.add_argument("--terminal-manifest", required=True, type=Path)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--resources", required=True, type=Path)
    parser.add_argument(
        "--materialized-at-utc",
        type=_utc_datetime,
        help="Optional explicit UTC ledger timestamp; omitted uses the current UTC time.",
    )
    args = parser.parse_args()

    bindings = verify_result_bindings(
        project_root=args.project_root,
        seal_manifest_path=args.seal_manifest,
        planned_design_path=args.planned_design,
    )
    raw = load_raw_outcomes_jsonl(args.raw_outcomes)
    results = materialize_results(
        raw,
        bindings=bindings,
        materialized_at=args.materialized_at_utc,
    )
    bundle = publish_materialized_results(
        results,
        project_root=args.project_root,
        bindings=bindings,
        raw_outcomes_path=args.raw_outcomes,
        result_bundle_path=args.result_bundle,
        terminal_manifest_path=args.terminal_manifest,
        ledger_path=args.ledger,
        metrics_path=args.metrics,
        resources_path=args.resources,
    )
    print(
        json.dumps(
            {
                "status": "materialized",
                "design_id": bindings.design_id,
                "terminal_cells": len(results.terminal_manifest["cells"]),
                "metric_rows": len(results.metric_rows),
                "resource_rows": len(results.resource_rows),
                "planned_design_sha256": bindings.planned_design_sha256,
                "seal_manifest_sha256": bindings.seal_manifest_sha256,
                "result_bundle_manifest_sha256": bundle["bundle_manifest_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
