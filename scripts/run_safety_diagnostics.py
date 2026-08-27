"""Build validated SafeTTA development guard diagnostics from checkpoint observations."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from safetta_mri.provenance import load_config_file
from safetta_mri.safety_diagnostic_runner import diagnostic_rows_from_observations
from safetta_mri.safety_diagnostics import (
    build_safety_diagnostic_artifact,
    publish_safety_diagnostics,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _utc_datetime(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("timestamp must be valid ISO-8601") from error
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise argparse.ArgumentTypeError("timestamp must include the UTC offset")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--summary-output", required=True, type=Path)
    parser.add_argument("--rows-output", required=True, type=Path)
    parser.add_argument("--analysis-id", required=True)
    parser.add_argument("--created-at-utc", required=True, type=_utc_datetime)
    parser.add_argument("--acceptance-margin", required=True, type=float)
    parser.add_argument("--material-harm-margin", default=0.10, type=float)
    parser.add_argument("--epsilon", default=1e-12, type=float)
    parser.add_argument(
        "--schema",
        default=PROJECT_ROOT / "schemas" / "safety_diagnostic_summary.schema.json",
        type=Path,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    observations = load_config_file(args.input)
    if not isinstance(observations, list):
        parser.error("input must be a JSON array of checkpoint observations")
    rows = diagnostic_rows_from_observations(
        observations,
        acceptance_margin=args.acceptance_margin,
        material_harm_margin=args.material_harm_margin,
        epsilon=args.epsilon,
    )
    artifact = build_safety_diagnostic_artifact(
        rows,
        analysis_id=args.analysis_id,
        created_at_utc=args.created_at_utc,
        acceptance_margin=args.acceptance_margin,
        material_harm_margin=args.material_harm_margin,
        epsilon=args.epsilon,
    )
    try:
        publish_safety_diagnostics(
            artifact,
            rows=rows,
            summary_path=args.summary_output,
            rows_path=args.rows_output,
            schema_path=args.schema,
        )
    except FileExistsError as error:
        parser.error(f"output already exists: {error.filename or error}")
    print(
        json.dumps(
            {
                "analysis_id": artifact["analysis_id"],
                "phase": artifact["phase"],
                "row_count": len(rows),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
