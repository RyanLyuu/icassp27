#!/usr/bin/env python
"""Execute or preflight the immutable seal-bound SafeTTA-MRI benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from safetta_mri.formal_runner import run_formal_benchmark


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the complete sealed benchmark grid. Scientific settings, methods, "
            "conditions, and seeds are accepted only from verified seal artifacts."
        )
    )
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--seal-manifest", required=True, type=Path)
    parser.add_argument("--planned-design", required=True, type=Path)
    parser.add_argument("--checkpoint-directory", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--raw-outcomes", required=True, type=Path)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="runtime placement only; this does not alter a scientific setting",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "verify seal/checkpoints/k-space/grid without reading targets, running inference, "
            "or creating evidence"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        summary = run_formal_benchmark(
            project_root=args.project_root,
            seal_manifest_path=args.seal_manifest,
            planned_design_path=args.planned_design,
            checkpoint_directory=args.checkpoint_directory,
            data_root=args.data_root,
            raw_outcomes_path=args.raw_outcomes,
            device=args.device,
            dry_run=args.dry_run,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary.to_dict(), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
