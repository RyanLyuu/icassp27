"""Render an immutable, path-free manuscript evidence bundle from formal analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from safetta_mri.reporting import render_result_report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--result-bundle", type=Path, required=True)
    parser.add_argument("--raw-outcomes", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> None:
    args = _parser().parse_args()
    bundle = render_result_report(
        project_root=args.project_root,
        analysis_path=args.analysis,
        result_bundle_path=args.result_bundle,
        raw_outcomes_path=args.raw_outcomes,
        metrics_path=args.metrics,
        resources_path=args.resources,
        output_dir=args.output_dir,
    )
    print(bundle["bundle_manifest_sha256"])


if __name__ == "__main__":
    main()
