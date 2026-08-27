#!/usr/bin/env python
"""Build and exclusively publish the strict SafeTTA-MRI implementation manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetta_mri.implementation import create_implementation_manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Hash the complete formal implementation scope and atomically publish its "
            "schema-v1 manifest."
        )
    )
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        summary = create_implementation_manifest(
            project_root=args.project_root,
            output_path=args.output,
        )
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
