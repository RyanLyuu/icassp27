#!/usr/bin/env python
"""Capture or live-verify a strict, path-free environment snapshot v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetta_mri.environment import (
    ENVIRONMENT_SCHEMA_VERSION,
    capture_environment_snapshot,
    load_environment_snapshot,
    recapture_and_compare_environment_snapshot,
)
from safetta_mri.provenance import hash_artifact


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uv-lock", required=True, type=Path)
    parser.add_argument("--implementation-manifest", required=True, type=Path)
    parser.add_argument("--protocol-config", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-snapshot", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.output is not None:
            snapshot, artifact_hash = capture_environment_snapshot(
                uv_lock_path=args.uv_lock,
                implementation_manifest_path=args.implementation_manifest,
                protocol_config_path=args.protocol_config,
                output=args.output,
            )
            status = "environment_snapshot_created"
        else:
            snapshot = load_environment_snapshot(args.verify_snapshot)
            recapture_and_compare_environment_snapshot(
                snapshot,
                uv_lock_path=args.uv_lock,
                implementation_manifest_path=args.implementation_manifest,
                protocol_config_path=args.protocol_config,
            )
            artifact_hash = hash_artifact(args.verify_snapshot)
            status = "environment_snapshot_matches_live"
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "status": status,
                "schema_version": ENVIRONMENT_SCHEMA_VERSION,
                "environment_artifact_sha256": artifact_hash,
                "gpu_count": len(snapshot["gpus"]),
                "package_count": len(snapshot["packages"]),
                "captured_at_emitted": False,
                "raw_paths_emitted": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
