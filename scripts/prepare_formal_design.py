"""Prepare path-free slice-role and expected-design manifests before sealing."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

from safetta_mri.design_manifest import prepare_formal_design


def build_parser() -> argparse.ArgumentParser:
    """Return the path-only CLI parser; scientific settings come from protocol."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--data-split-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--slice-role-output", type=Path, required=True)
    parser.add_argument("--expected-design-output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run metadata-only preparation and print a path-free pre-seal summary."""

    parser = build_parser()
    args = parser.parse_args(argv)
    id_salt = os.environ.get("SAFETTA_ID_SALT")
    if id_salt is None:
        parser.error("SAFETTA_ID_SALT is required and is never written to an artifact")
    artifacts = prepare_formal_design(
        protocol_config_path=args.protocol_config,
        data_split_manifest_path=args.data_split_manifest,
        data_root=args.data_root,
        id_salt=id_salt,
        slice_role_output=args.slice_role_output,
        expected_design_output=args.expected_design_output,
    )
    print(
        json.dumps(
            artifacts.path_free_summary(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
