#!/usr/bin/env python
"""Generate a schema-v2 source checkpoint manifest from exact checkpoint bytes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from safetta_mri.fastmri import load_source_split_manifest
from safetta_mri.formal_runner import generate_source_checkpoint_manifest
from safetta_mri.provenance import canonical_config_bytes, hash_artifact, load_config_file


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Strictly load source checkpoints and exclusively publish their v2 manifest."
    )
    parser.add_argument("--source-config", required=True, type=Path)
    parser.add_argument("--source-split-manifest", required=True, type=Path)
    parser.add_argument("--checkpoint-directory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--training-seed", required=True, action="append", type=int)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser


def _exclusive_write(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError("checkpoint manifest output already exists")
    parent = path.parent.resolve(strict=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    descriptor = os.open(parent / path.name, flags, 0o600)
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("checkpoint manifest write made no progress")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        source_config = load_config_file(args.source_config)
        if not isinstance(source_config, dict):
            raise ValueError("source config root must be a mapping")
        source_split = load_source_split_manifest(args.source_split_manifest)
        manifest = generate_source_checkpoint_manifest(
            source_config=source_config,
            source_split_manifest_hash=source_split.semantic_hash,
            checkpoint_directory=args.checkpoint_directory,
            expected_training_seeds=args.training_seed,
            device=args.device,
        )
        payload = canonical_config_bytes(manifest) + b"\n"
        _exclusive_write(args.output, payload)
        digest = hash_artifact(args.output)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "status": "source_checkpoint_manifest_created",
                "schema_version": 2,
                "checkpoint_groups": len(manifest["checkpoints"]),
                "manifest_artifact_sha256": digest,
                "raw_paths_emitted": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
