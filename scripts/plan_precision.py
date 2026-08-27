"""Create a prospective standardized-MDE sensitivity artifact for SafeTTA-MRI."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import uuid
from collections.abc import Sequence
from pathlib import Path

from safetta_mri.precision_planning import (
    build_precision_plan,
    unique_volume_count_from_expected_design,
)
from safetta_mri.provenance import canonical_config_bytes, hash_artifact, load_config_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--expected-design", type=Path)
    group.add_argument("--volume-count", type=int)
    parser.add_argument("--familywise-alpha", type=float, default=0.05)
    parser.add_argument("--family-size", type=int, default=3)
    parser.add_argument("--target-power", type=float, default=0.90)
    parser.add_argument("--assumed-log-nmse-sd", type=float, action="append", default=[])
    parser.add_argument("--output", required=True, type=Path)
    return parser


def _publish_exclusive(path: Path, payload: bytes) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(descriptor)
            raise
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    design_hash = None
    if args.expected_design is not None:
        design = load_config_file(args.expected_design)
        volume_count = unique_volume_count_from_expected_design(design)
        design_hash = hash_artifact(args.expected_design)
        count_source = "immutable_expected_design_unique_volume_ids"
    else:
        volume_count = args.volume_count
        count_source = "prospective_explicit_sensitivity_value"
    plan = build_precision_plan(
        volume_count=volume_count,
        familywise_alpha=args.familywise_alpha,
        family_size=args.family_size,
        target_power=args.target_power,
        assumed_log_nmse_sds=args.assumed_log_nmse_sd,
    ).as_dict()
    artifact = {
        **plan,
        "volume_count_source": count_source,
        "expected_design_artifact_sha256": design_hash,
        "expected_design_bound": design_hash is not None,
        "formal_inference_evidence_allowed": False,
    }
    _publish_exclusive(args.output, canonical_config_bytes(artifact) + b"\n")
    print(
        json.dumps(
            {
                "status": artifact["status"],
                "volume_count": volume_count,
                "standardized_log_nmse_mde": artifact["standardized_log_nmse_mde"],
                "expected_design_bound": artifact["expected_design_bound"],
                "output_contains_observed_results": False,
            },
            allow_nan=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
