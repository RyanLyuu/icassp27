#!/usr/bin/env python
"""Build and exclusively publish the six-scenario inference-calibration seal evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetta_mri.evidence import publish_json_bundle_exclusive
from safetta_mri.inference_calibration import (
    GENERATORS,
    SEED_TARGETS,
    build_inference_calibration_manifest,
)
from safetta_mri.provenance import hash_artifact, load_config_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--expected-design", type=Path, required=True)
    parser.add_argument("--implementation-manifest", type=Path, required=True)
    parser.add_argument("--reviewer-metadata", type=Path, required=True)
    parser.add_argument(
        "--scenario",
        nargs=3,
        action="append",
        metavar=("GENERATOR", "TARGET", "ARTIFACT"),
        required=True,
        help="Repeat exactly six times for generator x seed-target artifacts.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        scenario_paths: dict[tuple[str, str], Path] = {}
        for generator, target, raw_path in args.scenario:
            if generator not in GENERATORS or target not in SEED_TARGETS:
                raise ValueError(f"unsupported calibration scenario: {generator}.{target}")
            key = (generator, target)
            if key in scenario_paths:
                raise ValueError(f"duplicate calibration scenario: {generator}.{target}")
            scenario_paths[key] = Path(raw_path)
        reviewer = load_config_file(args.reviewer_metadata)
        if not isinstance(reviewer, dict):
            raise ValueError("reviewer metadata root must be a mapping")
        manifest = build_inference_calibration_manifest(
            protocol_config_path=args.protocol_config,
            expected_design_path=args.expected_design,
            implementation_manifest_path=args.implementation_manifest,
            scenario_paths=scenario_paths,
            accountable_statistician=reviewer,
            output_path=args.output,
            project_root=args.project_root,
        )
        publish_json_bundle_exclusive({args.output: manifest})
        artifact_hash = hash_artifact(args.output)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "status": "inference_calibration_evidence_created",
                "schema_version": 1,
                "decision": manifest["decision"],
                "formal_use_allowed": manifest["decision"] == "accepted",
                "scenario_count": len(manifest["scenarios"]),
                "artifact_sha256": artifact_hash,
                "decision_recomputed": True,
                "simulation_authenticity_verified_by_software": False,
                "seed_superpopulation_claim": "forbidden",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
