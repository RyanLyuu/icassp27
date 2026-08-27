#!/usr/bin/env python
"""Build a development ledger and recomputed schema-v2 sensitivity decision."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from safetta_mri.evidence import (
    build_sensitivity_development_ledger,
    build_sensitivity_validation_manifest,
    publish_json_bundle_exclusive,
    render_json_artifact,
)
from safetta_mri.provenance import (
    canonical_config_hash,
    hash_artifact,
    load_config_file,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--implementation-manifest", type=Path, required=True)
    parser.add_argument("--data-split-manifest", type=Path, required=True)
    parser.add_argument("--raw-development-ledger", type=Path, required=True)
    parser.add_argument("--acceptance-plan", type=Path, required=True)
    parser.add_argument("--ledger-output", type=Path, required=True)
    parser.add_argument("--validation-output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        protocol = load_config_file(args.protocol_config)
        split = load_config_file(args.data_split_manifest)
        raw_ledger = load_config_file(args.raw_development_ledger)
        acceptance_plan = load_config_file(args.acceptance_plan)
        if not all(
            isinstance(value, dict) for value in (protocol, split, raw_ledger, acceptance_plan)
        ):
            raise ValueError("all sensitivity builder inputs must have mapping roots")
        model = protocol.get("model")
        if not isinstance(model, dict):
            raise ValueError("protocol config must define model mapping")
        estimator_id = model.get("sensitivity_estimator_candidate")
        if not isinstance(estimator_id, str):
            raise ValueError("protocol must define sensitivity_estimator_candidate")
        protocol_hash = canonical_config_hash(protocol)
        implementation_hash = hash_artifact(args.implementation_manifest)
        split_hash = hash_artifact(args.data_split_manifest)
        ledger = build_sensitivity_development_ledger(
            raw_ledger,
            protocol_config_sha256=protocol_hash,
            implementation_manifest_sha256=implementation_hash,
            data_split_manifest_sha256=split_hash,
            data_split_manifest=split,
        )
        ledger_hash = hashlib.sha256(render_json_artifact(ledger)).hexdigest()
        manifest = build_sensitivity_validation_manifest(
            protocol_config_sha256=protocol_hash,
            implementation_manifest_sha256=implementation_hash,
            data_split_manifest_sha256=split_hash,
            data_split_manifest=split,
            development_ledger_sha256=ledger_hash,
            development_ledger=ledger,
            acceptance_plan=acceptance_plan,
            expected_estimator_id=estimator_id,
        )
        publish_json_bundle_exclusive(
            {args.ledger_output: ledger, args.validation_output: manifest}
        )
        if hash_artifact(args.ledger_output) != ledger_hash:
            raise RuntimeError("published sensitivity ledger bytes differ from the bound bytes")
        manifest_hash = hash_artifact(args.validation_output)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "status": "sensitivity_validation_created",
                "schema_version": 2,
                "decision": manifest["decision"],
                "formal_use_allowed": manifest["decision"] == "accepted",
                "development_ledger_artifact_sha256": ledger_hash,
                "validation_artifact_sha256": manifest_hash,
                "sealed_test_data_accessed": False,
                "decision_recomputed": True,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
