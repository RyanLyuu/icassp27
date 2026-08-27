#!/usr/bin/env python
"""Hash private governance evidence and publish a path-free schema-v2 attestation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetta_mri.evidence import (
    build_data_governance_attestation,
    publish_json_bundle_exclusive,
)
from safetta_mri.provenance import hash_artifact, load_config_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-release-evidence", type=Path, required=True)
    parser.add_argument("--terms-or-dua-evidence", type=Path, required=True)
    parser.add_argument("--institutional-determination-evidence", type=Path, required=True)
    parser.add_argument("--access-authorization-evidence", type=Path, required=True)
    parser.add_argument("--retention-and-disclosure-evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        metadata = load_config_file(args.metadata)
        if not isinstance(metadata, dict):
            raise ValueError("governance metadata root must be a mapping")
        attestation = build_data_governance_attestation(
            metadata,
            evidence_paths={
                "dataset_release": args.dataset_release_evidence,
                "terms_or_dua": args.terms_or_dua_evidence,
                "institutional_determination": args.institutional_determination_evidence,
                "access_authorization": args.access_authorization_evidence,
                "retention_and_disclosure": args.retention_and_disclosure_evidence,
            },
        )
        publish_json_bundle_exclusive({args.output: attestation})
        artifact_hash = hash_artifact(args.output)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "status": "data_governance_attestation_created",
                "schema_version": 2,
                "decision": attestation["decision"],
                "formal_use_allowed": attestation["decision"] == "authorized",
                "attestation_artifact_sha256": artifact_hash,
                "private_paths_emitted": False,
                "software_decided_legal_sufficiency": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
