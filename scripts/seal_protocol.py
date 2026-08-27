"""Create an immutable, hashed manifest for the finalized experiment protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetta_mri.provenance import hash_artifact, seal_protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    project_root = args.project_root.resolve()

    def under_root(path: Path) -> Path:
        return path if path.is_absolute() else project_root / path

    output = under_root(args.output)
    manifest = seal_protocol(
        protocol_path=under_root(args.protocol),
        config_path=under_root(args.config),
        output_path=output,
        project_root=project_root,
    )
    summary = {
        "manifest": str(output.resolve().relative_to(project_root).as_posix()),
        "seal_hash": hash_artifact(output),
        "config_hash": manifest["config"]["canonical_sha256"],
        "bound_artifact_count": len(manifest.get("bound_artifacts", [])),
        "sealed_test_locked": manifest["sealed_test_locked"],
    }
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
