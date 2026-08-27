"""Validate a terminal run record and append it to an immutable JSONL ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetta_mri.provenance import append_run_record


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number is forbidden: {value}")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field is forbidden: {key!r}")
        result[key] = value
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    args = parser.parse_args()

    record = json.loads(
        args.record.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )
    if not isinstance(record, dict):
        raise TypeError("--record JSON must contain one object")
    append_run_record(args.ledger, record)
    print(json.dumps({"ledger": str(args.ledger.resolve()), "run_id": record.get("run_id")}))


if __name__ == "__main__":
    main()
