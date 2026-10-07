#!/usr/bin/env python3
"""Write or score the blinded Plan B Stage A input set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nsd.planb_stage_a import build_record, write_manifest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "results" / "review" / "PLANB_STAGE_A_MANIFEST.sha256"
DEFAULT_OUTPUT = ROOT / "results" / "planb" / "planb_stage_a.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write-manifest", action="store_true")
    action.add_argument("--score", action="store_true")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = args.manifest.resolve()
    if args.write_manifest:
        count = write_manifest(ROOT, manifest)
        print(f"Wrote {count} Stage A input hashes to {manifest.relative_to(ROOT)}")
        return

    record = build_record(ROOT, manifest)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {len(record['runs'])} blind Stage A records to {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
