"""1% subset cost. Nothing here is a measurement until Josh pastes elapsed seconds.

Projection, once every stage has an elapsed time:

    subset_hours = sum(elapsed_sec) / 3600
    full_hours = subset_hours / subset_fraction

That divides by the prompt fraction and assumes wall time scales with the
prompt count. It is a projection of a full run from the subset. The committed
``cost_measurements.json`` keeps nulls, and this module does not fill them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tier3.models import SUBSET_FRACTION
from tier3.shards import STAGES

MEASUREMENTS = Path(__file__).resolve().parent / "cost_measurements.json"


def empty_measurements(fraction: float = SUBSET_FRACTION) -> dict:
    return {
        "measured": False,
        "kind": "unmeasured",
        "subset_fraction": float(fraction),
        "hardware": "A100-80GB",
        "stages": {
            stage: {"elapsed_sec": None, "a100_hours": None} for stage in STAGES
        },
        "full_a100_hours": None,
        "note": "Josh pastes elapsed seconds from /usr/bin/time -p. Nulls are not hours.",
    }


def measurement_commands(weights_dir: str, fraction: float = SUBSET_FRACTION) -> list[str]:
    """POSIX ``time -p`` lines. They are printed, not executed."""
    lines = []
    for stage in STAGES:
        lines.append(
            "/usr/bin/time -p python -m tier3.run_subset "
            f"--stage {stage} --fraction {fraction} "
            f"--weights-dir {weights_dir} --execute"
        )
    return lines


def project(payload: dict) -> dict:
    """Return a copy. Full-run hours stay null until every stage has elapsed seconds."""
    out = json.loads(json.dumps(payload))
    fraction = float(out.get("subset_fraction") or 0.0)
    elapsed: list[float] = []
    for stage in STAGES:
        raw = out["stages"][stage].get("elapsed_sec")
        if raw is None:
            out["measured"] = False
            out["kind"] = "unmeasured"
            out["full_a100_hours"] = None
            return out
        seconds = float(raw)
        out["stages"][stage]["a100_hours"] = seconds / 3600.0
        elapsed.append(seconds)
    subset_hours = sum(elapsed) / 3600.0
    out["measured"] = False
    out["kind"] = "projection_from_pasted_subset_seconds"
    if fraction <= 0.0:
        out["full_a100_hours"] = None
    else:
        out["full_a100_hours"] = subset_hours / fraction
    return out


def record_elapsed(path: Path, stage: str, elapsed_sec: float) -> dict:
    """Store one pasted subset timing. Does not invent the other stages."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage}")
    dest = Path(path)
    payload = json.loads(dest.read_text()) if dest.is_file() else empty_measurements()
    payload["stages"][stage]["elapsed_sec"] = float(elapsed_sec)
    payload["stages"][stage]["a100_hours"] = float(elapsed_sec) / 3600.0
    projected = project(payload)
    dest.write_text(json.dumps(projected, indent=2, sort_keys=True) + "\n")
    return projected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tier 3 subset cost. Does not time anything.")
    parser.add_argument("command", choices=("print-commands", "project", "record"))
    parser.add_argument("--weights-dir", default="WEIGHTS_DIR")
    parser.add_argument("--measurements", type=Path, default=MEASUREMENTS)
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--elapsed-sec", type=float)
    args = parser.parse_args(argv)
    if args.command == "print-commands":
        for line in measurement_commands(args.weights_dir):
            print(line)
        return 0
    if args.command == "record":
        if args.stage is None or args.elapsed_sec is None:
            parser.error("record requires --stage and --elapsed-sec")
        projected = record_elapsed(args.measurements, args.stage, args.elapsed_sec)
        print(json.dumps(projected, indent=2, sort_keys=True))
        return 0
    payload = json.loads(args.measurements.read_text())
    projected = project(payload)
    print(json.dumps(projected, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
