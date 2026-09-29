#!/usr/bin/env python3
"""Fail if any job uses a retired held-out seed or an unregistered explicit SEED=."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "results" / "seed_registry.yaml"


def parse_block(s: str) -> set[int]:
    s = s.strip()
    if "-" in s and not s.startswith("-"):
        a, b = s.split("-", 1)
        return set(range(int(a), int(b) + 1))
    return {int(s)}


def load_registry():
    data = yaml.safe_load(REG.read_text())
    seeds = {}
    for block in data["blocks"]:
        for s in parse_block(str(block["block"])):
            seeds[s] = block
    return seeds


def explicit_seeds(text: str) -> set[int]:
    """Only explicit seed assignments — not SLURM array task IDs or num_interact."""
    found = set()
    for m in re.finditer(
        r"^\s*(?:export\s+)?(?:SEED|seed|BASE_SEED|SEED0)\s*=\s*([0-9]+)",
        text,
        re.M,
    ):
        found.add(int(m.group(1)))
    for m in re.finditer(r"SEEDS?\s*=\s*\(([^\)]+)\)", text):
        for part in re.split(r"[,\s]+", m.group(1).strip()):
            if part.isdigit():
                found.add(int(part))
    # Common pattern: SEED=$((BASE + SLURM_ARRAY_TASK_ID))
    for m in re.finditer(
        r"SEED\s*=\s*\$\(\(\s*([0-9]+)\s*\+\s*\$\{?SLURM_ARRAY_TASK_ID\}?\s*\)\)",
        text,
    ):
        base = int(m.group(1))
        am = re.search(r"--array=([0-9]+)-([0-9]+)", text)
        if am:
            found.update(range(base + int(am.group(1)), base + int(am.group(2)) + 1))
        else:
            found.add(base)
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-md", action="store_true")
    args = ap.parse_args()
    reg = load_registry()
    if args.write_md:
        lines = [
            "# Seed registry — LIRALab Experiment 1",
            "",
            "**Generated from** `results/seed_registry.yaml`. Do not edit by hand.",
            "",
            "| Block | Purpose | Status | Job IDs |",
            "|-------|---------|--------|---------|",
        ]
        data = yaml.safe_load(REG.read_text())
        for b in data["blocks"]:
            lines.append(
                f"| {b['block']} | {b['purpose']} | {b['status']} | "
                f"{', '.join(b.get('job_ids') or []) or '—'} |"
            )
        (ROOT / "results" / "SEED_REGISTRY.md").write_text("\n".join(lines) + "\n")
        print("Wrote results/SEED_REGISTRY.md")
        return 0

    errors = []
    for job in sorted((ROOT / "carc" / "jobs").glob("*.job")):
        text = job.read_text()
        for s in explicit_seeds(text):
            if s not in reg:
                errors.append(f"{job.name}: seed {s} not in registry")
                continue
            if reg[s]["status"] == "retired" and "heldout" in job.name.lower():
                errors.append(f"{job.name}: uses RETIRED seed {s} for held-out")
    if errors:
        print("SEED GUARD FAIL:")
        for e in errors:
            print(" ", e)
        return 1
    print("SEED GUARD OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
