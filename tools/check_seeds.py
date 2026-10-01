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
        data = yaml.safe_load(REG.read_text())
        lines = [
            "# Seed registry — LIRALab Experiment 1",
            "",
            "**Generated from** `results/seed_registry.yaml`. Do not edit by hand.",
            f"**Updated:** {data.get('updated', '—')}",
            "",
            "| Block | Purpose | Status | Job IDs |",
            "|-------|---------|--------|---------|",
        ]
        for b in data["blocks"]:
            lines.append(
                f"| {b['block']} | {b['purpose']} | {b['status']} | "
                f"{', '.join(str(x) for x in (b.get('job_ids') or [])) or '—'} |"
            )
        subs = data.get("submissions") or {}
        if subs:
            lines.extend(["", "## Submissions", ""])
            note = subs.get("note")
            if note:
                lines.append(str(note).strip())
                lines.append("")
            wave = subs.get("wave_p100_10h_2026_09")
            if isinstance(wave, dict):
                lines.append(
                    f"### Wave P100 / {wave.get('time_limit', '10:00:00')} "
                    f"({wave.get('gpu', 'P100')})"
                )
                lines.append("")
                lines.append("| Arm | Job ID | Final state |")
                lines.append("|-----|--------|-------------|")
                for j in wave.get("jobs") or []:
                    lines.append(
                        f"| {j.get('name')} | {j.get('job_id')} | "
                        f"{j.get('final_state', '—')} |"
                    )
                lines.append("")
            retry = subs.get("phase1_retry_exclude_e21_16")
            if isinstance(retry, dict):
                lines.append("### Phase 1 retry (exclude e21-16)")
                lines.append("")
                lines.append(
                    f"- Job ID: `{retry.get('job_id')}` "
                    f"(parent `{retry.get('parent_job_id')}`)"
                )
                lines.append(
                    f"- GPU / time: {retry.get('gpu')} / {retry.get('time_limit')}; "
                    f"exclude `{retry.get('exclude')}`; state `{retry.get('state')}`"
                )
                records = retry.get("task_records") or []
                if records:
                    lines.append("")
                    lines.append("| Task | Seed | State | Node | Walltime |")
                    lines.append("|------|------|-------|------|----------|")
                    for rec in records:
                        lines.append(
                            f"| {rec.get('task')} | {rec.get('seed')} | {rec.get('state')} | "
                            f"{rec.get('node')} | {rec.get('walltime')} |"
                        )
                lines.append("")
            lines.append("Ops narrative: `results/runs/RUNLOG.md`.")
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
    from check_unseeded_draws import scan_repo

    draw_errors = scan_repo(ROOT)
    if draw_errors:
        print("UNSEEDED DRAW GUARD FAIL:")
        for item in draw_errors:
            print(" ", item)
        return 1
    print("UNSEEDED DRAW GUARD OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
