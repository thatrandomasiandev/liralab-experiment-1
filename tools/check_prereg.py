#!/usr/bin/env python3
"""Pre-registration linter: prereg/amendment/prediction commit time must precede governed jobs/analyses."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def commit_time(path: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "log", "-1", "--format=%cI", "--", str(path)],
            cwd=ROOT,
            text=True,
        ).strip()
        return out or None
    except subprocess.CalledProcessError:
        return None


def main() -> int:
    patterns = [
        "results/NULLSPACE_*PREREG*.md",
        "results/NULLSPACE_*AMENDMENT*.md",
        "results/NULLSPACE_*PREDICTION*.md",
        "results/theory/*_PLAN.md",
        "results/theory/C6_AUDIT_PLAN.md",
        "results/*PREREG*.md",
        "results/*AMENDMENT*.md",
    ]
    files = []
    for pat in patterns:
        files.extend(ROOT.glob(pat))
    files = sorted(set(p for p in files if p.is_file()))
    violations = []
    # Known governed pairs (prereg → later artifact). Extend as needed.
    pairs = [
        (ROOT / "results/theory/C6_AUDIT_PLAN.md", ROOT / "results/theory/C6_AUDIT.md"),
        (
            ROOT / "results/NULLSPACE_HELDOUT_AMENDMENT5_2026-09-28.md",
            ROOT / "results/tests/test_nullspace_amendment5.py",
        ),
        (
            ROOT / "results/NULLSPACE_PHASE1_PREDICTION_2026-09-28.md",
            None,  # prediction must simply exist before Phase 1 data; no analysis yet
        ),
    ]
    for pre, post in pairs:
        if not pre.exists():
            violations.append(f"missing prereg {pre}")
            continue
        t_pre = commit_time(pre)
        if t_pre is None:
            violations.append(f"uncommitted prereg {pre}")
            continue
        if post is None:
            continue
        if not post.exists():
            continue
        t_post = commit_time(post)
        if t_post is None:
            violations.append(f"uncommitted governed file {post}")
            continue
        if t_post < t_pre:
            violations.append(f"TIMELINE: {post.name} ({t_post}) precedes {pre.name} ({t_pre})")

    # Scan synced run versions.json start times if present (smoke only expected)
    for v in (ROOT / "BPref" / "exp").rglob("versions.json"):
        name = str(v)
        if any(
            k in name
            for k in (
                "nullspace_phase1",
                "nullspace_oracle",
                "nullspace_planted",
                "nullspace_heldout",
                "nullspace_stoc",
                "nullspace_baserate",
            )
        ) and "smoke" not in name:
            violations.append(f"unexpected non-smoke run versions.json present: {v}")

    if violations:
        print("PREREG LINT FAIL:")
        for v in violations:
            print(" ", v)
        return 1
    print(f"PREREG LINT OK ({len(files)} prereg-like files scanned; {len(pairs)} pairs checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
