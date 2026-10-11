"""Stage A may be committed only after Amendment 2.

Until results/phase2/phase2_stage_a.json exists, this test passes. Once that
file is added, the adding commit must have the amendment commit as a strict
ancestor.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AMENDMENT = "results/PHASE2_PREREG_AMENDMENT2_FLIP_AUDIT_2026-10-10.md"
STAGE_A = "results/phase2/phase2_stage_a.json"


def _first_adding_commit(path: str) -> str | None:
    out = subprocess.check_output(
        ["git", "log", "--diff-filter=A", "--format=%H", "--", path],
        cwd=ROOT,
        text=True,
    ).strip()
    if not out:
        return None
    return out.splitlines()[-1]


def test_stage_a_commit_descends_from_amendment_2():
    stage = _first_adding_commit(STAGE_A)
    if stage is None:
        return
    amend = _first_adding_commit(AMENDMENT)
    assert amend is not None
    assert amend != stage
    subprocess.check_call(
        ["git", "merge-base", "--is-ancestor", amend, stage],
        cwd=ROOT,
    )
