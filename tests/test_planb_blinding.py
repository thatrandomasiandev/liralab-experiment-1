"""Plan B Stage B must follow committed Stage A and replica-return records.

Until the registered results file is added, the parent check is dormant. This
test never reads an outcome CSV or any run directory.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE_A = "results/planb/planb_stage_a.json"
REPLICA_RETURN = "results/planb/planb_replica_return.json"
STAGE_B = "results/PLANB_RIME_RESULTS.md"


def _first_adding_commit(path: str) -> str | None:
    out = subprocess.check_output(
        ["git", "log", "--diff-filter=A", "--format=%H", "--", path],
        cwd=ROOT,
        text=True,
    ).strip()
    if not out:
        return None
    return out.splitlines()[-1]


def _blob_json(commit: str, path: str) -> object:
    blob = subprocess.check_output(
        ["git", "show", f"{commit}:{path}"],
        cwd=ROOT,
    )
    return json.loads(blob)


def test_stage_b_parent_contains_stage_a_and_replica_return():
    """The first results commit must descend directly from both sealed inputs."""
    commit = _first_adding_commit(STAGE_B)
    if commit is None:
        return

    parent = subprocess.check_output(
        ["git", "rev-parse", f"{commit}^"],
        cwd=ROOT,
        text=True,
    ).strip()

    stage_a = _blob_json(parent, STAGE_A)
    assert isinstance(stage_a, dict)
    assert stage_a.get("study") == "PLANB_RIME"
    assert stage_a.get("stage") == "A"
    assert stage_a.get("blind_to_outcomes") is True

    replica_return = _blob_json(parent, REPLICA_RETURN)
    assert isinstance(replica_return, dict)
