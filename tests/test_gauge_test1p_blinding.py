"""Stage B may be committed only on top of a complete Stage A record.

The population is parsed from the locked prereg table. This test does not
read train.csv, preference buffers, archives, or any H1 run.
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "results" / "GAUGE_TEST1P_PREREG.md"
STAGE_A = "results/gauge/test1p_stage_a.json"
STAGE_B = "results/GAUGE_TEST1P_RESULTS.md"


def _seeds(spec: str) -> list[int]:
    spec = spec.replace("–", "-").replace("—", "-")
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            out.extend(range(int(left), int(right) + 1))
        else:
            out.append(int(part))
    return out


def required_runs(text: str) -> list[tuple[str, int]]:
    """(experiment prefix, seed) from the Population table."""
    rows: list[tuple[str, int]] = []
    in_table = False
    for line in text.splitlines():
        if line.startswith("| Pool |"):
            in_table = True
            continue
        if in_table and not line.startswith("|"):
            break
        if not in_table or line.startswith("|---"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        experiments = [part.strip().strip("`") for part in cells[2].split(",")]
        seeds = _seeds(cells[3])
        for experiment in experiments:
            for seed in seeds:
                rows.append((experiment, seed))
    return rows


def stage_a_missing(payload: dict, required: list[tuple[str, int]]) -> list[str]:
    found: dict[tuple[str, int], dict] = {}
    for run in payload.get("runs", []):
        key = (str(run.get("experiment")), int(run["seed"]))
        found[key] = run
    missing: list[str] = []
    for key in required:
        run = found.get(key)
        if run is None:
            missing.append(f"missing {key[0]} seed {key[1]}")
            continue
        if run.get("incomplete") is True:
            continue
        for field in ("chi_tau", "chi_mag"):
            value = run.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                missing.append(f"{key[0]} seed {key[1]} lacks {field}")
            elif not math.isfinite(float(value)):
                missing.append(f"{key[0]} seed {key[1]} has non-finite {field}")
    return missing


def _first_adding_commit(path: str) -> str | None:
    out = subprocess.check_output(
        ["git", "log", "--diff-filter=A", "--format=%H", "--", path],
        cwd=ROOT,
        text=True,
    ).strip()
    if not out:
        return None
    return out.splitlines()[-1]


def test_population_table_lists_every_stage_a_run():
    runs = required_runs(PREREG.read_text())
    assert len(runs) == 42
    seeds = {seed for _, seed in runs}
    assert set(range(21051, 21081)) <= seeds
    assert {12348, 20011, 20012, 12345, 20001, 20002, 30001, 30002, 30003} <= seeds
    assert 21081 not in seeds


def test_incomplete_record_does_not_require_chi():
    required = [("PEBBLE_nullspace_stoc_mistake_m0.2_fb1000", 21051)]
    payload = {
        "runs": [
            {
                "experiment": "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000",
                "seed": 21051,
                "incomplete": True,
            }
        ]
    }
    assert stage_a_missing(payload, required) == []


def test_missing_chi_is_reported():
    required = [("PEBBLE_nullspace_oracle_m0.0", 12345)]
    payload = {
        "runs": [
            {
                "experiment": "PEBBLE_nullspace_oracle_m0.0",
                "seed": 12345,
                "incomplete": False,
                "chi_tau": 0.1,
            }
        ]
    }
    missing = stage_a_missing(payload, required)
    assert any("chi_mag" in item for item in missing)


def test_stage_b_parent_contains_stage_a_records():
    """No Stage B file yet: the parent check starts when that file is committed."""
    commit = _first_adding_commit(STAGE_B)
    if commit is None:
        return
    parent = subprocess.check_output(
        ["git", "rev-parse", f"{commit}^"],
        cwd=ROOT,
        text=True,
    ).strip()
    blob = subprocess.check_output(
        ["git", "show", f"{parent}:{STAGE_A}"],
        cwd=ROOT,
    )
    payload = json.loads(blob)
    missing = stage_a_missing(payload, required_runs(PREREG.read_text()))
    assert missing == []
