"""The Amendment 2 addendum stays report-only and matches its power record."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ADDENDUM = ROOT / "results" / "PHASE2_PREREG_AMENDMENT2_ADDENDUM_2026-10-11.md"
POWER = ROOT / "results" / "phase2" / "phase2_auroc_spread_power.json"
SCOPE = ROOT / "results" / "review" / "PREREG_SCOPE.yaml"


def _spread():
    path = ROOT / "tools" / "phase2_auroc_spread_power.py"
    spec = importlib.util.spec_from_file_location("phase2_auroc_spread_power", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_addendum_is_mapped_as_an_amendment_2_addendum():
    text = ADDENDUM.read_text()
    scope = yaml.safe_load(SCOPE.read_text())
    paths = [doc["path"] for doc in scope["documents"]]
    rel = ADDENDUM.relative_to(ROOT).as_posix()
    assert rel in paths
    note = next(doc["note"] for doc in scope["documents"] if doc["path"] == rel)
    assert "Addendum to Amendment 2" in note
    assert "GO rule" in text
    assert "0.55" in text
    assert "report-only" in text
    assert "confounded by label age" in text
    assert "PCG64(20261011)" in text


def test_spread_power_record_matches_a_fresh_run_and_the_addendum():
    recorded = json.loads(POWER.read_text())
    fresh = _spread().spread_cells()
    assert fresh == recorded
    text = ADDENDUM.read_text()
    quoted = {
        ("1/2", 0.05): "2000/2000",
        ("5/864", 0.05): "2000/2000",
        ("1/2", 0.10): "1982/2000",
        ("5/864", 0.10): "1929/2000",
    }
    for cell in recorded["cells"]:
        label = quoted[(cell["missed_fraction_label"], cell["sd"])]
        assert label in text
        assert cell["n_go"] / cell["n_studies"] == cell["go_power"]
