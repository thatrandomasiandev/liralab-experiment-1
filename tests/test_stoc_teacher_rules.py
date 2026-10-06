"""Can-it-fire / can-it-fail for the F-STOC collapse rule and the Fisher gate.

Does not read BPref/exp.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "results" / "stoc_teacher_analyze.py"
    spec = importlib.util.spec_from_file_location("stoc_teacher_analyze", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_collapse_fires_on_planted_and_stays_silent_on_constant():
    module = _load()
    synthetic = module.synthetic_gate()
    assert synthetic["fired"] is True
    assert synthetic["silent"] is True
    assert synthetic["planted_collapse_step"] == 200000.0
    assert synthetic["constant_collapse_step"] is None
    assert synthetic["early_low_collapse_step"] is None
    assert synthetic["late_low_collapse_step"] is not None
    assert synthetic["late_low_e1_truncated_at_260000"] is None
    assert synthetic["full_run_differs_from_e1_truncation"] is True


def test_exact_power_region_and_null_size():
    module = _load()
    power = module.exact_power()
    assert power["n_rejecting_tables"] > 0
    assert power["min_count_gap"] >= 1
    assert any(
        row["k_a80"] == 10 and row["k_m"] == 0 for row in power["rejecting_tables"]
    )
    # A one-count gap is not in the region if min_count_gap > 1.
    if power["min_count_gap"] > 1:
        assert not any(
            row["k_a80"] - row["k_m"] < power["min_count_gap"]
            for row in power["rejecting_tables"]
        )
    equal = next(
        row for row in power["grid"] if row["p_a80"] == "1/2" and row["p_m"] == "1/2"
    )
    assert equal["power_float"] < 0.05
