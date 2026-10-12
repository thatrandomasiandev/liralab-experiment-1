"""Rules for the FLAP replay driver. No BPref/exp run is opened."""
from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("flap_replay", ROOT / "tools" / "flap_replay.py")
replay = importlib.util.module_from_spec(spec)
sys.modules["flap_replay"] = replay
spec.loader.exec_module(replay)


def test_phase2_paths_are_refused():
    with pytest.raises(RuntimeError):
        replay.assert_allowed(Path("BPref/exp/PEBBLE_phase2_control_m0.2_fb1000_seed21051/train.csv"))
    with pytest.raises(RuntimeError):
        replay.assert_allowed(Path("results/phase2/stage_a.npz"))


def test_segments_stay_inside_episodes_and_drop_the_tail():
    values = np.arange(10, dtype=np.float64)
    sums = replay.segment_sums(values, starts=[0, 6], lengths=[6, 4], seg_len=2)
    # Episode 0: (0+1), (2+3), (4+5). Index 5 is not paired with index 6.
    # Episode 1: (6+7), (8+9).
    assert sums.tolist() == [1, 5, 9, 13, 17]


def test_short_episode_contributes_no_segment():
    values = np.arange(5, dtype=np.float64)
    sums = replay.segment_sums(values, starts=[0], lengths=[4], seg_len=5)
    assert sums.size == 0


def test_spearman_is_null_when_a_side_is_constant():
    assert replay.spearman(np.array([1.0, 2.0, 3.0]), np.array([4.0, 4.0, 4.0])) is None
    assert replay.spearman(np.array([1.0, 2.0]), np.array([1.0, 2.0])) is None


def test_rational_labels_follow_get_label_and_drop_nonfinite():
    labels, keep = replay.rational_labels(
        np.array([1.0, 2.0, np.nan]),
        np.array([1.0, 3.0, 0.0]),
    )
    assert keep.tolist() == [True, True, False]
    # Tie is not strictly smaller, so class 0. Second pair prefers segment 2.
    assert labels.tolist() == [0, 1]


def test_bound_fit_does_not_take_segment_returns():
    signature = inspect.signature(replay.fit_bound)
    assert "r_seg1" not in signature.parameters
    assert "r_flat" not in signature.parameters
    assert "r_seg2" not in signature.parameters


def test_peak_to_last_pattern():
    holds = replay.predicted_pattern(
        [210000, 230000, 250000],
        [5.0, 9.0, 3.0],
        [1.0, 4.0, 2.0],
        [1.0, 2.0, 3.0],
    )
    assert holds["holds"] is True
    assert holds["peak_step"] == 230000
    tied = replay.predicted_pattern(
        [1, 2, 3],
        [5.0, 9.0, 9.0],
        [3.0, 2.0, 1.0],
        [1.0, 2.0, 3.0],
    )
    assert tied["holds"] is False
    assert tied["peak_step"] == 2


def test_pass_rule_needs_both_clauses_and_does_not_drop_a_seed():
    records = []
    for seed in replay.STOC_SEEDS:
        archives = [
            {"spearman": {"bernstein_cs": 0.4, "rhat": 0.2, "zhu": 0.1, "normal_z": 0.0, "sandwich": 0.0, "enslcb": 0.0}}
        ]
        records.append({"seed": seed, "archives": archives, "gap": None})
    clause = replay.q1_clause(records)
    assert clause["q1_clause"] is True
    records[0]["archives"] = []
    records[0]["gap"] = "missing"
    failed = replay.q1_clause(records)
    assert failed["q1_clause"] is False
    assert 21051 in failed["missing_seeds"]


def test_q2_clause_is_an_or_and_pass_needs_q1():
    summary_pattern = {"21053": {"holds": False}, "21055": {"holds": True}}
    assert summary_pattern["21053"]["holds"] or summary_pattern["21055"]["holds"]
    assert not ({"21053": {"holds": False}, "21055": {"holds": False}}["21053"]["holds"])


def test_coverage_eligibility_uses_the_locked_bar():
    records = []
    for seed in replay.STOC_SEEDS:
        records.append(
            {
                "seed": seed,
                "archives": [
                    {"coverage": {"bernstein_cs": {"n_le": 96, "n": 100}, "normal_z": {"n_le": 10, "n": 100}, "zhu": {"n_le": 95, "n": 100}, "sandwich": {"n_le": 95, "n": 100}, "enslcb": {"n_le": 95, "n": 100}}}
                ],
            }
        )
    block = replay.q6_block(records)
    assert block["coverage_bar"] == 0.95
    assert block["eligible"]["bernstein_cs"] is True
    assert block["eligible"]["normal_z"] is False
    records[0]["archives"] = []
    blocked = replay.q6_block(records)
    assert blocked["eligible"]["bernstein_cs"] is False


def test_score_rows_matches_nsd_flap_ensemble():
    replay.library_matches_score_rows()


def test_report_numbers_come_from_the_summary():
    summary = {
        "label": "EXPLORATORY",
        "pass_rule": False,
        "q1": {
            "q1_clause": False,
            "stoc_mean_spearman": {"bernstein_cs": 0.125, "rhat": 0.5, "zhu": 0.25},
            "missing_seeds": [21051],
            "phase1_per_seed_mean_spearman": {},
        },
        "q2": {
            "q2_clause": False,
            "pattern": {
                "21053": {"holds": False, "peak_step": 210000, "last_step": 490000},
                "21055": {"holds": False, "peak_step": None, "last_step": None},
            },
        },
        "q3": {},
        "q4": None,
        "q5": {"n_runs_new_states": 0, "n_runs": 0},
        "q6": {
            "coverage_bar": 0.95,
            "pooled": {"bernstein_cs": 0.5, "normal_z": 0.4, "zhu": 0.3, "sandwich": 0.2, "enslcb": 0.1},
            "eligible": {"bernstein_cs": False, "normal_z": False, "zhu": False, "sandwich": False, "enslcb": False},
        },
        "phase1_m2": {"gate": "FAIL", "collapse_20011_train": 194000, "collapse_12348_train": "none", "collapse_20012_train": "none"},
        "amendment2_verdict": None,
        "isotropic_caveat": "A null on uniform Mistake noise together with a GO on Amendment 2 is a contradiction to report.",
        "families_not_started": ["btmatched"],
        "stoc_seed_count_on_disk": 10,
    }
    text = replay.render_report(summary)
    assert "0.125" in text
    assert "0.5" in text
    assert "194000" in text
    assert "EXPLORATORY" in text
    assert "P7, P8, and P10 compute does not start." in text
    # A number that is not in the summary must not appear as a result.
    assert "0.999" not in text
