"""Locked criterion for the phase-2 determinism comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import score_phase2_determinism as det  # noqa: E402


def _series(steps, rewards):
    return (
        np.asarray(steps, dtype=np.int64),
        np.asarray(rewards, dtype=np.float64),
    )


def test_identical_series_reproduces():
    steps = np.arange(2000, 500000, 1000, dtype=np.int64)
    rewards = np.linspace(-3.0, 40.0, steps.size, dtype=np.float64)
    result = det.first_divergence(steps, rewards, steps.copy(), rewards.copy())
    assert result["reproduced"] is True
    assert result["first_diverging_step"] is None
    assert result["n_comparison_rows_original"] == 498
    assert result["max_abs_diff"] == "0.0"


def test_one_ulp_is_a_divergence_at_that_step():
    steps = np.array([2000, 3000, 4000], dtype=np.int64)
    original = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    rerun = original.copy()
    rerun[1] = np.nextafter(original[1], np.float64(np.inf))
    result = det.first_divergence(steps, original, steps, rerun)
    assert result["reproduced"] is False
    assert result["first_diverging_step"] == 3000
    assert result["original_value"] == repr(float(original[1]))
    assert result["rerun_value"] == repr(float(rerun[1]))
    assert result["original_value"] != result["rerun_value"]


def test_missing_step_is_the_first_divergence():
    original_steps, original_rewards = _series([2000, 3000, 4000], [1.0, 2.0, 3.0])
    rerun_steps, rerun_rewards = _series([3000, 4000], [2.0, 3.0])
    result = det.first_divergence(
        original_steps, original_rewards, rerun_steps, rerun_rewards
    )
    assert result["first_diverging_step"] == 2000
    assert result["original_present"] is True
    assert result["rerun_present"] is False
    assert result["rerun_value"] is None


def test_rows_above_the_limit_are_outside_the_comparison():
    steps = np.array([499000, 500000, 501000], dtype=np.int64)
    original = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    rerun = np.array([1.0, 2.0, 9.0], dtype=np.float64)
    result = det.first_divergence(steps, original, steps, rerun)
    assert result["reproduced"] is True
    assert result["n_comparison_rows_original"] == 2


def test_incomplete_is_not_reproduced_and_not_diverged():
    steps = np.array([1000, 2000], dtype=np.int64)
    rewards = np.array([1.0, 2.0], dtype=np.float64)
    summary = det.episode_summary(steps, rewards)
    assert summary["incomplete"] is True
    comparison = det.first_divergence(steps, rewards, steps, rewards + 1.0)
    assert comparison["reproduced"] is False
    assert det.seed_verdict(summary["incomplete"], comparison) == "incomplete"


def test_max_step_of_490000_is_complete():
    steps = np.arange(1000, 21000, 1000, dtype=np.int64)
    assert steps.size == 20
    steps[-1] = 490000
    rewards = np.full(steps.size, 50.0, dtype=np.float64)
    summary = det.episode_summary(steps, rewards)
    assert summary["incomplete"] is False
    assert summary["e2"] is True


def test_e2_uses_the_last_twenty_after_sorting_by_step():
    steps = np.arange(2000, 500000, 1000, dtype=np.int64)
    rewards = np.zeros(steps.size, dtype=np.float64)
    rewards[-20:] = 250.0
    # File order is reversed relative to step, so an unsorted tail would be the
    # early zeros and would cross the threshold the wrong way.
    order = np.argsort(steps)[::-1]
    summary = det.episode_summary(steps[order], rewards[order])
    assert summary["incomplete"] is False
    assert summary["e2"] is False
    assert summary["file_order_disagrees"] is True


def test_duplicate_steps_are_not_scored_as_a_match():
    steps = np.array([2000, 2000], dtype=np.int64)
    rewards = np.array([1.0, 1.0], dtype=np.float64)
    with pytest.raises(det.DuplicateStepError):
        det.first_divergence(steps, rewards, steps, rewards)


def test_arm_paths_are_refused_before_any_read():
    path = ROOT / "BPref/exp/PEBBLE_phase2_control_m0.2_fb1000_seed1/train.csv"
    with pytest.raises(RuntimeError, match="refusing phase-2 arm path"):
        det.assert_allowed(path)


def test_amendment_table_rows():
    assert det.interpretation("reproduced", "reproduced")["table_rows"] == [1]
    assert det.interpretation("reproduced", "diverged")["table_rows"] == [1, 2]
    assert det.interpretation("diverged", "reproduced")["table_rows"] == [3]
    assert det.interpretation("diverged", "diverged")["table_rows"] == [4]
    held_out = det.interpretation("incomplete", "reproduced")
    assert held_out["entered_in_table"] is False
    assert det.REPORT_INCOMPLETE in held_out["sentences"]
    both = det.interpretation("reproduced", "diverged")
    assert det.REPORT_ROW1 in both["sentences"]
    assert det.REPORT_ROW2 in both["sentences"]


def test_committed_score_matches_a_fresh_read():
    fresh = det.score()
    committed = json.loads(det.SCORES_PATH.read_text())
    assert committed == fresh
    text = det.RESULTS_PATH.read_text()
    assert det.render_markdown(fresh) == text
    for variant in fresh["variants"]:
        assert variant["status"] == "reproduced"
        for row in variant["seeds"]:
            assert row["verdict"] == "reproduced"
            assert row["shipped_commit"] == "bfb194de0d2236c4c91af1b261d3905215fb0b43"
            assert row["columns_differing_from_original"] == ["duration"]
    assert fresh["interpretation"]["table_rows"] == [1]
    opened = " ".join(fresh["opened_paths"])
    for token in det.FORBIDDEN:
        assert token not in opened
