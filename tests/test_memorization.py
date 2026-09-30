"""Exact checks for GAUGE_TEST1_PREREG.md section (e).

Synthetic buffers use known flips and known directions. Supports and refutes
are built so the pre-registered inequality is true in one case and false in
the other, including the boundary where 12348 only ties the larger survivor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from nsd.memorization import (
    ARCHIVE_KEYS,
    MIN_PAIRS,
    PREDICT_NEITHER,
    PREF_KEYS,
    READING_REFUTES,
    READING_SUPPORTS,
    analyze_checkpoint,
    batch_g_and_step_reward,
    bootstrap_mean_interval,
    build_reward_member,
    episode_advantage_direction,
    evaluate_run,
    percentile_endpoints,
    flipped_label_reproduction,
    lag_is_progress_delta,
    load_npz_keys,
    predict_labels,
    preregistered_reading,
    progress_direction,
    realized_label_accuracy,
    render_report,
    stored_winner_delta_g,
    three_pair_sets,
)

M_HAT = np.array([1.0, 0.0])
U_HAT = np.array([0.0, 1.0])


def _repeat(row: list[float], n: int) -> np.ndarray:
    return np.tile(np.asarray(row, dtype=np.float64), (n, 1))


def _run(
    *,
    seed: int,
    labels: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray,
    sum1: np.ndarray,
    sum2: np.ndarray,
    delta: np.ndarray,
    mhat=M_HAT,
    uhat=U_HAT,
):
    return evaluate_run(
        role="synthetic",
        seed=seed,
        bias=None,
        labels=labels,
        r_seg1=r1,
        r_seg2=r2,
        sum_seg1=sum1,
        sum_seg2=sum2,
        delta_g=delta,
        mhat=mhat,
        uhat=uhat,
    )


def test_realized_accuracy_is_exact_and_drops_ties():
    # 16 non-tied pairs, 8 correct. Two exact ties must not enter the fraction.
    r1 = np.concatenate([np.zeros(16), np.ones(2)])
    r2 = np.concatenate([np.ones(16), np.ones(2)])
    labels = np.concatenate([np.ones(8), np.zeros(8), np.zeros(2)])
    assert realized_label_accuracy(labels, r1, r2) == 0.5


def test_accuracy_below_ten_pairs_is_not_computed():
    r1 = np.zeros(9)
    r2 = np.ones(9)
    labels = np.ones(9)
    assert realized_label_accuracy(labels, r1, r2) is None


def test_reproduction_fraction_is_exact():
    # y_clean = 1. Ten stored labels match the prediction. Ten do not.
    labels = np.concatenate([np.zeros(10), np.zeros(10)])
    r1 = np.zeros(20)
    r2 = np.ones(20)
    predicted = np.concatenate([np.zeros(10), np.ones(10)])
    assert flipped_label_reproduction(labels, r1, r2, predicted) == 0.5


def test_reproduction_below_ten_flips_is_not_computed():
    labels = np.zeros(9)
    r1 = np.zeros(9)
    r2 = np.ones(9)
    predicted = np.zeros(9)
    assert flipped_label_reproduction(labels, r1, r2, predicted) is None


def test_equal_segment_sums_match_neither_label():
    predicted = predict_labels(np.array([1.0, 0.0, 2.0]), np.array([0.0, 3.0, 2.0]))
    assert predicted.tolist() == [0, 1, PREDICT_NEITHER]
    # Ten flipped pairs, all with equal sums: none are reproduced, all are rejected.
    labels = np.zeros(10)
    r1 = np.zeros(10)
    r2 = np.ones(10)
    sums = np.ones(10)
    assert flipped_label_reproduction(labels, r1, r2, predict_labels(sums, sums)) == 0.0
    sets = three_pair_sets(labels, r1, r2, predict_labels(sums, sums))
    assert int(sets["reproduced"].sum()) == 0
    assert int(sets["rejected"].sum()) == 10
    assert int(sets["correct"].sum()) == 0


def test_progress_direction_averages_members_and_archives():
    # Member 0 alone would point along x. The member mean points along y.
    late = np.zeros((3, 2, 2))
    late[0] = np.array([[3.0, 0.0], [3.0, 0.0]])
    late[1] = np.array([[-3.0, 0.0], [-3.0, 0.0]])
    late[2] = np.array([[0.0, 6.0], [0.0, 6.0]])
    early = np.zeros_like(late)
    direction = progress_direction(late, early)
    assert direction is not None
    assert np.array_equal(direction, np.array([0.0, 1.0]))


def test_progress_direction_norm_floor_is_strict():
    late = np.zeros((1, 1, 1))
    early = np.zeros((1, 1, 1))
    late[0, 0, 0] = 1e-13
    assert progress_direction(late, early) is None
    late[0, 0, 0] = 1e-12
    direction = progress_direction(late, early)
    assert direction is not None
    assert direction[0] == 1.0


def test_episode_advantage_direction_is_exact():
    # v = [0, 0, 3], mean 1, A = [-1, -1, 2]
    # g = [[0, 1], [0, 1], [3, 1]], mean [1, 1]
    # u = [6, 0], û = [1, 0]
    returns = np.array([0.0, 0.0, 3.0])
    g = np.array([[0.0, 1.0], [0.0, 1.0], [3.0, 1.0]])
    direction = episode_advantage_direction(returns, g)
    assert direction is not None
    assert np.array_equal(direction, np.array([1.0, 0.0]))


def test_episode_advantage_below_floor_is_undefined():
    returns = np.array([1.0, 1.0])
    g = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert episode_advantage_direction(returns, g) is None


def test_stored_winner_delta_is_averaged_across_members():
    # Label 0: winner is segment 1. Members disagree; the mean is exact.
    g1 = np.array([[[2.0, 0.0]], [[4.0, 0.0]]])
    g2 = np.array([[[0.0, 0.0]], [[2.0, 0.0]]])
    delta = stored_winner_delta_g(g1, g2, np.array([0.0]))
    assert np.array_equal(delta, np.array([[2.0, 0.0]]))
    # Label 1 reverses the difference.
    delta_flip = stored_winner_delta_g(g1, g2, np.array([1.0]))
    assert np.array_equal(delta_flip, np.array([[-2.0, 0.0]]))
    # A label outside {0, 1} has no winner.
    missing = stored_winner_delta_g(g1, g2, np.array([-1.0]))
    assert np.isnan(missing).all()


def test_three_sets_and_both_projections_are_exact():
    # 10 reproduced: y_clean 1, stored 0, model predicts 0. Δg = [2, 7]
    # 16 correct: stored 1. Δg = [-1, 0]
    # 10 rejected: stored 0, model predicts 1. Δg = [0, -3]
    # 2 ties with a huge Δg that must not move any mean.
    n_rep, n_correct, n_rej, n_tie = 10, 16, 10, 2
    labels = np.concatenate(
        [np.zeros(n_rep), np.ones(n_correct), np.zeros(n_rej), np.zeros(n_tie)]
    )
    r1 = np.concatenate([np.zeros(n_rep + n_correct + n_rej), np.full(n_tie, 5.0)])
    r2 = np.concatenate([np.ones(n_rep + n_correct + n_rej), np.full(n_tie, 5.0)])
    sum1 = np.concatenate(
        [np.ones(n_rep), np.zeros(n_correct), np.zeros(n_rej), np.zeros(n_tie)]
    )
    sum2 = np.concatenate(
        [np.zeros(n_rep), np.ones(n_correct), np.ones(n_rej), np.zeros(n_tie)]
    )
    delta = np.vstack(
        [
            _repeat([2.0, 7.0], n_rep),
            _repeat([-1.0, 0.0], n_correct),
            _repeat([0.0, -3.0], n_rej),
            _repeat([100.0, 100.0], n_tie),
        ]
    )
    result = _run(
        seed=0,
        labels=labels,
        r1=r1,
        r2=r2,
        sum1=sum1,
        sum2=sum2,
        delta=delta,
    )
    assert result.n_nontied == 36
    assert result.n_ties == 2
    assert result.realized_accuracy == 16 / 36
    assert result.n_flipped == 20
    assert result.reproduction_fraction == 0.5
    assert result.reproduced.n == 10
    assert result.reproduced.mhat_mean == 2.0
    assert result.reproduced.uhat_mean == 7.0
    assert result.correct.mhat_mean == -1.0
    assert result.correct.uhat_mean == 0.0
    assert result.rejected.mhat_mean == 0.0
    assert result.rejected.uhat_mean == -3.0
    # Constant projections: the percentile interval is the constant.
    assert result.reproduced.mhat_lo == 2.0
    assert result.reproduced.mhat_hi == 2.0


def test_unlabeled_flip_is_left_out_of_the_projection():
    # Ten real rejected flips at projection 4, plus five label -1 flips.
    # The -1 rows have no Δg. The mean stays 4. They still count as flips.
    labels = np.concatenate([np.zeros(10), np.full(5, -1.0)])
    r1 = np.zeros(15)
    r2 = np.ones(15)
    sum1 = np.zeros(15)
    sum2 = np.ones(15)
    delta = np.vstack([_repeat([4.0, 0.0], 10), np.full((5, 2), np.nan)])
    result = _run(seed=0, labels=labels, r1=r1, r2=r2, sum1=sum1, sum2=sum2, delta=delta)
    assert result.n_flipped == 15
    assert result.n_unlabeled == 5
    assert result.n_reproduced == 0
    assert result.rejected.n == 10
    assert result.rejected.mhat_mean == 4.0
    assert result.reproduction_fraction == 0.0


def test_nonfinite_return_is_not_a_pair():
    r1 = np.concatenate([np.zeros(10), [np.nan]])
    r2 = np.concatenate([np.ones(10), [np.nan]])
    labels = np.ones(11)
    sums = np.ones(11)
    result = _run(
        seed=0,
        labels=labels,
        r1=r1,
        r2=r2,
        sum1=sums,
        sum2=sums,
        delta=_repeat([1.0, 0.0], 11),
    )
    assert result.n_nonfinite == 1
    assert result.n_nontied == 10
    assert result.n_ties == 0
    assert result.realized_accuracy == 1.0


def test_supports_when_12348_reproduced_projection_exceeds_both():
    def reproduced(seed: int, projection: float):
        labels = np.zeros(MIN_PAIRS)
        r1 = np.zeros(MIN_PAIRS)
        r2 = np.ones(MIN_PAIRS)
        # Stored 0, and segment 1 has the larger model sum, so the flip is reproduced.
        sum1 = np.ones(MIN_PAIRS)
        sum2 = np.zeros(MIN_PAIRS)
        delta = _repeat([projection, 0.0], MIN_PAIRS)
        return _run(seed=seed, labels=labels, r1=r1, r2=r2, sum1=sum1, sum2=sum2, delta=delta)

    fail = reproduced(12348, 1.0)
    ok_a = reproduced(20011, 0.0)
    ok_b = reproduced(20012, -0.5)
    assert fail.reproduced.mhat_mean == 1.0
    assert ok_a.reproduced.mhat_mean == 0.0
    assert ok_b.reproduced.mhat_mean == -0.5
    reading = preregistered_reading(
        fail.reproduced.mhat_mean,
        ok_a.reproduced.mhat_mean,
        ok_b.reproduced.mhat_mean,
    )
    assert reading == READING_SUPPORTS


def test_refutes_when_12348_does_not_strictly_exceed_both():
    # 12348 ties the larger survivor. The quoted rule requires a strict excess.
    def reproduced(seed: int, projection: float):
        labels = np.zeros(MIN_PAIRS)
        delta = _repeat([projection, 0.0], MIN_PAIRS)
        return _run(
            seed=seed,
            labels=labels,
            r1=np.zeros(MIN_PAIRS),
            r2=np.ones(MIN_PAIRS),
            sum1=np.ones(MIN_PAIRS),
            sum2=np.zeros(MIN_PAIRS),
            delta=delta,
        )

    fail = reproduced(12348, 1.0)
    larger = reproduced(20011, 1.0)
    smaller = reproduced(20012, 0.0)
    reading = preregistered_reading(
        fail.reproduced.mhat_mean,
        larger.reproduced.mhat_mean,
        smaller.reproduced.mhat_mean,
    )
    assert reading == READING_REFUTES
    assert preregistered_reading(None, 0.0, -1.0) == READING_REFUTES


def test_bootstrap_reseeds_pcg64_and_uses_linear_quantiles():
    values = np.arange(10, dtype=np.float64)
    point, lo, hi = bootstrap_mean_interval(values, b=1, seed=20260930)
    rng = np.random.Generator(np.random.PCG64(20260930))
    idx = rng.choice(10, size=10, replace=True)
    assert idx.tolist() == [5, 4, 4, 3, 7, 3, 7, 3, 3, 1]
    assert point == float(values.mean())
    assert lo == hi == float(values[idx].mean())
    # method="linear" on a known sample of means: index 0.025 * 1999 = 49.975.
    samples = np.arange(2000, dtype=np.float64)
    q_lo, q_hi = percentile_endpoints(samples)
    # method linear interpolates; method lower returns a sample point.
    assert q_lo == pytest.approx(49.975)
    assert q_hi != float(np.quantile(samples, 0.975, method="lower"))
    again, _, _ = bootstrap_mean_interval(np.full(10, 2.0), b=20, seed=20260930)
    assert again == 2.0


def test_lag_gate_rejects_a_substituted_step():
    assert lag_is_progress_delta(190_000, 150_000)
    assert not lag_is_progress_delta(190_000, 170_000)


def test_archive_allowlist_does_not_name_true_reward():
    assert "r_flat" not in ARCHIVE_KEYS
    assert "targets" not in ARCHIVE_KEYS
    assert "val_r_seg1" not in PREF_KEYS
    assert "r_seg1" in PREF_KEYS and "r_seg2" in PREF_KEYS


def _analytic_member() -> nn.Sequential:
    """z = 0 and φ = [x + 0.5, 2x + 0.5] for x > 0, so g per step is that φ."""

    def linear(in_f: int, out_f: int, weight: list, bias: list) -> nn.Linear:
        layer = nn.Linear(in_f, out_f)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor(weight, dtype=torch.float32))
            layer.bias.copy_(torch.tensor(bias, dtype=torch.float32))
        return layer

    model = nn.Sequential(
        linear(1, 2, [[1.0], [2.0]], [0.5, 0.5]),
        nn.LeakyReLU(),
        linear(2, 2, [[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0]),
        nn.LeakyReLU(),
        linear(2, 2, [[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0]),
        nn.LeakyReLU(),
        linear(2, 1, [[0.0, 0.0]], [0.0]),
        nn.Tanh(),
    )
    model.eval()
    return model


def _closed_form_step(x: float) -> np.ndarray:
    return np.array([x + 0.5, 2.0 * x + 0.5], dtype=np.float64)


def test_segment_g_matches_the_closed_form():
    model = _analytic_member()
    one = np.ones((1, 1, 1), dtype=np.float32)
    g, step_r = batch_g_and_step_reward(model, one)
    assert np.allclose(g[0], _closed_form_step(1.0), atol=1e-6)
    assert step_r[0, 0] == 0.0
    two = np.ones((1, 2, 1), dtype=np.float32)
    g_two, _ = batch_g_and_step_reward(model, two)
    assert np.allclose(g_two[0], 2.0 * _closed_form_step(1.0), atol=1e-6)
    rebuilt = build_reward_member(model.state_dict())
    g_rebuilt, _ = batch_g_and_step_reward(rebuilt, one)
    assert np.allclose(g_rebuilt, g, atol=0.0)


def test_checkpoint_roundtrip_projection_is_exact(tmp_path: Path):
    model = _analytic_member()
    ckpt = tmp_path / "checkpoints"
    ckpt.mkdir()
    for member in range(3):
        torch.save(model.state_dict(), ckpt / f"reward_model_190000_{member}.pt")
    n = MIN_PAIRS
    # Label 0, equal model sums (z = 0): every flip is rejected. Δg = g(1) − g(3).
    seg1 = np.ones((n, 1, 1), dtype=np.float32)
    seg2 = np.full((n, 1, 1), 3.0, dtype=np.float32)
    np.savez(
        ckpt / "prefbuf_190000.npz",
        buffer_seg1=seg1,
        buffer_seg2=seg2,
        buffer_label=np.zeros((n, 1), dtype=np.float32),
        r_seg1=np.zeros((n, 1), dtype=np.float32),
        r_seg2=np.ones((n, 1), dtype=np.float32),
        r_flat=np.array([99.0]),
    )
    np.savez(
        ckpt / "archive_190000.npz",
        step=np.int64(190_000),
        n_episodes=np.int64(1),
        episode_lengths=np.array([1], dtype=np.int32),
        episode_starts=np.array([0], dtype=np.int64),
        sa_flat=np.array([[3.0]], dtype=np.float32),
        r_flat=np.array([[99.0]], dtype=np.float32),
    )
    np.savez(
        ckpt / "archive_150000.npz",
        step=np.int64(150_000),
        n_episodes=np.int64(1),
        episode_lengths=np.array([1], dtype=np.int32),
        episode_starts=np.array([0], dtype=np.int64),
        sa_flat=np.array([[1.0]], dtype=np.float32),
        r_flat=np.array([[99.0]], dtype=np.float32),
    )
    loaded = load_npz_keys(ckpt / "archive_190000.npz", ARCHIVE_KEYS)
    assert "r_flat" not in loaded
    result = analyze_checkpoint(ckpt, role="synthetic", seed=1, bias=None)
    m = _closed_form_step(3.0) - _closed_form_step(1.0)
    mhat = m / np.linalg.norm(m)
    delta = _closed_form_step(1.0) - _closed_form_step(3.0)
    assert result.realized_accuracy == 0.0
    assert result.n_flipped == n
    assert result.reproduction_fraction == 0.0
    assert result.reproduced.mhat_mean is None
    assert result.rejected.n == n
    assert result.rejected.mhat_mean == pytest.approx(float(delta @ mhat), abs=1e-6)
    assert result.rejected.mhat_lo == pytest.approx(result.rejected.mhat_mean, abs=1e-6)
    assert result.u_defined is False


def test_report_order_states_only_the_preregistered_reading():
    row = _run(
        seed=12348,
        labels=np.zeros(MIN_PAIRS),
        r1=np.zeros(MIN_PAIRS),
        r2=np.ones(MIN_PAIRS),
        sum1=np.ones(MIN_PAIRS),
        sum2=np.zeros(MIN_PAIRS),
        delta=_repeat([1.0, 0.0], MIN_PAIRS),
    )
    text = render_report(
        reading=READING_REFUTES,
        mean_12348=1.0,
        mean_20011=1.0,
        mean_20012=0.0,
        rows=[row],
        replication="match",
    )
    assert text.index("## Pre-registered reading") < text.index("## Per-run table")
    assert text.index("## Per-run table") < text.index("## Replication")
    assert text.index("## Replication") < text.index("## Limitations")
    assert "\nrefutes\n" in text
    assert "supports location-specific memorization" in text
    assert "PASS" not in text
    assert "FAIL" not in text
    assert "One pair of interest" in text
    assert "Three seeds" in text
