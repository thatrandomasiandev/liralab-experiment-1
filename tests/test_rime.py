"""Reference and can-it-fire checks for the RIME formulas in docs/RIME_SPEC.md.

Hand values were computed from the official code's arithmetic, not from the
paper's equations. Where those differ, the test pins the code.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from nsd.rime import (
    KLRunningStats,
    StateEntStats,
    beta_schedule,
    buffer_prob_std,
    critic_intrinsic_target,
    discriminator_precision_recall,
    lower_threshold,
    num_warmup_steps,
    paper_eq9_target,
    preference_cross_entropy,
    reward_model_warm_target,
    selection_masks,
    targets_from_labels,
    training_indices,
    upper_threshold,
    warm_start_loss,
    warmup_multiplier,
)


def test_beta_schedule_matches_hand_values():
    # max(1, 3 - (3-1)/60 * t) = max(1, 3 - t/30)
    assert beta_schedule(0) == 3.0
    assert beta_schedule(30) == 2.0
    assert beta_schedule(60) == 1.0
    assert beta_schedule(90) == 1.0
    # Paper k=1/30 is not the code's k. These defaults happen to agree.
    assert beta_schedule(30, k_code=60) == max(1.0, 3.0 - (1.0 / 30.0) * 30)


def test_thresholds_match_hand_values():
    tau_upper = upper_threshold(0.001)
    assert tau_upper == pytest_log_1000()
    assert math.isclose(tau_upper, 3.0 * math.log(10.0), rel_tol=0.0, abs_tol=1e-15)

    tau_lower, base, uncertainty = lower_threshold(0.0, 0.5, 3.0, 1.0)
    assert base == -math.log(1e-8)
    assert uncertainty == 3.0
    assert tau_lower == -math.log(1e-8) + 3.0

    # Cap: β * var = 6, code returns 3.
    _, _, capped = lower_threshold(0.2, 0.5, 3.0, 2.0)
    assert capped == 3.0
    # 'prob' is not capped.
    _, _, raw = lower_threshold(0.2, 0.5, 3.0, 2.0, variance_mode="prob", prob_std=2.0)
    assert raw == 6.0


def pytest_log_1000() -> float:
    return float(-np.log(0.001))


def test_prob_std_matches_torch():
    values = np.array([0.2, 0.5, 0.9, 0.1], dtype=np.float64)
    torch_std = float(torch.std(torch.tensor(values), unbiased=True))
    assert buffer_prob_std(values) == torch_std


def test_kl_running_stats_hand_update():
    stats = KLRunningStats()
    assert stats.max == 0.0
    assert stats.var == 1.0
    stats.update(np.array([1.0, 3.0]))
    assert stats.mean == 0.2
    assert stats.var == 1.0
    assert math.isclose(stats.max, 0.3, rel_tol=0.0, abs_tol=1e-15)
    assert stats.count == 2
    stats.update(np.array([]))
    assert stats.count == 2


def test_selection_overlap_is_trained_twice_on_the_flipped_label():
    # Strict inequalities make overlap and exclusion mutually exclusive.
    # Overlap exists only while τ_lower > τ_upper.
    scores = np.array([0.5, 10.0, 30.0])
    tau_lower, tau_upper = 21.0, 7.0
    kept, flip, excluded, overlap, trust = selection_masks(scores, tau_lower, tau_upper)
    assert kept.tolist() == [True, False, False]
    assert flip.tolist() == [False, True, True]
    assert excluded.tolist() == [False, False, False]
    assert overlap.tolist() == [False, True, False]
    assert trust.tolist() == [True, True, False]
    index, flip_index = training_indices(trust, flip)
    assert index.tolist() == [0, 1, 1, 2]
    assert flip_index.tolist() == [1, 2]

    # Once τ_lower drops below τ_upper the middle band is excluded and overlap is empty.
    scores_late = np.array([1.0, 8.0, 20.0])
    kept_l, flip_l, excluded_l, overlap_l, trust_l = selection_masks(
        scores_late, 4.0, 12.0
    )
    assert kept_l.tolist() == [True, False, False]
    assert excluded_l.tolist() == [False, True, False]
    assert flip_l.tolist() == [False, False, True]
    assert overlap_l.tolist() == [False, False, False]
    assert trust_l.tolist() == [True, False, False]

    # First-update thresholds: τ_lower > τ_upper, so nothing is excluded.
    first_lower, _, _ = lower_threshold(0.0, 0.5, 3.0, 1.0)
    first_upper = upper_threshold(0.001)
    assert first_lower > first_upper
    mid = np.array([(first_lower + first_upper) / 2.0])
    kept0, flip0, excluded0, overlap0, _ = selection_masks(mid, first_lower, first_upper)
    assert overlap0.tolist() == [True]
    assert excluded0.tolist() == [False]
    assert kept0.tolist() == [False]
    assert flip0.tolist() == [True]


def test_cross_entropy_not_kl_on_equal_labels():
    predict = np.array([[0.5, 0.5]])
    target = targets_from_labels(np.array([-1.0]), label_margin=0.0, teacher_eps_equal=0.1)
    score = float(preference_cross_entropy(predict, target)[0])
    # H(target, predict) = ln 2. KL(target || predict) = 0.
    assert math.isclose(score, math.log(2.0), rel_tol=0.0, abs_tol=1e-12)


def test_warmup_and_step_count():
    assert warmup_multiplier(0, 50) == 0.0
    assert warmup_multiplier(1, 50) == 0.02
    assert warmup_multiplier(25, 50) == 0.5
    assert warmup_multiplier(50, 50) == 1.0
    assert warmup_multiplier(51, 50) == 1.0
    assert num_warmup_steps(1000, 100, 15) == 50


def test_state_entropy_tracker_copies_the_addition_bug():
    stats = StateEntStats()
    stats.update(np.array([1.0, 3.0, 2.0]))
    # Hand: mean + delta + n / total, delta = 2 - 0, n = 3, total = 1e-4 + 3.
    total = 1e-4 + 3.0
    expected_mean = 0.0 + 2.0 + 3.0 / total
    assert math.isclose(stats.mean, expected_mean, rel_tol=0.0, abs_tol=1e-12)
    assert stats.ent_min == 1.0
    assert stats.ent_max == 3.0
    torch_var = float(torch.var(torch.tensor([1.0, 3.0, 2.0]), unbiased=True))
    assert math.isclose(torch_var, 1.0, rel_tol=0.0, abs_tol=1e-12)


def test_warm_start_loss_is_the_code_objective_not_eq9():
    entropy = np.array([1.0, 3.0])
    target = reward_model_warm_target(entropy, mean=2.0, std=1.0, ent_min=0.0, ent_max=4.0)
    assert np.allclose(target, np.array([-0.5, 0.5]))
    paper = paper_eq9_target(entropy, mean=2.0, std=1.0)
    critic = critic_intrinsic_target(entropy, mean=2.0, std=1.0)
    assert np.allclose(paper, np.array([-1.0 / 3.0, 1.0 / 3.0]))
    assert np.allclose(critic, paper)
    assert not np.allclose(target, paper)

    zeros = np.zeros((3, 2))
    assert warm_start_loss(zeros, target) == 0.75

    # Minimizer of the summed mean-square is the code target.
    pred = np.zeros(2, dtype=np.float64)
    loss0 = warm_start_loss(pred, target)
    for _ in range(200):
        grad = 2.0 * (pred - target) / pred.size
        pred = pred - 0.5 * grad
    assert warm_start_loss(pred, target) < loss0
    assert np.allclose(pred, target, atol=1e-6)
    assert not np.allclose(pred, paper, atol=1e-2)


def test_discriminator_catches_planted_flips_and_ignores_a_clean_buffer():
    # First-update threshold: ρ=0, var=1, α=0.5, β=3.
    tau_lower, _, _ = lower_threshold(0.0, 0.5, 3.0, 1.0)
    tau_upper = upper_threshold(0.001)
    n_clean, n_flip = 60, 40
    n = n_clean + n_flip
    # Confident and correct on clean pairs; confident and wrong on flipped pairs.
    predict = np.zeros((n, 2), dtype=np.float64)
    labels = np.zeros(n, dtype=np.float64)
    predict[:n_clean, 0] = 0.999
    predict[:n_clean, 1] = 0.001
    labels[:n_clean] = 0.0
    predict[n_clean:, 0] = 1e-8
    predict[n_clean:, 1] = 1.0 - 1e-8
    labels[n_clean:] = 0.0  # annotated 0, but the model puts mass on 1
    target = targets_from_labels(labels, 0.0, 0.0)
    scores = preference_cross_entropy(predict, target)
    kept, flip, excluded, overlap, _trust = selection_masks(scores, tau_lower, tau_upper)
    caught = flip | excluded
    assert int(caught[n_clean:].sum()) == n_flip
    assert int(caught[:n_clean].sum()) == 0
    assert int(overlap[n_clean:].sum()) == n_flip
    assert int(kept[:n_clean].sum()) == n_clean

    # Clean buffer: every annotation matches a peaked prediction.
    clean_n = 200
    clean_predict = np.tile(np.array([0.99, 0.01]), (clean_n, 1))
    clean_labels = np.zeros(clean_n)
    clean_scores = preference_cross_entropy(
        clean_predict, targets_from_labels(clean_labels, 0.0, 0.0)
    )
    kept_c, flip_c, excluded_c, overlap_c, _ = selection_masks(clean_scores, tau_lower, tau_upper)
    assert int(flip_c.sum()) == 0
    assert int(excluded_c.sum()) == 0
    assert int(overlap_c.sum()) == 0
    assert int(kept_c.sum()) == clean_n


def test_precision_recall_uses_r_seg_and_drops_ties():
    labels = np.array([0.0, 0.0, 1.0, 0.0])
    # oracle: 0, 1, 1, tie. Stored label 0 on the second pair is a true corruption.
    r1 = np.array([2.0, 0.0, 0.0, 1.0])
    r2 = np.array([1.0, 3.0, 1.0, 1.0])
    kept = np.array([True, False, True, False])
    precision, recall = discriminator_precision_recall(labels, r1, r2, kept)
    # Usable pairs 0, 1, 2. True corrupt = {1}. Pred corrupt = {1}. Tie dropped.
    assert precision == 1.0
    assert recall == 1.0
    nan_p, nan_r = discriminator_precision_recall(
        labels, np.array([np.nan, np.nan, np.nan, np.nan]), r2, kept
    )
    assert math.isnan(nan_p) and math.isnan(nan_r)
