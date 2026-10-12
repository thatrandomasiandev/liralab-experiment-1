"""Fidelity checks for the tier-1 baselines. No published returns."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "BPref"))

import reward_model as reward_model_module
from nsd.flap import enslcb_reward
from nsd.mcp import apply_mixup
from nsd.qpa import completed_episodes_retained, hybrid_batch_sizes, onpolicy_window

reward_model_module.device = "cpu"
from reward_model import RewardModel  # noqa: E402


def _model(**kwargs) -> RewardModel:
    args = dict(
        ensemble_size=1,
        size_segment=4,
        capacity=16,
        mb_size=4,
        activation="tanh",
    )
    args.update(kwargs)
    return RewardModel(2, 1, **args)


def _feed_episodes(model: RewardModel, n_episodes: int, length: int, mark: float) -> None:
    for episode in range(n_episodes):
        for step in range(length):
            obs = np.array([mark + episode, float(step)], dtype=np.float32)
            act = np.array([0.0], dtype=np.float32)
            done = step == length - 1
            model.add_data(obs, act, 0.0, done)


def test_qpa_hybrid_split_matches_the_upstream_ints():
    # agent/sac.py update_onpolicy_sample at AIR-DI/QPA 20297eb.
    assert hybrid_batch_sizes(1024, 0.5) == (512, 512)
    assert hybrid_batch_sizes(7, 0.5) == (3, 3)


def test_qpa_onpolicy_window_is_the_last_n_episodes_clamped_at_zero():
    # sample_onpolicy: randint(idx - size * episode_len, idx).
    assert onpolicy_window(2500, 2, 1000) == (500, 2500)
    assert onpolicy_window(40, 10, 1000) == (0, 40)


def test_qpa_fifo_drops_episodes_older_than_n():
    # reward_model.add_data drops when len(inputs) > max_size on the done step.
    assert completed_episodes_retained(11, 10) == 10
    model = _model(qpa=True, qpa_n=2, max_size=100)
    assert model.max_size == 2
    _feed_episodes(model, 3, length=2, mark=10.0)
    completed = [row for row in model.inputs if len(row)]
    assert len(completed) == 2
    marks = [float(np.asarray(row)[0, 0]) for row in completed]
    assert 10.0 not in marks
    assert marks == [11.0, 12.0]


def test_qpa_off_keeps_the_constructor_fifo_capacity():
    model = _model(qpa=False, qpa_n=2, max_size=7)
    assert model.max_size == 7
    assert model.qpa is False


def test_mcp_mixup_is_one_lambda_on_segments_and_soft_labels():
    # vanilla_reward_model_mixup.mixup_batch at JongKook-Heo/MCP b1cd9c5.
    sa1 = np.array([[[1.0, 0.0]], [[0.0, 4.0]]], dtype=np.float64)
    sa2 = np.array([[[3.0, 0.0]], [[0.0, 8.0]]], dtype=np.float64)
    target = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    mixed1, mixed2, mixed_y = apply_mixup(sa1, sa2, target, lam=0.25, indices=np.array([1, 0]))
    np.testing.assert_allclose(mixed1[0], 0.25 * sa1[0] + 0.75 * sa1[1])
    np.testing.assert_allclose(mixed2[1], 0.25 * sa2[1] + 0.75 * sa2[0])
    np.testing.assert_allclose(mixed_y[0], np.array([0.25, 0.75]))


def test_enslcb_flag_is_mean_minus_z_times_population_std():
    torch.manual_seed(0)
    model = _model(ensemble_size=3, enslcb=True, flap=False, flap_z=1.64)
    x = np.zeros((5, 3), dtype=np.float32)
    got = np.asarray(model.r_hat_batch(x), dtype=np.float64).reshape(-1)
    members = []
    for member in model.ensemble:
        with torch.no_grad():
            pred = member(torch.from_numpy(x).float()).cpu().numpy().reshape(-1)
        members.append(pred)
    stacked = np.stack(members, axis=0)
    expect = stacked.mean(axis=0) - 1.64 * stacked.std(axis=0, ddof=0)
    np.testing.assert_allclose(got, expect, atol=1e-6)
    np.testing.assert_allclose(got, enslcb_reward(model.ensemble, x, z=1.64), atol=1e-6)


def test_enslcb_off_is_the_ensemble_mean():
    torch.manual_seed(1)
    model = _model(ensemble_size=3, enslcb=False, flap=False)
    x = np.zeros((4, 3), dtype=np.float32)
    got = np.asarray(model.r_hat_batch(x), dtype=np.float64).reshape(-1)
    members = []
    for member in model.ensemble:
        with torch.no_grad():
            pred = member(torch.from_numpy(x).float()).cpu().numpy().reshape(-1)
        members.append(pred)
    np.testing.assert_allclose(got, np.mean(np.stack(members, axis=0), axis=0))


def test_qpa_and_rime_compose_on_the_same_model():
    model = _model(qpa=True, qpa_n=10, rime=True, flap=False)
    assert model.max_size == 10
    assert model.rime is True
    acc = model.train_reward()
    assert acc.shape == (1,)
    assert model.last_rime_log is None


def test_flap_on_qpa_keeps_both_switches():
    model = _model(qpa=True, qpa_n=10, flap=True, flap_comparator="none")
    assert model.qpa is True
    assert model.max_size == 10
    assert model.flap is True
    assert model._flap_state is None


def test_rime_and_flap_compose_filter_then_wrap():
    model = _model(rime=True, flap=True, flap_comparator="zhu", flap_fold_steps=1, flap_folds=2)
    assert model.rime is True
    assert model.flap_comparator == "zhu"
    # Empty buffer: RIME returns before any label edit. FLAP has nothing to wrap.
    model.train_reward()
    assert model.last_rime_log is None
    assert model._flap_state is None


def test_zhu_and_sandwich_comparators_reach_the_reward_call():
    from nsd import flap as flap_module

    seen = []

    def _capture(models, states, x, z, comparator, bound="normal_z"):
        seen.append(comparator)
        return np.zeros(np.asarray(x).shape[0], dtype=np.float64)

    original = flap_module.ensemble_corrected_reward
    flap_module.ensemble_corrected_reward = _capture
    try:
        for name in ("zhu", "sandwich"):
            model = _model(flap=True, flap_comparator=name)
            model._flap_state = (object(),)
            model.r_hat(np.zeros((2, 3), dtype=np.float32))
        assert seen == ["zhu", "sandwich"]
    finally:
        flap_module.ensemble_corrected_reward = original


def test_mcp_train_step_runs_the_mixup_loss():
    torch.manual_seed(0)
    np.random.seed(0)
    model = _model(mcp=True, mcp_alpha=8.0, mcp_original_concat=True, ensemble_size=1)
    model.buffer_seg1[0] = 0
    model.buffer_seg2[0] = 1
    model.buffer_label[0] = 1
    model.buffer_seg1[1] = 1
    model.buffer_seg2[1] = 0
    model.buffer_label[1] = 0
    model.buffer_index = 2
    acc = model._train_reward_mcp()
    assert acc.shape == (1,)
    assert 0.0 <= float(acc[0]) <= 1.0


def test_replay_onpolicy_indices_stay_inside_the_qpa_window():
    from replay_buffer import ReplayBuffer

    buf = ReplayBuffer((2,), (1,), capacity=50, device="cpu", max_episode_len=4)
    for i in range(20):
        obs = np.array([float(i), 0.0], dtype=np.float32)
        buf.add(obs, np.array([0.0], dtype=np.float32), 0.0, obs, 0.0, 0.0)
    bounds = {}
    real = np.random.randint

    def _capture(low, high, size):
        bounds["low"] = int(low)
        bounds["high"] = int(high)
        return real(low, high, size=size)

    np.random.randint = _capture
    try:
        buf.sample_onpolicy(6, n_episodes=2)
    finally:
        np.random.randint = real
    assert bounds == {"low": 12, "high": 20}
