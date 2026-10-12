"""CPU checks for Tier 2 relabeling and the IQL smoke."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from tier2.bound import bernstein_cs_reward, bound_implementation, score_bernstein_cs
from tier2.iql import hyperparameters_for, train_iql
from tier2.noise import apply_extra_flips
from tier2.relabel import relabel_transitions
from tier2.score import d4rl_normalized_score
from tier2.sources import load_preference_labels


def _linear() -> nn.Linear:
    layer = nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        layer.weight.fill_(1.0)
    return layer


def test_bernstein_formula_on_a_one_dimensional_linear_model():
    layer = _linear()
    x = np.array([[2.0]])
    h = np.array([[1.0]])
    v = np.array([0.5])
    m = np.array([[0.25]])
    delta = np.array([[3.0]])
    p = np.array([0.5])
    length = float(np.log(20.0))
    radius = 6.0
    t = 2.0 * length + np.sqrt(4.0 * length**2 + 2.0 * length)
    expected = 2.0 + 1.0 - t
    got = bernstein_cs_reward(layer, x, h, v, m, delta, p)
    assert got.shape == (1,)
    assert got[0] == pytest.approx(expected)
    assert score_bernstein_cs(layer, x, h, v, m, delta, p)[0] == pytest.approx(expected)
    assert radius == 6.0


def test_bound_implementation_is_local_until_flap_grows_a_bound_argument():
    assert bound_implementation() == "tier2.bound.bernstein_cs_reward"


def _bundle(seed: int = 0):
    generator = np.random.Generator(np.random.PCG64(seed))
    n_pairs, length, width, n_rows = 8, 2, 3, 5
    seg1 = generator.normal(size=(n_pairs, length, width))
    seg2 = generator.normal(size=(n_pairs, length, width))
    labels = np.array([0, 1, 0, 1, -1, 1, 0, 1])
    features = generator.normal(size=(n_rows, width))
    return features, seg1, seg2, labels


def _relabel(correction: bool, p_override):
    features, seg1, seg2, labels = _bundle()
    return relabel_transitions(
        features,
        seg1,
        seg2,
        labels,
        seed=0,
        correction=correction,
        p_override=p_override,
        ensemble_size=2,
        hidden=4,
        n_layers=1,
        epochs=2,
        rime_updates=1,
        n_folds=2,
        fold_steps=1,
    )


def test_flap_matches_r_hat_when_the_correction_is_off():
    result = _relabel(False, None)
    assert result.rewards["flap"] == pytest.approx(result.rewards["r_hat"])
    for name, values in result.rewards.items():
        assert values.shape == result.rewards["r_hat"].shape
        assert np.isfinite(values).all(), name


def test_flap_matches_r_hat_when_flip_probabilities_are_zero():
    labels = _bundle()[3]
    result = _relabel(True, np.zeros(labels.shape[0]))
    assert result.rewards["flap"] == pytest.approx(result.rewards["r_hat"])


def test_extra_flips_touch_only_the_requested_fraction_of_nontie_labels():
    labels = np.array([0, 1, -1, 0, 1, -1, 0, 1, 0, 1, 0, 1])
    flipped = apply_extra_flips(labels, 0.1, seed=3)
    hard = (labels == 0) | (labels == 1)
    changed = np.flatnonzero(flipped != labels)
    assert changed.size == 1
    assert hard[changed].all()
    assert np.array_equal(flipped[labels == -1], labels[labels == -1])
    assert np.array_equal(apply_extra_flips(labels, 0.0, seed=3), labels)


def test_normalized_score_on_a_fake_return():
    assert d4rl_normalized_score(150.0, 50.0, 250.0) == pytest.approx(50.0)


def test_iql_smoke_does_not_crash_and_a_seeded_rerun_matches():
    generator = np.random.Generator(np.random.PCG64(1))
    n, obs_dim, act_dim = 24, 4, 2
    observations = generator.normal(size=(n, obs_dim))
    actions = generator.normal(size=(n, act_dim))
    nxt = generator.normal(size=(n, obs_dim))
    rewards = generator.normal(size=n)
    terminals = np.zeros(n)
    terminals[-1] = 1.0
    hyper = hyperparameters_for("locomotion")
    first = train_iql(
        observations, actions, nxt, rewards, terminals, hyper, seed=7, steps=3, batch_size=8
    )
    second = train_iql(
        observations, actions, nxt, rewards, terminals, hyper, seed=7, steps=3, batch_size=8
    )
    assert np.isfinite(first.value_loss)
    assert np.isfinite(first.q_loss)
    assert np.isfinite(first.actor_loss)
    left = first.agent.state_dict()
    right = second.agent.state_dict()
    assert left.keys() == right.keys()
    for key in left:
        assert torch.equal(left[key], right[key]), key


def test_label_loader_reads_a_local_directory_and_refuses_phase2_names(tmp_path: Path):
    folder = tmp_path / "walker2d-medium-replay-v2_human_labels"
    folder.mkdir()
    payload = np.arange(4)
    for name in (
        "human_label_domain_mujoco_env_walker2d-medium-replay-v2_num_4_len_2_x.pkl",
        "indices_1_domain_mujoco_env_walker2d-medium-replay-v2_num_4_len_2_x.pkl",
        "indices_2_domain_mujoco_env_walker2d-medium-replay-v2_num_4_len_2_x.pkl",
    ):
        with (folder / name).open("wb") as handle:
            pickle.dump(payload, handle)
    loaded = load_preference_labels(tmp_path, "walker2d-medium-replay-v2")
    assert loaded.n_labels == 4
    assert loaded.labels.dtype == payload.dtype
    with pytest.raises(ValueError):
        load_preference_labels(tmp_path / "phase2" / "train.csv", "walker2d-medium-replay-v2")
