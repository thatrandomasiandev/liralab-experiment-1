"""FLAP core: Newton sign, cached v/M, folds, and EM. See docs/FLAP_SPEC.md."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from hypothesis import given, settings
from hypothesis import strategies as st

from nsd.flap import (
    Z_DEFAULT,
    assemble,
    assign_folds,
    b_max_of,
    bernstein_width,
    em_flip_rate,
    enslcb_reward,
    explicit_label_sum,
    flap_reward,
    forward_reward,
    h_inv_norm,
    kfold_flip_posterior,
    lambda_from_rule,
    last_layer_grad,
    oriented_delta,
    precompute,
    precompute_bound,
    quadratic_penalty,
    sandwich_matrix,
    sandwich_reward,
    stored_label_prob,
    zhu_reward,
)

# Worked step in docs/FLAP_SPEC.md Section 1.4.
_SEG1 = np.array([1.2, 0.2, -0.7])
_SEG2 = np.array([-0.4, 1.1, 0.3])
_LABELS = np.array([0, 1, 0])
_LAM = 1e-2
_W_MLE = 0.7353972125943649
_DI_AT_07 = -0.7224847180700597


def _fit_worked(y: np.ndarray, w0: float) -> tuple[float, float, np.ndarray]:
    """Independent Newton loop on the summed logistic loss plus a ridge."""
    w = float(w0)
    delta = np.where(y == 1, _SEG2 - _SEG1, _SEG1 - _SEG2)
    for _ in range(40):
        s0 = w * _SEG1
        s1 = w * _SEG2
        p0 = 1.0 / (1.0 + np.exp(-(s0 - s1)))
        q = np.where(y == 0, p0, 1.0 - p0)
        grad = float(np.sum((q - 1.0) * delta) + _LAM * w)
        hess = float(np.sum(q * (1.0 - q) * delta**2) + _LAM)
        step = grad / hess
        w -= step
        if abs(step) < 1e-15:
            break
    s0 = w * _SEG1
    s1 = w * _SEG2
    p0 = 1.0 / (1.0 + np.exp(-(s0 - s1)))
    q = np.where(y == 0, p0, 1.0 - p0)
    hess = float(np.sum(q * (1.0 - q) * delta**2) + _LAM)
    return w, hess, delta


def _zero_linear() -> nn.Linear:
    torch.manual_seed(0)
    layer = nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        layer.weight.zero_()
    return layer


def test_di_matches_one_newton_step_on_a_linear_model():
    w, hess, delta = _fit_worked(_LABELS, 0.0)
    assert w == pytest.approx(_W_MLE, abs=1e-12)
    flipped = _LABELS.copy()
    flipped[1] = 1 - flipped[1]
    # One Newton step of the flipped loss, from the old minimizer, using that
    # loss's own gradient and Hessian (the Gauss-Newton matrix is unchanged).
    s0 = w * _SEG1
    s1 = w * _SEG2
    p0 = 1.0 / (1.0 + np.exp(-(s0 - s1)))
    q_new = np.where(flipped == 0, p0, 1.0 - p0)
    delta_new = np.where(flipped == 1, _SEG2 - _SEG1, _SEG1 - _SEG2)
    grad_new = float(np.sum((q_new - 1.0) * delta_new) + _LAM * w)
    hess_new = float(np.sum(q_new * (1.0 - q_new) * delta_new**2) + _LAM)
    w_newton = w - grad_new / hess_new

    q_old = np.where(_LABELS == 0, p0, 1.0 - p0)
    h, v, _m = assemble(delta.reshape(-1, 1), q_old, np.zeros(3), _LAM)
    # The formula uses the original orientation. p is a one-hot on the flipped row
    # so g^T v equals d_i.
    h, v, m = assemble(delta.reshape(-1, 1), q_old, np.array([0.0, 1.0, 0.0]), _LAM)
    assert h[0, 0] == pytest.approx(hess, abs=1e-12)
    assert m[0, 0] == pytest.approx(0.0, abs=1e-12)
    x = 0.7
    di = float(v[0] * x)
    assert di == pytest.approx(_DI_AT_07, abs=1e-12)
    assert di == pytest.approx((w_newton - w) * x, abs=1e-12)
    assert hess_new == pytest.approx(hess, abs=1e-12)
    # A fully converged refit is a different number: the formula is one step.
    w_refit, _, _ = _fit_worked(flipped, w)
    assert abs((w_refit - w) * x - di) > 1e-2


def test_precomputed_v_and_m_match_the_explicit_sum():
    torch.manual_seed(4)
    layer = nn.Linear(2, 1, bias=False).double()
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.3, -0.2]], dtype=torch.float64))
    rng = np.random.default_rng(4)
    n = 5
    seg1 = rng.normal(size=(n, 2))
    seg2 = rng.normal(size=(n, 2))
    labels = rng.integers(0, 2, size=n)
    p = rng.uniform(0.0, 0.4, size=n)
    h, v, m = precompute((seg1, seg2), labels, p, layer, damping=1e-2)
    g0 = last_layer_grad(layer, seg1)
    g1 = last_layer_grad(layer, seg2)
    delta = oriented_delta(g0, g1, labels)
    probe = rng.normal(size=(3, 2))
    g = last_layer_grad(layer, probe)
    mean, var = explicit_label_sum(g, delta, p, h)
    np.testing.assert_allclose(g @ v, mean, atol=1e-10)
    np.testing.assert_allclose(quadratic_penalty(g, m) ** 2, var, atol=1e-10)
    # s_raw * Δ_raw equals -Δ_oriented, so the toy writing matches v.
    delta_raw = g1 - g0
    s_raw = 1.0 - 2.0 * labels.astype(np.float64)
    np.testing.assert_allclose(s_raw[:, None] * delta_raw, -delta, atol=1e-10)


def test_zero_flip_probability_leaves_the_reward_unchanged():
    layer = _zero_linear()
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.4]], dtype=torch.float64))
    seg1 = np.array([[1.0], [0.0], [-0.5]])
    seg2 = np.array([[0.0], [1.0], [0.2]])
    labels = np.array([0, 1, 0])
    p = np.zeros(3)
    _h, v, m = precompute((seg1, seg2), labels, p, layer, damping=1e-3)
    x = np.array([[0.2], [-0.4], [1.5]])
    got = flap_reward(layer, x, v, m, z=Z_DEFAULT)
    np.testing.assert_allclose(got, forward_reward(layer, x), atol=1e-12)


def test_zhu_matches_flap_on_the_r6_point_and_diverges_when_p_varies():
    layer = _zero_linear()
    seg1 = np.array([[1.0], [0.0]])
    seg2 = np.array([[0.0], [1.0]])
    labels = np.array([0, 0])
    p = np.array([0.5, 0.5])
    h, v, m = precompute((seg1, seg2), labels, p, layer, damping="none")
    assert v[0] == pytest.approx(0.0, abs=1e-12)
    assert h[0, 0] == pytest.approx(0.5, abs=1e-12)
    assert m[0, 0] == pytest.approx(2.0, abs=1e-12)
    x = np.array([[0.3]])
    np.testing.assert_allclose(
        flap_reward(layer, x, v, m, z=Z_DEFAULT),
        zhu_reward(layer, x, h, z=Z_DEFAULT),
        atol=1e-12,
    )
    h_het, v_het, m_het = precompute(
        (seg1, seg2), labels, np.array([0.1, 0.9]), layer, damping="none"
    )
    assert abs(float(v_het[0])) > 0.1
    flap_het = flap_reward(layer, x, v_het, m_het, z=Z_DEFAULT)
    zhu_het = zhu_reward(layer, x, h_het, z=Z_DEFAULT)
    assert abs(float(flap_het[0] - zhu_het[0])) > 1e-3


def test_sandwich_uses_in_sample_residuals_not_flip_weights():
    delta = np.array([[1.0], [-1.0]])
    q_class1 = np.array([0.2, 0.8])
    labels = np.array([0.0, 1.0])
    h = np.array([[2.0]])
    m = sandwich_matrix(delta, q_class1, labels, h)
    # (0.2-0)^2 + (0.8-1)^2 = 0.08, and each |Δ|=1, H^{-1}=1/2.
    # M = (1/2) * 0.08 * (1/2) = 0.02.
    assert m[0, 0] == pytest.approx(0.02, abs=1e-12)
    layer = _zero_linear()
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.5]], dtype=torch.float64))
    x = np.array([[0.4]])
    got = sandwich_reward(layer, x, m, z=1.0)
    g = last_layer_grad(layer, x)
    expected = forward_reward(layer, x) - np.sqrt(quadratic_penalty(g, m) ** 2)
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_enslcb_is_mean_minus_z_times_population_std():
    torch.manual_seed(3)
    first = nn.Linear(1, 1, bias=False).double()
    second = nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        first.weight.copy_(torch.tensor([[1.0]], dtype=torch.float64))
        second.weight.copy_(torch.tensor([[3.0]], dtype=torch.float64))
    x = np.array([[2.0]])
    got = enslcb_reward((first, second), x, z=1.64)
    # Rewards 2 and 6. Mean 4. Population std 2.
    assert got[0] == pytest.approx(4.0 - 1.64 * 2.0, abs=1e-12)


def test_folds_are_deterministic_and_cover_every_index_once():
    first = assign_folds(20, 5, seed=7)
    second = assign_folds(20, 5, seed=7)
    np.testing.assert_array_equal(first, second)
    assert set(first.tolist()) == {0, 1, 2, 3, 4}
    counts = np.bincount(first, minlength=5)
    assert counts.max() - counts.min() <= 1
    assert assign_folds(20, 5, seed=8).tolist() != first.tolist()
    short = assign_folds(3, 5, seed=1)
    assert set(short.tolist()) == {0, 1, 2}
    assert short.shape == (3,)


def test_em_recovers_the_empirical_flip_rate_and_respects_a_prior():
    rng = np.random.default_rng(0)
    n = 4000
    flip = rng.random(n) < 0.2
    q = np.where(flip, 1e-6, 1.0 - 1e-6)
    eps, _p, _per = em_flip_rate(q)
    assert eps == pytest.approx(float(flip.mean()), abs=1e-3)
    assert 0.0 <= eps <= 0.49
    # A strong prior pulls a single uncertain label off the MLE.
    mle, _, _ = em_flip_rate(np.array([0.5]))
    shrunk, _, _ = em_flip_rate(np.array([0.5]), prior=(2.0, 40.0))
    # At q=0.5 the posterior equals ε, so the MLE stays at the init 0.1.
    # Beta(2, 40) has mean 2/42, and that is the fixed point of the prior M-step.
    assert mle == pytest.approx(0.1, abs=1e-9)
    assert shrunk == pytest.approx(2.0 / 42.0, abs=1e-6)
    assert shrunk < mle


def test_kfold_assignment_does_not_advance_global_generators():
    torch.manual_seed(11)
    np.random.seed(11)
    torch_before = torch.get_rng_state().clone()
    numpy_before = np.random.get_state()
    torch.manual_seed(11)
    expected = torch.rand(4).clone()

    def build() -> nn.Linear:
        return nn.Linear(1, 1, bias=False).double()

    seg1 = np.array([[0.0], [1.0], [0.2], [-0.3]])
    seg2 = np.array([[1.0], [0.0], [-0.4], [0.5]])
    labels = np.array([0, 1, 0, 1])
    torch.manual_seed(11)
    np.random.seed(11)
    posterior = kfold_flip_posterior(
        seg1,
        seg2,
        labels,
        mode="full",
        n_folds=2,
        seed=5,
        build_model=build,
        steps=3,
        lr=1e-2,
    )
    assert posterior.p.shape == (4,)
    assert set(posterior.fold_id.tolist()) <= {0, 1}
    assert np.all((posterior.p >= 0.0) & (posterior.p <= 1.0))
    torch.testing.assert_close(torch.get_rng_state(), torch_before)
    after = np.random.get_state()
    assert after[0] == numpy_before[0]
    np.testing.assert_array_equal(after[1], numpy_before[1])
    assert after[2:] == numpy_before[2:]
    torch.testing.assert_close(torch.rand(4), expected)


def test_last_layer_mode_holds_out_each_index_and_matches_a_second_call():
    torch.manual_seed(9)
    base = nn.Sequential(nn.Linear(1, 1, bias=False), nn.Tanh()).double()

    def build() -> nn.Module:
        return nn.Sequential(nn.Linear(1, 1, bias=False), nn.Tanh()).double()

    seg1 = np.array([[0.2], [0.5], [-0.4], [0.1], [0.8]])
    seg2 = np.array([[-0.3], [0.1], [0.6], [0.4], [-0.2]])
    labels = np.array([0, 1, 0, 1, 0])
    kwargs = dict(
        mode="last_layer",
        n_folds=5,
        seed=3,
        build_model=build,
        steps=4,
        lr=1e-2,
        base_model=base,
        update_index=2,
    )
    first = kfold_flip_posterior(seg1, seg2, labels, **kwargs)
    second = kfold_flip_posterior(seg1, seg2, labels, **kwargs)
    np.testing.assert_array_equal(first.fold_id, second.fold_id)
    np.testing.assert_allclose(first.p, second.p, atol=1e-12)
    assert sorted(first.fold_id.tolist()) == [0, 1, 2, 3, 4]


def test_last_layer_grad_includes_tanh():
    torch.manual_seed(2)
    model = nn.Sequential(nn.Linear(1, 1), nn.Tanh()).double()
    x = np.array([[0.4], [-1.2]])
    g = last_layer_grad(model, x)
    # Analytic: dr/dw = (1-tanh(pre)^2) * x, dr/db = 1-tanh(pre)^2.
    with torch.no_grad():
        pre = model[0](torch.as_tensor(x, dtype=torch.float64)).reshape(-1).numpy()
    factor = 1.0 - np.tanh(pre) ** 2
    expected = np.column_stack([factor * x.reshape(-1), factor])
    np.testing.assert_allclose(g, expected, atol=1e-12)
    # A finite step in the weight moves the reward by g · Δθ.
    step = 1e-6
    with torch.no_grad():
        model[0].weight.add_(step)
    moved = forward_reward(model, x)
    with torch.no_grad():
        model[0].weight.sub_(step)
    base = forward_reward(model, x)
    np.testing.assert_allclose(moved - base, g[:, 0] * step, atol=1e-8)


def test_bernstein_width_matches_a_hand_calculation():
    """Pin r_FLAP_B. L is the natural log. Omitted bound stays on z."""
    alpha = 0.05
    ell = float(np.log(1.0 / alpha))
    b_of_x = 3.0
    sigma2 = 1.0
    t = (b_of_x / 3.0) * ell + np.sqrt((b_of_x * ell / 3.0) ** 2 + 2.0 * sigma2 * ell)
    layer = _zero_linear()
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.5]], dtype=torch.float64))
    # H = 4 so H^{-1} = 1/4. g = 2, so ||g||_{H^{-1}} = 1 and B(x) = 1 * B_max.
    h = np.array([[4.0]])
    m = np.array([[0.25]])
    v = np.array([0.1])
    x = np.array([[2.0]])
    g = last_layer_grad(layer, x)
    assert float(h_inv_norm(g, h)[0]) == pytest.approx(1.0, abs=1e-12)
    assert float(quadratic_penalty(g, m)[0] ** 2) == pytest.approx(sigma2, abs=1e-12)
    got = flap_reward(
        layer, x, v, m, bound="bernstein_cs", h=h, b_max=b_of_x, alpha=alpha
    )
    r_hat = float(forward_reward(layer, x)[0])
    assert r_hat == pytest.approx(1.0, abs=1e-12)
    assert got[0] == pytest.approx(r_hat + 0.2 - t, abs=1e-12)
    direct = bernstein_width(g, h, m, b_of_x, alpha)
    assert float(direct[0]) == pytest.approx(t, abs=1e-12)
    z_only = flap_reward(layer, x, v, m, z=Z_DEFAULT)
    assert z_only[0] == pytest.approx(r_hat + 0.2 - Z_DEFAULT * np.sqrt(sigma2), abs=1e-12)
    assert abs(float(z_only[0] - got[0])) > 1e-3
    # B_max = 0 leaves the variance term: t = sqrt(2 σ² L).
    t_floor = np.sqrt(2.0 * sigma2 * ell)
    floor = flap_reward(layer, x, v, m, bound="bernstein_cs", h=h, b_max=0.0, alpha=alpha)
    assert floor[0] == pytest.approx(r_hat + 0.2 - t_floor, abs=1e-12)


def test_b_max_matches_the_brute_force_max_above_one_thousandth():
    layer = _zero_linear()
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.5]], dtype=torch.float64))
    # Label 0 orients Δ as seg1 − seg2. The first row is the long one and
    # sits under the floor, so it must not win the max.
    seg1 = np.array([[0.0], [0.0], [0.0]])
    seg2 = np.array([[8.0], [1.0], [3.0]])
    labels = np.array([0, 0, 0])
    p = np.array([1e-4, 0.2, 5e-4])
    h, _v, _m, radius = precompute_bound((seg1, seg2), labels, p, layer, damping=1e-2)
    g0 = last_layer_grad(layer, seg1)
    g1 = last_layer_grad(layer, seg2)
    delta = oriented_delta(g0, g1, labels)
    kept = []
    dropped = []
    for index in range(delta.shape[0]):
        row = delta[index]
        norm = float(np.sqrt(max(float(row @ np.linalg.solve(h, row)), 0.0)))
        if p[index] >= 1e-3:
            kept.append(norm)
        else:
            dropped.append(norm)
    assert kept
    assert dropped
    assert max(dropped) > max(kept)
    assert radius == pytest.approx(max(kept), abs=1e-12)
    assert b_max_of(delta, p, h) == pytest.approx(max(kept), abs=1e-12)
    # precompute itself stays a 3-tuple.
    triple = precompute((seg1, seg2), labels, p, layer, damping=1e-2)
    assert len(triple) == 3
    quiet = np.array([1e-4, 1e-5, 1e-6])
    assert b_max_of(delta, quiet, h) == 0.0


def _call_attr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def test_flap_refresh_sits_outside_the_reward_epoch_loop():
    path = Path(__file__).resolve().parents[1] / "BPref" / "train_PEBBLE.py"
    tree = ast.parse(path.read_text())
    learn = None
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != "Workspace":
            continue
        for item in node.body:
            if isinstance(item, ast.FunctionDef) and item.name == "learn_reward":
                learn = item
    assert learn is not None
    inside_loop = []
    for loop in (node for node in ast.walk(learn) if isinstance(node, ast.For)):
        inside_loop.extend(call for call in ast.walk(loop) if _call_attr(call) == "refresh_flap")
    assert inside_loop == []
    calls = [node for node in ast.walk(learn) if _call_attr(node) == "refresh_flap"]
    assert len(calls) == 1


def test_damping_rule_matches_the_spec_numbers():
    h0 = np.diag([2.0, 0.0])
    assert lambda_from_rule(h0, "trace_frac") == pytest.approx(1e-3)
    assert lambda_from_rule(np.zeros((2, 2)), "trace_frac") == pytest.approx(1e-6)
    assert lambda_from_rule(h0, "fixed", value=0.25) == pytest.approx(0.25)
    assert lambda_from_rule(h0, "none") == 0.0
    assert lambda_from_rule(h0, 0.4) == pytest.approx(0.4)


def test_non_hard_labels_are_omitted_and_get_fold_minus_one():
    layer = _zero_linear()
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.2]], dtype=torch.float64))
    seg1 = np.array([[1.0], [0.0], [-1.0]])
    seg2 = np.array([[0.0], [1.0], [1.0]])
    labels = np.array([0, -1, 1])
    p = np.array([0.2, 0.9, 0.2])
    h_full, v_full, m_full = precompute((seg1, seg2), labels, p, layer, damping=1e-3)
    h_hard, v_hard, m_hard = precompute(
        (seg1[[0, 2]], seg2[[0, 2]]),
        labels[[0, 2]],
        p[[0, 2]],
        layer,
        damping=1e-3,
    )
    np.testing.assert_allclose(h_full, h_hard, atol=1e-12)
    np.testing.assert_allclose(v_full, v_hard, atol=1e-12)
    np.testing.assert_allclose(m_full, m_hard, atol=1e-12)

    def build() -> nn.Linear:
        return nn.Linear(1, 1, bias=False).double()

    posterior = kfold_flip_posterior(
        seg1,
        seg2,
        labels,
        mode="full",
        n_folds=2,
        seed=1,
        build_model=build,
        steps=1,
        lr=1e-2,
    )
    assert posterior.fold_id[1] == -1
    assert posterior.p[1] == 0.0


def test_stored_probability_matches_softmax_of_the_two_sums():
    s0 = np.array([0.2, -0.4])
    s1 = np.array([-0.1, 0.5])
    labels = np.array([0, 1])
    q = stored_label_prob(s0, s1, labels)
    # Class-0 probability is sigmoid(s0-s1); label 1 takes the complement.
    p0 = 1.0 / (1.0 + np.exp(-(s0 - s1)))
    np.testing.assert_allclose(q, np.array([p0[0], 1.0 - p0[1]]))
    # q(1-q) does not depend on which class is stored.
    weight = q * (1.0 - q)
    p1 = 1.0 / (1.0 + np.exp(-(s1 - s0)))
    np.testing.assert_allclose(weight, p1 * (1.0 - p1))


@settings(max_examples=40, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=6),
    d=st.integers(min_value=1, max_value=4),
    data=st.data(),
)
def test_penalty_is_nonnegative_and_m_is_psd(n: int, d: int, data: st.DataObject):
    delta = np.array(
        [
            data.draw(
                st.lists(
                    st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
                    min_size=d,
                    max_size=d,
                )
            )
            for _ in range(n)
        ],
        dtype=np.float64,
    )
    q = np.array(
        [
            data.draw(st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False))
            for _ in range(n)
        ]
    )
    p = np.array(
        [
            data.draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
            for _ in range(n)
        ]
    )
    _h, _v, m = assemble(delta, q, p, lam=1e-2)
    eig = np.linalg.eigvalsh(m)
    assert np.min(eig) >= -1e-8
    g = np.array(
        [
            data.draw(
                st.lists(
                    st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
                    min_size=d,
                    max_size=d,
                )
            )
        ],
        dtype=np.float64,
    )
    penalty = Z_DEFAULT * quadratic_penalty(g, m)
    assert penalty[0] >= 0.0
