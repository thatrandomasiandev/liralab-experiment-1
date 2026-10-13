"""Rules for the post-hoc FLAP diagnostic. No Stoc archive is opened."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("flap_diag", ROOT / "tools" / "flap_diag.py")
diag = importlib.util.module_from_spec(spec)
sys.modules["flap_diag"] = diag
spec.loader.exec_module(diag)

from nsd.flap import assemble, gauss_newton, influence_bundle  # noqa: E402


def test_phase2_and_locked_replay_files_are_refused():
    with pytest.raises(RuntimeError):
        diag.assert_diagnostic_path(Path("results/phase2/stage_a.npz"))
    with pytest.raises(RuntimeError):
        diag.assert_diagnostic_path(Path("results/flap_replay/PLAN.md"))
    with pytest.raises(RuntimeError):
        diag.assert_diagnostic_path(Path("results/flap_replay/REPORT.md"))


def test_curvature_matches_gauss_newton_without_a_floor():
    delta = np.array([[1.0, 0.0], [0.2, -0.4], [0.0, 1.0]])
    q = np.array([0.2, 0.8, 0.5])
    got = diag.curvature_matrix(delta, diag.q_variance(q))
    assert np.allclose(got, gauss_newton(delta, q))


def test_assemble_from_h0_matches_assemble():
    rng = np.random.default_rng(0)
    delta = rng.normal(size=(5, 3))
    q = np.array([0.2, 0.4, 0.6, 0.8, 0.3])
    p = np.array([0.1, 0.2, 0.0, 0.4, 0.05])
    h0 = gauss_newton(delta, q)
    h, v, m = assemble(delta, q, p, 0.01)
    got_h, got_v, got_m = diag.assemble_from_h0(h0, delta, p, 0.01)
    assert np.allclose(got_h, h)
    assert np.allclose(got_v, v)
    assert np.allclose(got_m, m)


def test_floor_lifts_only_saturated_weights():
    delta = np.eye(2)
    q = np.array([0.999, 0.5])
    plain = diag.curvature_matrix(delta, diag.q_variance(q))
    floored = diag.curvature_matrix(delta, diag.q_variance(q, 0.01))
    assert floored[0, 0] == pytest.approx(0.01)
    assert plain[0, 0] < 1e-3
    assert floored[1, 1] == pytest.approx(plain[1, 1])


def test_damping_sweep_multiplies_lambda_and_keeps_h0():
    rng = np.random.default_rng(1)
    delta = rng.normal(size=(4, 2))
    q = np.array([0.3, 0.7, 0.4, 0.6])
    p = np.array([0.2, 0.2, 0.2, 0.2])
    lam = 1e-3
    h0 = gauss_newton(delta, q)
    base_h, _, _ = assemble(delta, q, p, lam)
    state = diag.blank_influence(
        influence_bundle(
            (np.zeros((4, 1, 1)), np.ones((4, 1, 1))),
            np.array([0, 1, 0, 1]),
            p,
            nn.Linear(1, 1),
            damping=lam,
        ),
        base_h,
        np.zeros(2),
        np.zeros((2, 2)),
        0.0,
    )
    # The blank baseline is replaced by the sweep. Compare the sweep to assemble.
    built = diag.variant_states(delta, q, p, lam, state)
    h10, _, _ = assemble(delta, q, p, lam * 10)
    assert np.allclose(built["damp_x10"].H, h10)
    assert np.allclose(built["damp_x10"].H - h0, (lam * 10) * np.eye(2), atol=1e-8)


def test_eigenvalue_summary_counts_a_tiny_direction():
    summary = diag.eigenvalue_summary(np.diag([1.0, 1e-10]))
    assert summary["min"] == pytest.approx(1e-10)
    assert summary["max"] == pytest.approx(1.0)
    assert summary["n_below_1e-6_max"] == 1
    assert summary["condition_number"] == pytest.approx(1e10)
    assert summary["n_eigenvalues"] == 2


def test_auroc_is_one_for_separation_and_one_half_for_ties():
    assert diag.auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == pytest.approx(1.0)
    assert diag.auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])) == pytest.approx(0.0)
    assert diag.auroc(np.array([0.4, 0.4, 0.4, 0.4]), np.array([0, 1, 0, 1])) == pytest.approx(0.5)
    assert diag.auroc(np.array([0.2, 0.3]), np.array([0, 0])) is None


def test_true_flips_drop_ties_and_follow_the_larger_return():
    keep, flip = diag.true_flip_mask(
        np.array([0.0, 1.0, 1.0, np.nan]),
        np.array([1.0, 0.0, 1.0, 2.0]),
        np.array([2.0, 5.0, 1.0, 3.0]),
    )
    assert keep.tolist() == [True, True, False, False]
    assert flip.tolist() == [True, False, False, False]


def test_saturation_counts_near_certain_labels():
    block = diag.saturation_block(
        np.array([0.999, 0.5]),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
    )
    assert block["train_accuracy"] == pytest.approx(1.0)
    assert block["frac_q_var_below_1e-3"] == pytest.approx(0.5)
    assert block["frac_q_var_below_1e-2"] == pytest.approx(0.5)
    assert block["q_quantiles"]["max"] == pytest.approx(0.999)


def test_reduce_members_matches_the_replay_scorer():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(2, 1), nn.Tanh())
    seg1 = np.array([[[0.2, -0.1]], [[0.4, 0.3]], [[-0.2, 0.5]]], dtype=np.float32)
    seg2 = np.array([[[-0.3, 0.2]], [[0.1, -0.4]], [[0.6, 0.1]]], dtype=np.float32)
    labels = np.array([0, 1, 0], dtype=np.int64)
    p = np.array([0.2, 0.4, 0.1], dtype=np.float64)
    state = influence_bundle((seg1, seg2), labels, p, model, damping="trace_frac")
    sa = np.array([[0.1, 0.2], [-0.4, 0.3], [0.7, -0.2], [0.0, 0.0]], dtype=np.float32)
    got = diag.replay.score_rows([model], [state], sa, batch=2)
    reduced = diag.reduce_members(diag.member_features([model], sa), [state])
    assert np.allclose(reduced["rhat"], got["reward"]["rhat"])
    assert np.allclose(reduced["correction"], got["correction"])
    assert np.allclose(reduced["bernstein_cs"], got["reward"]["bernstein_cs"])
    assert np.allclose(reduced["normal_z"], got["reward"]["normal_z"])
    assert np.allclose(reduced["zhu_reward"], got["reward"]["zhu"])
    assert np.allclose(reduced["bernstein_width"], got["penalty"]["bernstein_cs"])
    assert np.allclose(reduced["zhu"], got["penalty"]["zhu"])


def _member(frac: float, frac_eig: float, cond: float) -> dict:
    return {
        "member": 0,
        "d": 2,
        "n": 4,
        "lambda": 0.01,
        "b_max": 1.0,
        "train_accuracy": 0.9,
        "tie_fraction": 0.0,
        "q_quantiles": {"min": 0.1, "q10": 0.2, "q50": 0.5, "q90": 0.9, "max": 1.0, "n": 4},
        "frac_q_var_below_1e-3": frac,
        "frac_q_var_below_1e-2": frac,
        "h0": {
            "min": 1e-8,
            "max": 1.0,
            "frac_below_1e-6_max": frac_eig,
            "condition_number": cond,
            "n_below_1e-6_max": 0,
            "n_eigenvalues": 2,
            "n_nonpositive": 0,
        },
        "h": {
            "min": 0.01,
            "max": 1.0,
            "frac_below_1e-6_max": 0.0,
            "condition_number": 100.0,
            "n_below_1e-6_max": 0,
            "n_eigenvalues": 2,
            "n_nonpositive": 0,
        },
        "rebuild_max_abs": 0.0,
    }


def _seed(seed: int, frac: float, width_ratio: float, spears: dict, p_scored, flip_scored) -> dict:
    means = {
        "mean_abs_rhat": 1.0,
        "mean_rhat": 1.0,
        "mean_abs_correction": 0.1,
        "mean_signed_correction": 0.0,
        "mean_bernstein_width": width_ratio,
        "mean_z_sigma": 0.2,
        "mean_zhu": 0.2,
        "mean_hinv": 0.1,
        "mean_hinv_buffer": 0.1,
        "mean_episode_return_rhat": 100.0,
        "mean_episode_return_bernstein": -4000.0,
        "segment_std": {key: 1.0 for key in ("rhat", "correction", "bernstein_width", "z_sigma", "zhu")},
        "ratio_to_mean_abs_rhat": {
            "correction": 0.1,
            "signed_correction": 0.0,
            "bernstein_width": width_ratio,
            "z_sigma": 0.2,
            "zhu": 0.2,
            "hinv_archive": 0.1,
            "hinv_buffer": 0.1,
            "hinv_archive_over_buffer": 1.0,
        },
        "spearman": spears,
        "reduction": "test",
    }
    return {
        "seed": seed,
        "d": 2,
        "n_labels": 4,
        "eps_hat": 0.3,
        "p_quantiles": _member(frac, 0.0, 1.0)["q_quantiles"],
        "auroc": 0.5,
        "n_scored_pairs": 4,
        "n_flips": int(np.count_nonzero(flip_scored)),
        "n_ties_dropped": 1,
        "n_nonfinite_dropped": 0,
        "realized_flip_rate": 0.25,
        "p_scored": list(p_scored),
        "flip_scored": list(flip_scored),
        "members": [_member(frac, 0.0, 1.0)],
        "variants": {"baseline": means, "damp_x10": means},
        "archives_baseline": [],
        "archives_spearman_baseline": [],
        "replay_check": {"max_abs_delta": 0.0, "n_compared": 1, "ok": True},
        "precompute_fingerprint_match": True,
    }


def test_collate_flags_the_cs_bound_and_saturation_without_calling_chance_detection():
    spears = {
        "rhat": 0.5,
        "bernstein_cs": 0.05,
        "normal_z": 0.2,
        "zhu": 0.48,
        "rhat_plus_correction": 0.49,
        "rhat_minus_bernstein": 0.1,
        "rhat_minus_z_sigma": 0.4,
    }
    perfect = ([0.1, 0.2, 0.9, 0.3], [False, False, True, False])
    reports = diag.collate(
        [
            _seed(1, 0.8, 10.0, spears, *perfect),
            _seed(2, 0.8, 10.0, spears, *perfect),
        ]
    )
    assert reports["saturation"]["supported"] is True
    assert reports["curvature"]["damped_supported"] is False
    assert reports["curvature"]["undamped_supported"] is False
    assert reports["term_magnitudes"]["width_dominates_level"] is True
    assert reports["term_ablation"]["tracking_breaks"] == ["rhat_minus_bernstein"]
    assert reports["term_ablation"]["drop_from_rhat"]["rhat_minus_bernstein"] == pytest.approx(0.4)
    assert reports["flip_posteriors"]["detects_flips"] is True
    assert reports["flip_posteriors"]["uninformative_p"] is False
    assert reports["sensitivity"]["label"] == diag.NOT_EVIDENCE
    lead = diag.build_lead(reports)
    assert len(lead) == 3
    assert "the CS bound" in lead[2]
    assert "saturation" in lead[2]
    assert "detect flips" in lead[2]
    assert "do not detect" not in lead[2]
    text = diag.render(reports)
    assert diag.fmt(reports["term_ablation"]["over_seeds"]["rhat"]["mean"]) in text
    assert "not evidence; cannot be confirmed on these runs." in text


def test_chance_posteriors_are_called_uninformative():
    spears = {key: 0.4 for key in (
        "rhat", "bernstein_cs", "normal_z", "zhu",
        "rhat_plus_correction", "rhat_minus_bernstein", "rhat_minus_z_sigma",
    )}
    chance = ([0.5, 0.5, 0.5, 0.5], [False, False, True, False])
    reports = diag.collate([_seed(1, 0.1, 1.0, spears, *chance)])
    assert reports["flip_posteriors"]["pooled_auroc"] == pytest.approx(0.5)
    assert reports["flip_posteriors"]["detects_flips"] is False
    assert reports["flip_posteriors"]["uninformative_p"] is True
    assert reports["term_ablation"]["tracking_breaks"] == []
    assert "do not detect flips" in diag.build_lead(reports)[2]


def test_ratios_use_mean_absolute_rhat_as_the_denominator():
    ratios = diag.ratios_from_means(
        {
            "mean_abs_rhat": 2.0,
            "mean_abs_correction": 4.0,
            "mean_signed_correction": -1.0,
            "mean_bernstein_width": 10.0,
            "mean_z_sigma": 3.0,
            "mean_zhu": 1.0,
            "mean_hinv": 0.5,
            "mean_hinv_buffer": 0.25,
        }
    )
    assert ratios["bernstein_width"] == pytest.approx(5.0)
    assert ratios["hinv_archive_over_buffer"] == pytest.approx(2.0)
    assert ratios["signed_correction"] == pytest.approx(-0.5)
