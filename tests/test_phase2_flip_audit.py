"""Synthetic checks for the locked flip-audit reconstruction and covariates."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from nsd.flip_audit import (
    BOOTSTRAP_SEED,
    EARLY_STEPS,
    FLOAT_TOL,
    LATE_STEPS,
    MIDDLE_STEPS,
    RIME_COLUMNS,
    audit_rime_run,
    epoch0_scores,
    evaluate_blind_spot,
    memorization_timing,
    paired_spearman_difference,
    truth_masks,
)
from nsd.memorization import y_clean
from nsd.permitted_loader import load_reward_member
from nsd.polar_density import (
    ACTION_DIM,
    POLAR_KNN_K,
    POLAR_WINDOW_EPISODES,
    SEGMENT_LENGTH,
    STATE_DIM,
    knn_density_ratio,
    pair_density_ratio,
)
from nsd.rime import discriminator_precision_recall, selection_masks

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "phase2_flip_audit"


def test_locked_constants_match_the_amendment():
    text = (ROOT / "results" / "PHASE2_PREREG_AMENDMENT2_FLIP_AUDIT_2026-10-10.md").read_text()
    assert POLAR_WINDOW_EPISODES == 20
    assert POLAR_KNN_K == 10
    assert STATE_DIM == 24
    assert ACTION_DIM == 6
    assert SEGMENT_LENGTH == 50
    assert "0.55" in text
    assert "PCG64(20261016)" in text
    assert "PCG64(20261017)" in text
    assert "1e-12" in text


def test_knn_ratio_matches_a_one_dimensional_leave_one_out_case():
    # Buffer [0, 1, 2], query is the first point, policy at 10 and 11, k = 1, d = 1.
    query = np.array([[0.0]])
    buffer = np.array([[0.0], [1.0], [2.0]])
    policy = np.array([[10.0], [11.0]])
    rho = knn_density_ratio(
        query, policy, buffer, knn_k=1, exclude_buffer_index=np.array([0])
    )
    assert rho.shape == (1,)
    assert abs(float(rho[0]) - 0.1) <= 1e-12


def test_density_ratio_ignores_actions_and_a_rescaled_copy_of_a_coordinate():
    rng = np.random.default_rng(0)
    n_pairs = 12
    seg1, seg2 = _segments(n_pairs, rng)
    flat, starts, lengths = _archive(rng)
    base = pair_density_ratio(seg1, seg2, flat, starts, lengths, knn_k=3)
    scrambled = seg1.copy()
    scrambled[..., STATE_DIM:] = rng.normal(size=scrambled[..., STATE_DIM:].shape)
    scrambled_other = seg2.copy()
    scrambled_other[..., STATE_DIM:] = rng.normal(size=scrambled_other[..., STATE_DIM:].shape)
    alt = pair_density_ratio(scrambled, scrambled_other, flat, starts, lengths, knn_k=3)
    assert np.allclose(base, alt, equal_nan=True)
    assert np.any(np.isfinite(base))


def test_truth_matches_the_rational_label_and_y_clean_off_ties():
    labels = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    r1 = np.array([2.0, 0.0, 1.0, 1.0, np.nan])
    r2 = np.array([0.0, 3.0, 1.0, 4.0, 1.0])
    kept = np.array([True, False, False, True, True])
    flip = np.array([False, True, False, False, False])
    excluded = np.array([False, False, True, False, False])
    masks = truth_masks(labels, r1, r2, kept, flip, excluded)
    # Row 0: rational 0, stored 0, kept → kept clean.
    # Row 1: rational 1, stored 1, flipped → collateral.
    # Row 2: tie.
    # Row 3: rational 1, stored 1, kept → kept clean.
    # Row 4: non-finite.
    assert masks["kept_clean"].tolist() == [True, False, False, True, False]
    assert masks["collateral"].tolist() == [False, True, False, False, False]
    assert masks["tie"].tolist() == [False, False, True, False, False]
    assert masks["nonfinite"].tolist() == [False, False, False, False, True]
    usable = np.isfinite(r1) & np.isfinite(r2) & (r1 != r2)
    rational = np.where(r1 > r2, 0.0, 1.0)
    assert np.array_equal(rational[usable], y_clean(r1, r2)[usable])


def test_missed_is_a_true_flip_that_was_kept():
    labels = np.array([1.0, 0.0])
    r1 = np.array([5.0, 0.0])
    r2 = np.array([1.0, 4.0])
    # Row 0 stored 1, rational 0 → true flip, kept → missed.
    # Row 1 stored 0, rational 1 → true flip, excluded → caught.
    masks = truth_masks(
        labels,
        r1,
        r2,
        kept=np.array([True, False]),
        flip=np.array([False, False]),
        excluded=np.array([False, True]),
    )
    assert masks["missed"].tolist() == [True, False]
    assert masks["caught"].tolist() == [False, True]


def test_reconstruction_gate_passes_on_the_synthetic_run_and_fails_when_a_count_moves(tmp_path: Path):
    run = _write_synthetic_run(tmp_path / "pass")
    record = audit_rime_run(run)
    assert record["gate_pass"], record["gate_reasons"]
    assert record["skipped_step"] == 10000
    assert record["n_reconstructed_updates"] == 1
    assert record["overlap_report"][0]["step"] == 30000

    broken = _write_synthetic_run(tmp_path / "fail")
    csv_path = broken / "rime_update_metrics.csv"
    rows = list(csv.DictReader(csv_path.open()))
    for row in rows:
        if row["step"] == "30000" and row["reward_epoch"] == "0":
            row["n_kept"] = str(int(row["n_kept"]) + 1)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RIME_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    failed = audit_rime_run(broken)
    assert not failed["gate_pass"]
    assert any("n_kept" in reason for reason in failed["gate_reasons"])


def test_committed_fixture_passes_the_gate():
    build_committed_fixture()
    record = audit_rime_run(FIXTURE)
    assert record["gate_pass"], record["gate_reasons"]
    assert record["n_reconstructed_updates"] == 1


def test_go_requires_rejection_and_the_median_bar():
    high = [{"gate_pass": True, "eligible_rho": True, "auroc_rho": 0.70, "eligible_sparsity": False, "auroc_sparsity": None} for _ in range(12)]
    verdict = evaluate_blind_spot(high)
    assert verdict["verdict"] == "GO"
    assert verdict["median_rho"] >= 0.55
    assert verdict["p_rho"] < 0.05

    near_chance = [{"gate_pass": True, "eligible_rho": True, "auroc_rho": 0.51, "eligible_sparsity": False, "auroc_sparsity": None} for _ in range(12)]
    chance = evaluate_blind_spot(near_chance)
    assert chance["verdict"] == "NO-GO"

    empty = evaluate_blind_spot([{"gate_pass": False, "eligible_rho": False, "auroc_rho": None, "eligible_sparsity": False, "auroc_sparsity": None}])
    assert empty["verdict"] == "NO-GO"
    assert empty["n_gate_fail"] == 1


def test_bootstrap_interval_is_deterministic():
    rng = np.random.default_rng(1)
    returns = rng.normal(size=20)
    raw = returns + rng.normal(scale=0.1, size=20)
    pol = returns * 0.2 + rng.normal(scale=1.0, size=20)
    first = paired_spearman_difference(raw, pol, returns, n_resamples=200, seed=BOOTSTRAP_SEED)
    second = paired_spearman_difference(raw, pol, returns, n_resamples=200, seed=BOOTSTRAP_SEED)
    assert first == second
    assert first["undefined"] is False
    assert first["ci_low"] < first["ci_high"]


def test_timing_puts_a_freeze_flip_in_the_late_third(tmp_path: Path):
    run = tmp_path / "arm_a"
    ckpt = run / "checkpoints"
    ckpt.mkdir(parents=True)
    seg1, seg2, labels, r1, r2, models = _tiny_preference(n_pairs=4, seed=3)
    # One true flip, stored label opposite the rational label, and a network
    # that scores it. Collection is the freeze snapshot only, so the predecessor
    # snapshot must exist and not contain the row: write an empty-different
    # buffer at 170000 and the flip buffer at 190000.
    _save_pref(ckpt / "prefbuf_170000.npz", seg1, seg2, 1.0 - labels, r1, r2)
    _save_pref(ckpt / "prefbuf_190000.npz", seg1, seg2, labels, r1, r2)
    for member, model in enumerate(models):
        torch.save(model.state_dict(), ckpt / f"reward_model_190000_{member}.pt")
    report = memorization_timing(run)
    assert report["undefined"] is False
    assert set(EARLY_STEPS) == {10000, 30000, 50000}
    assert set(MIDDLE_STEPS) == {70000, 90000, 110000}
    assert 190000 in LATE_STEPS
    total = sum(bucket["flips"] for bucket in report["counts"].values())
    assert total + report["unidentified"] >= 1


def test_float_tolerance_is_tighter_than_a_one_count_change():
    assert FLOAT_TOL < 1.0 / (800 * 800)


def _segments(n_pairs: int, rng: np.random.Generator):
    signal = rng.normal(size=(n_pairs, 1))
    seg1 = np.zeros((n_pairs, SEGMENT_LENGTH, STATE_DIM + ACTION_DIM), dtype=np.float32)
    seg2 = np.zeros_like(seg1)
    for index in range(n_pairs):
        seg1[index, :, 0] = signal[index, 0]
        seg2[index, :, 0] = signal[index, 0] + 1.0
        seg1[index, :, 1] = rng.normal(size=SEGMENT_LENGTH)
        seg2[index, :, 1] = rng.normal(size=SEGMENT_LENGTH)
    return seg1, seg2


def _archive(rng: np.random.Generator, n_episodes: int = 12, length: int = 50):
    flat = np.zeros((n_episodes * length, STATE_DIM + ACTION_DIM), dtype=np.float32)
    for episode in range(n_episodes):
        flat[episode * length:(episode + 1) * length, 0] = episode - 6
        flat[episode * length:(episode + 1) * length, 1] = rng.normal()
    starts = np.arange(0, n_episodes * length, length, dtype=np.int64)
    lengths = np.full(n_episodes, length, dtype=np.int64)
    return flat, starts, lengths


def _members(in_dim: int, seed: int):
    models = []
    for member in range(3):
        generator = torch.Generator().manual_seed(seed + member)
        model = nn.Sequential(
            nn.Linear(in_dim, 4),
            nn.LeakyReLU(),
            nn.Linear(4, 1),
            nn.Tanh(),
        )
        for parameter in model.parameters():
            parameter.data.normal_(generator=generator)
        model.eval()
        models.append(model)
    return models


def _tiny_preference(n_pairs: int, seed: int):
    rng = np.random.default_rng(seed)
    seg1 = rng.normal(size=(n_pairs, 4, 6)).astype(np.float32)
    seg2 = rng.normal(size=(n_pairs, 4, 6)).astype(np.float32)
    r1 = np.arange(n_pairs, dtype=np.float32) + 1.0
    r2 = np.arange(n_pairs, dtype=np.float32)
    labels = np.zeros(n_pairs, dtype=np.float32)
    labels[::2] = 1.0
    models = _members(6, seed)
    return seg1, seg2, labels, r1, r2, models


def _save_pref(path: Path, seg1, seg2, labels, r1, r2) -> None:
    np.savez(
        path,
        buffer_seg1=np.asarray(seg1, dtype=np.float32),
        buffer_seg2=np.asarray(seg2, dtype=np.float32),
        buffer_label=np.asarray(labels, dtype=np.float32).reshape(-1, 1),
        r_seg1=np.asarray(r1, dtype=np.float32).reshape(-1, 1),
        r_seg2=np.asarray(r2, dtype=np.float32).reshape(-1, 1),
    )


def _write_synthetic_run(run: Path) -> Path:
    ckpt = run / "checkpoints"
    ckpt.mkdir(parents=True)
    rng = np.random.default_rng(4)
    seg1, seg2 = _segments(12, rng)
    r1 = np.linspace(1.0, 3.0, 12).astype(np.float32)
    r2 = np.linspace(0.0, 2.5, 12).astype(np.float32)
    labels = np.where(r1 > r2, 0.0, 1.0).astype(np.float32)
    labels[:4] = 1.0 - labels[:4]
    models = _members(STATE_DIM + ACTION_DIM, seed=8)
    for member, model in enumerate(models):
        torch.save(model.state_dict(), ckpt / f"reward_model_10000_{member}.pt")
        torch.save(model.state_dict(), ckpt / f"reward_model_30000_{member}.pt")
    reloaded = [load_reward_member(ckpt / f"reward_model_10000_{member}.pt") for member in range(3)]
    scores = epoch0_scores(reloaded, seg1, seg2, labels)
    order = np.sort(scores)
    tau_lower = float(order[3])
    tau_upper = float(order[8])
    kept, flip, excluded, overlap, _trust = selection_masks(scores, tau_lower, tau_upper)
    precision, recall = discriminator_precision_recall(labels, r1, r2, kept)
    _save_pref(ckpt / "prefbuf_30000.npz", seg1, seg2, labels, r1, r2)
    flat, starts, lengths = _archive(rng)
    np.savez(
        ckpt / "archive_30000.npz",
        sa_flat=flat,
        episode_starts=starts,
        episode_lengths=lengths,
        n_episodes=np.int64(len(lengths)),
        r_flat=np.zeros((flat.shape[0], 1), dtype=np.float32),
    )
    row = {key: "" for key in RIME_COLUMNS}
    row.update(
        {
            "step": 30000,
            "reward_epoch": 0,
            "rime_update_step": 1,
            "n_kept": int(np.sum(kept)),
            "n_flipped": int(np.sum(flip)),
            "n_excluded": int(np.sum(excluded)),
            "n_overlap": int(np.sum(overlap)),
            "tau_lower": tau_lower,
            "tau_upper": tau_upper,
            "beta": 3.0,
            "rho_max": 0.0,
            "kl_var": 1.0,
            "uncertainty": 0.0,
            "precision": precision,
            "recall": recall,
        }
    )
    earlier = dict(row)
    earlier["step"] = 10000
    earlier["reward_epoch"] = 0
    later_epoch = dict(row)
    later_epoch["reward_epoch"] = 1
    with (run / "rime_update_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RIME_COLUMNS))
        writer.writeheader()
        writer.writerow(earlier)
        writer.writerow(row)
        writer.writerow(later_epoch)
    return run


def build_committed_fixture() -> None:
    if (FIXTURE / "rime_update_metrics.csv").is_file():
        return
    FIXTURE.mkdir(parents=True, exist_ok=True)
    _write_synthetic_run(FIXTURE)
