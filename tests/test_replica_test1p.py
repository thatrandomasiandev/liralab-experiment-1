"""Independent checks for the Test 1P replica. No Walker run, no MPS."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy.stats import kendalltau

from replica_test1p.compute import compute_gauge, sigma_v_reference
from replica_test1p.epsilon import epsilon_from_logp
from replica_test1p.kendall import kendall_tau_b
from replica_test1p.loader import ForbiddenKeyError, load_allowed_npz
from replica_test1p.model import models_from_state_dicts
from replica_test1p.population import POPULATION, S1_POPULATION, task_by_id
from replica_test1p.run import _default_out
from replica_test1p.search import (
    RestartRow,
    _apply_direction,
    _likelihood_drop,
    _snapshot,
    is_feasible,
    largest_feasible_alpha,
    repair_infeasible_final,
    reported_chi_mag,
    reported_chi_tau,
    select_mag,
    select_tau,
)
from replica_test1p.spec import BOOTSTRAP_B, BOOTSTRAP_SEED, FEASIBILITY_SLACK, N_BISECTIONS

REPO = Path(__file__).resolve().parents[1]


def test_forbidden_keys_raise_before_any_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "buffer.npz"
    path.write_bytes(b"do-not-read")

    def explode(*_args, **_kwargs):
        raise AssertionError("zip opened")

    monkeypatch.setattr(zipfile, "ZipFile", explode)
    monkeypatch.setattr("replica_test1p.loader.zipfile.ZipFile", explode)
    for key in ("r_seg1", "r_flat", "targets", "r_seg2", "val_r_seg1"):
        with pytest.raises(ForbiddenKeyError):
            load_allowed_npz(path, [key])
        with pytest.raises(ForbiddenKeyError):
            load_allowed_npz(path, ["buffer_seg1", key])


def test_allowed_load_does_not_open_forbidden_member(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "mixed.npz"
    np.savez(
        path,
        buffer_seg1=np.zeros((2, 1, 3), dtype=np.float32),
        buffer_seg2=np.ones((2, 1, 3), dtype=np.float32),
        buffer_label=np.zeros((2, 1), dtype=np.float32),
        r_seg1=np.full((2, 1), 9.0, dtype=np.float32),
        r_flat=np.full((4, 1), 8.0, dtype=np.float32),
        targets=np.full((4, 1), 7.0, dtype=np.float32),
    )
    opened: list[str] = []
    real_open = zipfile.ZipFile.open

    def tracking_open(self, name, *args, **kwargs):
        opened.append(name)
        return real_open(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", tracking_open)
    loaded = load_allowed_npz(path, ["buffer_seg1", "buffer_label"])
    assert loaded["buffer_seg1"].shape == (2, 1, 3)
    assert opened == ["buffer_seg1.npy", "buffer_label.npy"]


def test_kendall_matches_scipy_including_prereg_fixture() -> None:
    # §b displays τ_b = (C-D)/sqrt((C+D+Tx)(C+D+Ty)). On this pair C=5, D=1,
    # so the formula is 2/3. The same paragraph's constant 1/3 disagrees with
    # the formula and with SciPy; the replica does not retune to hit 1/3.
    fixture_x = np.array([1.0, 2.0, 3.0, 4.0])
    fixture_y = np.array([1.0, 3.0, 2.0, 4.0])
    fixture = kendall_tau_b(fixture_x, fixture_y)
    assert fixture == pytest.approx(2.0 / 3.0)
    assert fixture != pytest.approx(1.0 / 3.0)
    assert fixture == pytest.approx(kendalltau(fixture_x, fixture_y, variant="b").statistic)

    tied_x = np.array([1.0, 1.0, 2.0, 3.0])
    tied_y = np.array([1.0, 2.0, 2.0, 4.0])
    tied = kendall_tau_b(tied_x, tied_y)
    assert tied == pytest.approx(kendalltau(tied_x, tied_y, variant="b").statistic)

    joint_x = np.array([1.0, 1.0, 2.0])
    joint_y = np.array([5.0, 5.0, 7.0])
    assert kendall_tau_b(joint_x, joint_y) == pytest.approx(
        kendalltau(joint_x, joint_y, variant="b").statistic
    )
    # One constant argument makes the §b denominator 0. SciPy returns NaN.
    assert kendall_tau_b(np.ones(4), np.arange(4.0)) is None
    assert np.isnan(kendalltau(np.ones(4), np.arange(4.0), variant="b").statistic)
    assert kendall_tau_b(np.ones(4), np.ones(4)) is None


def test_epsilon_matches_the_prereg_draw() -> None:
    logp = np.array([0.0, -0.2, -0.5, -1.25, -0.1], dtype=np.float64)
    first = epsilon_from_logp(logp)
    second = epsilon_from_logp(logp)
    assert first == second
    generator = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    baseline = float(logp.sum())
    deltas = np.empty(BOOTSTRAP_B, dtype=np.float64)
    for draw in range(BOOTSTRAP_B):
        index = generator.choice(logp.shape[0], size=logp.shape[0], replace=True)
        deltas[draw] = abs(float(logp[index].sum()) - baseline)
    assert first == float(np.quantile(deltas, 0.95, method="linear"))
    assert epsilon_from_logp(np.zeros(8)) == 0.0
    assert epsilon_from_logp(np.array([0.0, -1.0, -3.0])) > 0.0


def test_population_table_order() -> None:
    assert len(POPULATION) == 42
    assert (POPULATION[0].experiment, POPULATION[0].seed, POPULATION[0].pool) == (
        "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000",
        21051,
        "Primary",
    )
    assert POPULATION[9].seed == 21060
    assert (POPULATION[10].experiment, POPULATION[10].seed) == (
        "PEBBLE_nullspace_phase1_m0.2",
        12348,
    )
    assert POPULATION[12].seed == 20012
    assert POPULATION[13].seed == 21061
    assert POPULATION[23].seed == 21071
    assert (POPULATION[33].experiment, POPULATION[33].seed) == (
        "PEBBLE_nullspace_oracle_m0.0",
        12345,
    )
    assert POPULATION[36].experiment.endswith("bias0") and POPULATION[36].seed == 30001
    assert POPULATION[39].experiment.endswith("bias1") and POPULATION[39].seed == 30001
    assert POPULATION[41].bias1 and POPULATION[41].seed == 30003
    assert all(task.seed not in (21081, 21082, 21083) for task in POPULATION)


def test_infeasible_candidate_is_rejected() -> None:
    assert is_feasible(1e-4, 0.0)
    assert not is_feasible(1e-4 + 1e-6, 0.0)
    rows = [
        RestartRow(
            index=0,
            feasible=False,
            fit_tau=-1.0,
            fit_pearson=-1.0,
            fit_sigma=50.0,
            score_tau=-1.0,
            score_sigma=50.0,
            score_ref_sigma=1.0,
        ),
        RestartRow(
            index=1,
            feasible=True,
            fit_tau=0.4,
            fit_pearson=0.4,
            fit_sigma=1.0,
            score_tau=0.5,
            score_sigma=1.2,
            score_ref_sigma=1.0,
        ),
    ]
    assert select_tau(rows) == 1
    assert select_mag(rows) == 1
    _index, chi_tau = reported_chi_tau(rows)
    _index_m, chi_mag = reported_chi_mag(rows)
    assert chi_tau == pytest.approx((1.0 - 0.5) / 2.0)
    assert chi_mag == pytest.approx(0.2)


def test_score_archive_cannot_change_selection() -> None:
    rows = [
        RestartRow(
            index=0,
            feasible=True,
            fit_tau=0.2,
            fit_pearson=0.1,
            fit_sigma=1.0,
            score_tau=0.9,
            score_sigma=0.4,
            score_ref_sigma=1.0,
        ),
        RestartRow(
            index=1,
            feasible=True,
            fit_tau=0.8,
            fit_pearson=-0.4,
            fit_sigma=4.0,
            score_tau=-1.0,
            score_sigma=9.0,
            score_ref_sigma=1.0,
        ),
    ]
    tau_index, chi_tau = reported_chi_tau(rows)
    mag_index, chi_mag = reported_chi_mag(rows)
    assert tau_index == 0
    assert chi_tau == pytest.approx((1.0 - 0.9) / 2.0)
    assert mag_index == 1
    assert chi_mag == pytest.approx(8.0)
    tied = [
        RestartRow(1, True, 0.3, 0.0, 2.0, 0.3, 2.0, 1.0),
        RestartRow(0, True, 0.3, -0.2, 2.0, 0.3, 2.0, 1.0),
    ]
    assert select_tau(tied) == 0
    same = [
        RestartRow(1, True, 0.3, 0.0, 2.0, 0.3, 2.0, 1.0),
        RestartRow(0, True, 0.3, 0.0, 2.0, 0.3, 2.0, 1.0),
    ]
    assert select_mag(same) == 0


def test_xi_is_the_unit_vector_in_member_order() -> None:
    torch.manual_seed(0)
    from replica_test1p.search import _draw_direction

    models = []
    for _ in range(3):
        net = nn.Sequential(nn.Linear(2, 1))
        with torch.no_grad():
            net[0].weight.zero_()
            net[0].bias.zero_()
        models.append(net)
    drawn, xi_norm = _draw_direction(models, 11)
    flat = torch.cat([tensor.detach().float().reshape(-1) for tensor in drawn])
    assert xi_norm == pytest.approx(1.0)
    assert float(torch.linalg.vector_norm(flat)) == pytest.approx(1.0)
    pieces = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(11)
    for model in models:
        for parameter in model.parameters():
            pieces.append(torch.randn(parameter.numel(), generator=generator))
    raw = torch.cat(pieces)
    assert torch.allclose(flat, raw / torch.linalg.vector_norm(raw))


def test_alpha_search_endpoints() -> None:
    assert largest_feasible_alpha(lambda alpha: 0.0, 1.0) == 64.0
    assert largest_feasible_alpha(lambda alpha: alpha, 0.0) == 0.0
    found = largest_feasible_alpha(lambda alpha: alpha, 0.3)
    assert found <= 0.3
    assert found > 0.3 - 1e-9


def _state_dicts(readout: np.ndarray) -> list[dict[str, torch.Tensor]]:
    hidden = 256
    in_features = 5
    state: dict[str, torch.Tensor] = {
        "0.weight": torch.zeros(hidden, in_features),
        "0.bias": torch.zeros(hidden),
        "2.weight": torch.zeros(hidden, hidden),
        "2.bias": torch.zeros(hidden),
        "4.weight": torch.zeros(hidden, hidden),
        "4.bias": torch.zeros(hidden),
        "6.weight": torch.zeros(1, hidden),
        "6.bias": torch.zeros(1),
    }
    for unit in range(in_features):
        state["0.weight"][unit, unit] = 1.0
        state["2.weight"][unit, unit] = 1.0
        state["4.weight"][unit, unit] = 1.0
    state["6.weight"][0, :in_features] = torch.tensor(readout, dtype=torch.float32)
    return [{key: value.clone() for key, value in state.items()} for _ in range(3)]


def test_sigma_v_reference_is_population_std_of_episode_sums() -> None:
    """σ(v(r̂)) = sqrt(mean((v − mean v)²)) on the score archive, divide by n."""
    readouts = (1.0, 0.5, 0.25)
    state_dicts = [
        _state_dicts(np.array([weight, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))[0]
        for weight in readouts
    ]
    feature0 = np.array([0.0, 0.0, 1.0, 2.0, 2.0], dtype=np.float32)
    sa_flat = np.zeros((feature0.shape[0], 5), dtype=np.float32)
    sa_flat[:, 0] = feature0
    episode_starts = np.array([0, 2, 3], dtype=np.int64)
    episode_lengths = np.array([2, 1, 2], dtype=np.int64)

    def reference_step(step: float) -> float:
        # Nonnegative feature 0, identity trunk, then tanh of each readout.
        # The ensemble mean is the float32 sum of the three outputs, divided by 3.
        total = None
        step_t = torch.tensor(step, dtype=torch.float32)
        for weight in readouts:
            output = torch.tanh(torch.tensor(weight, dtype=torch.float32) * step_t)
            total = output if total is None else total + output
        assert total is not None
        return float((total / float(len(readouts))).double())

    per_step = np.array([reference_step(float(step)) for step in feature0], dtype=np.float64)
    v = np.array(
        [per_step[0] + per_step[1], per_step[2], per_step[3] + per_step[4]],
        dtype=np.float64,
    )
    assert v[0] == 0.0
    assert not np.allclose(v, v[0])
    mean = float(v.mean())
    expected = math.sqrt(float(np.mean((v - mean) ** 2)))
    step_mean = float(per_step.mean())
    step_sigma = math.sqrt(float(np.mean((per_step - step_mean) ** 2)))
    assert expected != pytest.approx(step_sigma)

    device = torch.device("cpu")
    got = sigma_v_reference(state_dicts, sa_flat, episode_starts, episode_lengths, device)
    assert isinstance(got, float)
    assert got == pytest.approx(expected)

    constant_sa = np.zeros((4, 5), dtype=np.float32)
    constant_sa[:, 0] = 1.0
    constant = sigma_v_reference(
        state_dicts,
        constant_sa,
        np.array([0, 2], dtype=np.int64),
        np.array([2, 2], dtype=np.int64),
        device,
    )
    assert constant == 0.0


def _problem(kind: str) -> dict:
    """Synthetic problems. Seed 11 is not a Test 1P table seed."""
    torch.manual_seed(0)
    if kind == "invisible":
        readout = np.array([0.01, 0.02, 0.03, 0.04, 0.05], dtype=np.float32)
        eye = np.eye(5, dtype=np.float32)
        segment = np.zeros((6, 1, 5), dtype=np.float32)
        segment[:, :, 0] = 1.0
        labels = np.zeros((6, 1), dtype=np.float32)
        starts = np.arange(5, dtype=np.int64)
        lengths = np.ones(5, dtype=np.int64)
        return dict(
            state_dicts=_state_dicts(readout),
            seg1=segment,
            seg2=segment.copy(),
            labels=labels,
            fit_sa=eye,
            fit_starts=starts,
            fit_lengths=lengths,
            fit_n=5,
            score_sa=eye.copy(),
            score_starts=starts.copy(),
            score_lengths=lengths.copy(),
            score_n=5,
            seed=11,
            bias1=False,
            device=torch.device("cpu"),
        )
    if kind != "pinned":
        raise ValueError(kind)
    # Two saturated groups. Spread is already at the tanh bound, and every
    # cross-group pair has the same margin, so a reordering is not feasible.
    readout = np.array([-20.0, -20.0, 20.0, 20.0, 20.0], dtype=np.float32)
    blocks = []
    for episode in range(5):
        block = np.zeros((1, 5), dtype=np.float32)
        block[:, episode] = 1.0
        blocks.append(block)
    archive = np.concatenate(blocks, axis=0)
    starts = np.arange(5, dtype=np.int64)
    lengths = np.ones(5, dtype=np.int64)
    rank = (0, 0, 1, 1, 1)
    left = []
    right = []
    labels = []
    for i in range(5):
        for j in range(5):
            if rank[i] == rank[j]:
                continue
            left.append(blocks[i])
            right.append(blocks[j])
            labels.append(0 if rank[i] > rank[j] else 1)
    return dict(
        state_dicts=_state_dicts(readout),
        seg1=np.stack(left),
        seg2=np.stack(right),
        labels=np.asarray(labels, dtype=np.float32).reshape(-1, 1),
        fit_sa=archive,
        fit_starts=starts,
        fit_lengths=lengths,
        fit_n=5,
        score_sa=archive.copy(),
        score_starts=starts.copy(),
        score_lengths=lengths.copy(),
        score_n=5,
        seed=11,
        bias1=False,
        device=torch.device("cpu"),
    )


def _swapped_readout_ray():
    """Reference readout (1, -1) and the swapped final iterate (-1, 1).

    One labeled pair. The swap worsens the preference likelihood, so the
    final iterate is outside a tight budget and inside a budget that only
    the hard-check slack can cover.
    """
    reference = np.array([1.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    swapped = np.array([-1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    models = models_from_state_dicts(_state_dicts(reference), torch.device("cpu"))
    theta_hat = _snapshot(models)
    seg1 = torch.zeros(1, 1, 5)
    seg2 = torch.zeros(1, 1, 5)
    seg1[0, 0, 0] = 1.0
    seg2[0, 0, 1] = 1.0
    labels = torch.zeros(1, dtype=torch.long)
    baseline = -_likelihood_drop(models, seg1, seg2, labels, 0.0)
    for model, state in zip(models, _state_dicts(swapped)):
        model.load_state_dict(state)
    final = _snapshot(models)
    return models, theta_hat, final, baseline, seg1, seg2, labels


def _ray_endpoints(models, theta_hat, final, baseline, seg1, seg2, labels, eps_scale: float):
    """Independent 40-step bisection on [0, 1], no slack."""
    direction = [end - origin for end, origin in zip(final, theta_hat)]
    lo = 0.0
    hi = 1.0

    def drop_at(alpha: float) -> float:
        _apply_direction(models, theta_hat, direction, alpha)
        return _likelihood_drop(models, seg1, seg2, labels, baseline)

    for _ in range(N_BISECTIONS):
        mid = 0.5 * (lo + hi)
        trial = drop_at(mid)
        if math.isfinite(trial) and trial <= eps_scale:
            lo = mid
        else:
            hi = mid
    return lo, hi, drop_at


def test_infeasible_final_iterate_bisects_to_the_ray_boundary() -> None:
    models, theta_hat, final, baseline, seg1, seg2, labels = _swapped_readout_ray()
    eps_scale = 0.2
    drop_final = _likelihood_drop(models, seg1, seg2, labels, baseline)
    assert drop_final > eps_scale
    assert not is_feasible(drop_final, eps_scale)

    alpha = repair_infeasible_final(
        models,
        theta_hat,
        eps_scale=eps_scale,
        baseline=baseline,
        seg1=seg1,
        seg2=seg2,
        labels=labels,
    )
    repaired = _snapshot(models)
    assert alpha is not None
    assert 0.0 < alpha < 1.0
    assert any(not torch.equal(left, right) for left, right in zip(repaired, final))
    lo, hi, drop_at = _ray_endpoints(
        models, theta_hat, final, baseline, seg1, seg2, labels, eps_scale
    )
    assert alpha == lo
    assert hi - lo == 2.0 ** -N_BISECTIONS
    drop_lo = drop_at(lo)
    drop_hi = drop_at(hi)
    assert drop_lo <= eps_scale
    assert drop_lo > eps_scale - 1e-6
    assert drop_hi > eps_scale
    _apply_direction(
        models,
        theta_hat,
        [end - origin for end, origin in zip(final, theta_hat)],
        alpha,
    )
    on_ray = _snapshot(models)
    assert all(torch.equal(left, right) for left, right in zip(repaired, on_ray))


def test_feasible_final_iterate_is_left_unchanged() -> None:
    models, theta_hat, _final, baseline, seg1, seg2, labels = _swapped_readout_ray()
    drop_final = _likelihood_drop(models, seg1, seg2, labels, baseline)
    eps_scale = drop_final - 0.5 * FEASIBILITY_SLACK
    assert drop_final > eps_scale
    assert is_feasible(drop_final, eps_scale)
    before = _snapshot(models)
    alpha = repair_infeasible_final(
        models,
        theta_hat,
        eps_scale=eps_scale,
        baseline=baseline,
        seg1=seg1,
        seg2=seg2,
        labels=labels,
    )
    assert alpha is None
    after = _snapshot(models)
    assert all(torch.equal(left, right) for left, right in zip(before, after))


def test_identical_seeds_reproduce() -> None:
    kwargs = _problem("invisible")
    first = compute_gauge(**kwargs)
    second = compute_gauge(**kwargs)
    assert first["incomplete"] is False
    assert second == first


def test_invisible_reordering_is_large_and_pinned_reordering_is_near_zero() -> None:
    invisible = compute_gauge(**_problem("invisible"))
    pinned = compute_gauge(**_problem("pinned"))
    assert invisible["incomplete"] is False
    assert pinned["incomplete"] is False
    assert invisible["chi_tau"] > 0.5
    assert pinned["chi_tau"] < 0.05
    assert abs(pinned["chi_mag"]) < 0.05


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "replica_test1p.run", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_rejects_mps_and_bad_task_id() -> None:
    refused = _run_cli(
        ["--task-id", "0", "--device", "mps", "--manifest", "missing", "--repo", "."]
    )
    assert refused.returncode == 2
    assert refused.stdout == ""
    bad = _run_cli(
        ["--task-id", "99", "--device", "cpu", "--manifest", "missing", "--repo", "."]
    )
    assert bad.returncode == 2
    assert bad.stdout == ""


def test_cli_hash_mismatch_exits_93_without_writing(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    run = (
        repo
        / "BPref"
        / "exp"
        / "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000_x_seed21051"
        / "checkpoints"
    )
    run.mkdir(parents=True)
    payload = b"stage-a-bytes"
    names = [
        "reward_model_190000_0.pt",
        "reward_model_190000_1.pt",
        "reward_model_190000_2.pt",
        "prefbuf_190000.npz",
        "archive_170000.npz",
        "archive_190000.npz",
    ]
    import hashlib

    lines = []
    for name in names:
        (run / name).write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        rel = (run / name).relative_to(repo).as_posix()
        lines.append(f"{digest}  {rel}")
    lines[0] = "0" * 64 + "  " + lines[0].split()[1]
    manifest = tmp_path / "manifest.sha256"
    manifest.write_text("\n".join(lines) + "\n")
    out = tmp_path / "should_not_exist.json"
    proc = _run_cli(
        [
            "--task-id",
            "0",
            "--device",
            "cpu",
            "--manifest",
            str(manifest),
            "--repo",
            str(repo),
            "--out",
            str(out),
        ]
    )
    assert proc.returncode == 93
    assert proc.stdout == ""
    assert not out.exists()


_PRIMARY_ROWS = (
    (
        "Primary",
        "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000",
        tuple(range(21051, 21061)),
    ),
    (
        "Secondary",
        "PEBBLE_nullspace_phase1_m0.2",
        (12348, 20011, 20012),
    ),
    (
        "Report-only",
        "PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000",
        tuple(range(21061, 21071)),
    ),
    (
        "Report-only",
        "PEBBLE_nullspace_stoc_beta0.25_fb1000",
        tuple(range(21071, 21081)),
    ),
    (
        "Control",
        "PEBBLE_nullspace_oracle_m0.0",
        (12345, 20001, 20002),
    ),
    (
        "Control",
        "PEBBLE_nullspace_planted_m0.2_bias0",
        (30001, 30002, 30003),
    ),
    (
        "Control",
        "PEBBLE_nullspace_planted_m0.2_bias1",
        (30001, 30002, 30003),
    ),
)

_STAGE_A_NAMES = (
    "reward_model_190000_0.pt",
    "reward_model_190000_1.pt",
    "reward_model_190000_2.pt",
    "prefbuf_190000.npz",
    "archive_170000.npz",
    "archive_190000.npz",
)


def _locked_primary() -> list[tuple[int, str, str, int, bool]]:
    locked = []
    for pool, experiment, seeds in _PRIMARY_ROWS:
        for seed in seeds:
            locked.append(
                (len(locked), pool, experiment, seed, experiment.endswith("_bias1"))
            )
    return locked


def test_primary_indices_seeds_and_default_paths_unchanged() -> None:
    locked = _locked_primary()
    assert len(locked) == 42
    assert len(POPULATION) == 42
    assert [task.index for task in POPULATION] == list(range(42))
    for task, (index, pool, experiment, seed, bias1) in zip(POPULATION, locked, strict=True):
        assert task_by_id(index) == task
        assert task_by_id(index, None) == task
        assert (task.index, task.pool, task.experiment, task.seed, task.bias1) == (
            index,
            pool,
            experiment,
            seed,
            bias1,
        )
        path = _default_out(REPO, experiment, seed)
        assert path == (
            REPO
            / "results"
            / "runs"
            / "gauge_test1p_replica"
            / f"{experiment}_seed{seed}.json"
        )
        assert "gauge_test1p_s1_replica" not in path.as_posix()
    assert all(task.experiment != "PEBBLE_nullspace_baserate_m0.2_fb1000" for task in POPULATION)
    assert all(task.pool != "s1" for task in POPULATION)
    assert all(task.seed not in range(21031, 21041) for task in POPULATION)


def test_s1_population_is_separate_and_records_use_the_s1_directory() -> None:
    assert len(S1_POPULATION) == 10
    assert [task.index for task in S1_POPULATION] == list(range(10))
    assert [task.seed for task in S1_POPULATION] == list(range(21031, 21041))
    for index, seed in enumerate(range(21031, 21041)):
        task = task_by_id(index, "s1")
        assert task is S1_POPULATION[index]
        assert task.index == index
        assert task.seed == seed
        assert task.pool == "s1"
        assert task.bias1 is False
        assert task.experiment == "PEBBLE_nullspace_baserate_m0.2_fb1000"
        path = _default_out(REPO, task.experiment, task.seed, "s1")
        assert path == (
            REPO
            / "results"
            / "runs"
            / "gauge_test1p_s1_replica"
            / f"PEBBLE_nullspace_baserate_m0.2_fb1000_seed{seed}.json"
        )
    with pytest.raises(IndexError):
        task_by_id(10, "s1")
    with pytest.raises(IndexError):
        task_by_id(-1, "s1")


def _write_manifest(repo: Path, experiment: str, seed: int, *, corrupt: bool) -> Path:
    run = repo / "BPref" / "exp" / f"{experiment}_x_seed{seed}" / "checkpoints"
    run.mkdir(parents=True)
    payload = b"stage-a-bytes"
    lines = []
    for name in _STAGE_A_NAMES:
        (run / name).write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        rel = (run / name).relative_to(repo).as_posix()
        lines.append(f"{digest}  {rel}")
    if corrupt:
        lines[0] = "0" * 64 + "  " + lines[0].split()[1]
    manifest = repo.parent / f"{experiment}_seed{seed}.sha256"
    manifest.write_text("\n".join(lines) + "\n")
    return manifest


def _stub_stage_a(monkeypatch: pytest.MonkeyPatch) -> dict:
    from replica_test1p import run as run_mod

    seen: dict = {}

    def fake_compute(**kwargs):
        seen.update(kwargs)
        return {
            "incomplete": False,
            "incomplete_reason": None,
            "epsilon": 0.0,
            "chi_tau": 0.0,
            "chi_mag": 0.0,
            "random_member": 0,
            "selected_restart_tau": 0,
            "selected_restart_mag": 0,
        }

    monkeypatch.setattr(run_mod, "compute_gauge", fake_compute)
    monkeypatch.setattr(run_mod, "_load_state_dict", lambda path: {})
    monkeypatch.setattr(
        run_mod,
        "load_allowed_npz",
        lambda path, keys: {key: None for key in keys},
    )
    return seen


def test_cli_without_population_still_writes_the_primary_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from replica_test1p import run as run_mod

    repo = tmp_path / "repo"
    experiment = "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000"
    manifest = _write_manifest(repo, experiment, 21051, corrupt=False)
    seen = _stub_stage_a(monkeypatch)
    code = run_mod.main(
        [
            "--task-id",
            "0",
            "--device",
            "cpu",
            "--manifest",
            str(manifest),
            "--repo",
            str(repo),
        ]
    )
    assert code == 0
    written = (
        repo
        / "results"
        / "runs"
        / "gauge_test1p_replica"
        / f"{experiment}_seed21051.json"
    )
    assert written.is_file()
    assert not (repo / "results" / "runs" / "gauge_test1p_s1_replica").exists()
    payload = json.loads(written.read_text())
    assert payload["experiment"] == experiment
    assert payload["seed"] == 21051
    assert payload["pool"] == "Primary"
    assert seen["seed"] == 21051
    assert seen["bias1"] is False


def test_cli_s1_records_go_to_the_s1_replica_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from replica_test1p import run as run_mod

    repo = tmp_path / "repo"
    experiment = "PEBBLE_nullspace_baserate_m0.2_fb1000"
    manifest = _write_manifest(repo, experiment, 21040, corrupt=False)
    seen = _stub_stage_a(monkeypatch)
    code = run_mod.main(
        [
            "--task-id",
            "9",
            "--population",
            "s1",
            "--device",
            "cpu",
            "--manifest",
            str(manifest),
            "--repo",
            str(repo),
        ]
    )
    assert code == 0
    written = (
        repo
        / "results"
        / "runs"
        / "gauge_test1p_s1_replica"
        / f"{experiment}_seed21040.json"
    )
    assert written.is_file()
    assert not (repo / "results" / "runs" / "gauge_test1p_replica").exists()
    payload = json.loads(written.read_text())
    assert payload["experiment"] == experiment
    assert payload["seed"] == 21040
    assert payload["pool"] == "s1"
    assert seen["seed"] == 21040
    assert seen["bias1"] is False


def test_s1_task_ten_is_out_of_range_while_primary_task_ten_remains() -> None:
    s1 = _run_cli(
        [
            "--task-id",
            "10",
            "--population",
            "s1",
            "--device",
            "cpu",
            "--manifest",
            "missing",
            "--repo",
            ".",
        ]
    )
    assert s1.returncode == 2
    assert s1.stdout == ""
    assert "task-id out of range" in s1.stderr

    primary = _run_cli(
        ["--task-id", "10", "--device", "cpu", "--manifest", "missing", "--repo", "."]
    )
    assert primary.returncode == 2
    assert primary.stdout == ""
    assert "manifest not found" in primary.stderr
    assert "out of range" not in primary.stderr


def test_s1_hash_mismatch_exits_93_without_writing(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    experiment = "PEBBLE_nullspace_baserate_m0.2_fb1000"
    manifest = _write_manifest(repo, experiment, 21031, corrupt=True)
    proc = _run_cli(
        [
            "--task-id",
            "0",
            "--population",
            "s1",
            "--device",
            "cpu",
            "--manifest",
            str(manifest),
            "--repo",
            str(repo),
        ]
    )
    assert proc.returncode == 93
    assert proc.stdout == ""
    assert not (
        repo / "results" / "runs" / "gauge_test1p_s1_replica" / f"{experiment}_seed21031.json"
    ).exists()
    assert not (repo / "results" / "runs" / "gauge_test1p_replica").exists()
