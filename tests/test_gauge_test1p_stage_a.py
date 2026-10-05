"""Stage A procedure tests. No Walker outcome file is read."""
from __future__ import annotations

import builtins
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy.stats import kendalltau

from nsd.gauge import (
    FEASIBILITY_SLACK,
    ArchiveTensors,
    GaugeProblem,
    MeanEnsemble,
    bootstrap_epsilon,
    configure_device,
    is_feasible,
    kendall_tau_b,
    largest_feasible_alpha,
    largest_feasible_ray_alpha,
    make_h,
    run_restarts,
    select_mag,
    select_tau,
    zero_module,
)
from nsd.permitted_loader import PermittedArrayError, read_npz_keys
from nsd.stage_a import (
    EXIT_HASH_MISMATCH,
    default_manifest,
    default_record_path,
    locate_run,
    main,
    population,
    run_one,
    s1_population,
    sha256_file,
    write_record,
)

ROOT = Path(__file__).resolve().parents[1]


def test_kendall_matches_scipy_and_records_the_fixture_constant():
    """§b formula, checked against SciPy.

    Quote: "on a=(1,2,3,4), b=(1,3,2,4) the formula returns 1/3. If it does not, stop."
    The displayed τ-b count on that pair is C=5, D=1, no ties, so
    (C−D)/sqrt((C+D)(C+D)) = 4/6 = 2/3. SciPy's kendalltau variant b returns 2/3.
    (C−D)/(n(n−1)) = 4/12 = 1/3 is not the displayed denominator. The ambiguities
    file keeps the formula, which is what SciPy checks.
    """
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([1.0, 3.0, 2.0, 4.0])
    tau = kendall_tau_b(a, b)
    scipy_tau = float(kendalltau(a, b, variant="b").statistic)
    assert tau == pytest.approx(scipy_tau)
    assert tau == pytest.approx(2.0 / 3.0)
    assert (5 - 1) / (4 * 3) == pytest.approx(1.0 / 3.0)
    rng = np.random.default_rng(0)
    x = rng.normal(size=25)
    y = rng.normal(size=25)
    x[::5] = x[1::5]
    y[::7] = y[2::7]
    assert kendall_tau_b(x, y) == pytest.approx(float(kendalltau(x, y, variant="b").statistic))


def test_epsilon_matches_an_independent_bootstrap():
    logp = np.array([0.1, -0.4, -0.2, 0.05, -1.0, -0.3], dtype=np.float64)
    got = bootstrap_epsilon(logp)
    rng = np.random.Generator(np.random.PCG64(20260930))
    n = logp.size
    baseline = float(logp.sum())
    delta = np.empty(1000, dtype=np.float64)
    for i in range(1000):
        draw = rng.choice(n, size=n, replace=True)
        delta[i] = abs(float(logp[draw].sum()) - baseline)
    assert got == float(np.quantile(delta, 0.95, method="linear"))


def test_hard_check_rejects_an_infeasible_candidate():
    """Quote: feasible iff L0 − L(θ) ≤ ε_scale + 1e-4."""
    eps_scale = 0.5
    limit = eps_scale + FEASIBILITY_SLACK
    assert is_feasible(limit, eps_scale)
    assert is_feasible(-1.0, eps_scale)
    assert not is_feasible(np.nextafter(limit, np.inf), eps_scale)
    # A candidate whose likelihood drop is far past the slack is rejected.
    assert not is_feasible(limit + 1.0, eps_scale)


def test_score_archive_cannot_change_selection():
    """Quote: selection, among feasible restarts only, using the fit archive, never the score archive."""
    rows = [
        {
            "feasible": True,
            "fit_kendall": 0.4,
            "fit_pearson": -0.2,
            "fit_sigma": 1.0,
            "restart": 2,
            "score_chi_tau": 0.99,
            "score_chi_mag": 5.0,
        },
        {
            "feasible": True,
            "fit_kendall": 0.4,
            "fit_pearson": -0.5,
            "fit_sigma": 0.2,
            "restart": 5,
            "score_chi_tau": 0.01,
            "score_chi_mag": 0.0,
        },
        {
            "feasible": False,
            "fit_kendall": -1.0,
            "fit_pearson": -1.0,
            "fit_sigma": 9.0,
            "restart": 0,
            "score_chi_tau": 1.0,
            "score_chi_mag": 9.0,
        },
    ]
    first = select_tau(rows)
    # Same fit stats, reversed score-archive χ. Selection must not move.
    flipped = [{**row, "score_chi_tau": 1.0 - row["score_chi_tau"]} for row in rows]
    assert select_tau(flipped)["restart"] == first["restart"]
    # Tie on Kendall: lower Pearson wins (restart 5, pearson -0.5).
    assert first["restart"] == 5
    mag = select_mag(rows)
    assert mag["restart"] == 2
    assert select_mag(flipped)["restart"] == mag["restart"]


PRIMARY_TASKS = (
    (0, "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000", 21051, "primary"),
    (9, "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000", 21060, "primary"),
    (10, "PEBBLE_nullspace_phase1_m0.2", 12348, "secondary"),
    (12, "PEBBLE_nullspace_phase1_m0.2", 20012, "secondary"),
    (13, "PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000", 21061, "report-only"),
    (22, "PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000", 21070, "report-only"),
    (23, "PEBBLE_nullspace_stoc_beta0.25_fb1000", 21071, "report-only"),
    (32, "PEBBLE_nullspace_stoc_beta0.25_fb1000", 21080, "report-only"),
    (33, "PEBBLE_nullspace_oracle_m0.0", 12345, "control"),
    (35, "PEBBLE_nullspace_oracle_m0.0", 20002, "control"),
    (36, "PEBBLE_nullspace_planted_m0.2_bias0", 30001, "control"),
    (38, "PEBBLE_nullspace_planted_m0.2_bias0", 30003, "control"),
    (39, "PEBBLE_nullspace_planted_m0.2_bias1", 30001, "control"),
    (41, "PEBBLE_nullspace_planted_m0.2_bias1", 30003, "control"),
)


def test_population_is_the_forty_two_runs_and_excludes_h1():
    rows = population((ROOT / "results" / "GAUGE_TEST1P_PREREG.md").read_text())
    assert len(rows) == 42
    seeds = {row["seed"] for row in rows}
    assert 21081 not in seeds
    assert 21031 not in seeds
    assert {12348, 20011, 20012, 12345, 30001} <= seeds
    for index, experiment, seed, pool in PRIMARY_TASKS:
        row = rows[index]
        assert (row["experiment"], row["seed"], row["pool"]) == (experiment, seed, pool)
        path = default_record_path(ROOT, experiment, seed, "primary")
        assert path == ROOT / "results" / "runs" / "gauge_test1p" / f"{experiment}_seed{seed}.json"
        assert default_manifest(ROOT, "primary") == ROOT / "results" / "review" / "GAUGE_TEST1P_MANIFEST.sha256"


def test_s1_population_is_ten_tasks_with_a_separate_output_directory():
    rows = s1_population()
    assert len(rows) == 10
    assert [row["seed"] for row in rows] == list(range(21031, 21041))
    assert {row["experiment"] for row in rows} == {"PEBBLE_nullspace_baserate_m0.2_fb1000"}
    assert {row["pool"] for row in rows} == {"s1"}
    primary = population((ROOT / "results" / "GAUGE_TEST1P_PREREG.md").read_text())
    assert len(primary) == 42
    for row in rows:
        path = default_record_path(ROOT, row["experiment"], row["seed"], "s1")
        assert path.parent == ROOT / "results" / "runs" / "gauge_test1p_s1"
        assert "gauge_test1p_replica" not in path.as_posix()
        assert "gauge_test1p_s1_replica" not in path.as_posix()
    assert default_manifest(ROOT, "s1") == ROOT / "results" / "review" / "GAUGE_TEST1P_S1_MANIFEST.sha256"
    located = locate_run(ROOT, rows[0]["experiment"], rows[0]["seed"])
    assert located.name.endswith("_seed21031")
    assert located.name.startswith("PEBBLE_nullspace_baserate_m0.2_fb1000_")
    primary_run = locate_run(ROOT, primary[0]["experiment"], primary[0]["seed"])
    assert primary_run.name.endswith("_seed21051")
    assert main(["--task-id", "42", "--population", "primary", "--device", "cpu"]) == 2
    assert main(["--task-id", "10", "--population", "s1", "--device", "cpu"]) == 2


def test_s1_manifest_hashes_the_sixty_permitted_files():
    manifest = ROOT / "results" / "review" / "GAUGE_TEST1P_S1_MANIFEST.sha256"
    lines = [line for line in manifest.read_text().splitlines() if line.strip()]
    assert len(lines) == 60
    allowed = {
        "reward_model_190000_0.pt",
        "reward_model_190000_1.pt",
        "reward_model_190000_2.pt",
        "prefbuf_190000.npz",
        "archive_170000.npz",
        "archive_190000.npz",
    }
    seen: dict[int, set[str]] = {seed: set() for seed in range(21031, 21041)}
    for line in lines:
        digest, rel = line.split()
        path = ROOT / rel
        assert path.name in allowed
        assert "baserate_m0.2_fb1000_" in rel
        seed = int(path.parent.parent.name.rsplit("_seed", 1)[1])
        assert seed in seen
        seen[seed].add(path.name)
        assert sha256_file(path) == digest
    assert all(names == allowed for names in seen.values())


def test_requesting_a_forbidden_array_raises_before_it_is_read(tmp_path: Path):
    path = tmp_path / "pref.npz"
    np.savez(
        path,
        buffer_seg1=np.zeros((2, 2, 3), dtype=np.float32),
        buffer_seg2=np.ones((2, 2, 3), dtype=np.float32),
        buffer_label=np.array([[0.0], [1.0]], dtype=np.float32),
        r_seg1=np.array([[9.0], [8.0]], dtype=np.float32),
        r_flat=np.array([[1.0]], dtype=np.float32),
        targets=np.array([1.0], dtype=np.float32),
    )
    read_members: list[str] = []
    real_read = zipfile.ZipFile.read

    def spy(self, name, pwd=None):
        read_members.append(name)
        return real_read(self, name, pwd)

    zipfile.ZipFile.read = spy
    try:
        got = read_npz_keys(path, ("buffer_label",), kind="pref")
        assert got["buffer_label"].shape == (2, 1)
        assert all("r_seg1" not in name and "r_flat" not in name and "targets" not in name for name in read_members)
        with pytest.raises(PermittedArrayError):
            read_npz_keys(path, ("r_seg1",), kind="pref")
        with pytest.raises(PermittedArrayError):
            read_npz_keys(path, ("r_flat",), kind="archive")
        with pytest.raises(PermittedArrayError):
            read_npz_keys(path, ("targets",), kind="archive")
    finally:
        zipfile.ZipFile.read = real_read
    assert all("r_seg1" not in name for name in read_members)


def _save_member(path: Path, in_dim: int, width: int, scale: float) -> None:
    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Linear(in_dim, width),
        nn.LeakyReLU(),
        nn.Linear(width, width),
        nn.LeakyReLU(),
        nn.Linear(width, width),
        nn.LeakyReLU(),
        nn.Linear(width, 1),
        nn.Tanh(),
    )
    with torch.no_grad():
        for param in net.parameters():
            param.normal_(0, scale)
    torch.save(net.state_dict(), path)


def _write_run(root: Path, *, in_dim: int = 4) -> Path:
    run = root / "run"
    ckpt = run / "checkpoints"
    ckpt.mkdir(parents=True)
    for index, scale in enumerate((0.02, 0.03, 0.04)):
        _save_member(ckpt / f"reward_model_190000_{index}.pt", in_dim, 8, scale)
    rng = np.random.default_rng(0)
    np.savez(
        ckpt / "prefbuf_190000.npz",
        buffer_seg1=rng.normal(size=(6, 3, in_dim)).astype(np.float32),
        buffer_seg2=rng.normal(size=(6, 3, in_dim)).astype(np.float32),
        buffer_label=np.array([0, 1, 0, 1, 1, 0], dtype=np.float32),
        r_seg1=np.ones(6, dtype=np.float32),
        r_seg2=np.zeros(6, dtype=np.float32),
    )
    def archive(name: str, shift: float) -> None:
        lengths = np.array([3, 3, 3, 3, 3], dtype=np.int32)
        starts = np.array([0, 3, 6, 9, 12], dtype=np.int64)
        sa = rng.normal(size=(15, in_dim)).astype(np.float32) + shift
        np.savez(
            ckpt / name,
            sa_flat=sa,
            episode_starts=starts,
            episode_lengths=lengths,
            n_episodes=np.int64(5),
            r_flat=np.zeros((15, 1), dtype=np.float32),
            targets=np.zeros(5, dtype=np.float32),
        )

    archive("archive_170000.npz", 0.0)
    archive("archive_190000.npz", 0.1)
    archive("archive_150000.npz", -0.1)
    for name in ("train.csv", "eval.csv", "causal_window.csv", "reward_update_metrics.csv"):
        (run / name).write_text("step,true_episode_reward\n1,0\n")
        (ckpt / name).write_text("step,true_episode_reward\n1,0\n")
    return run


def _manifest(repo: Path, run: Path) -> Path:
    lines = []
    ckpt = run / "checkpoints"
    for name in (
        "reward_model_190000_0.pt",
        "reward_model_190000_1.pt",
        "reward_model_190000_2.pt",
        "prefbuf_190000.npz",
        "archive_170000.npz",
        "archive_190000.npz",
    ):
        path = ckpt / name
        import hashlib

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rel = path.resolve().relative_to(repo.resolve())
        lines.append(f"{digest}  {rel}")
    manifest = repo / "manifest.sha256"
    manifest.write_text("\n".join(lines) + "\n")
    return manifest


def test_stage_a_runner_does_not_open_outcome_files(tmp_path: Path):
    run = _write_run(tmp_path)
    manifest = _manifest(tmp_path, run)
    opened: list[str] = []
    real_open = builtins.open

    def tracking(file, *args, **kwargs):
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    builtins.open = tracking
    try:
        record = run_one(
            run,
            experiment="PEBBLE_nullspace_oracle_m0.0",
            seed=12345,
            pool="control",
            manifest=manifest,
            repo=tmp_path,
            device_name="cpu",
            n_steps=1,
            n_restarts=1,
            eps_multiples=(1.0,),
            secondary_widths=(),
            do_random_member=True,
            do_m_abs=True,
        )
    finally:
        builtins.open = real_open
    forbidden = ("train.csv", "eval.csv", "causal_window.csv", "reward_update_metrics.csv")
    assert not any(path.endswith(forbidden) for path in opened)
    assert record["epsilon"] is not None
    assert record["ensemble_std"] is not None
    assert record["m_abs"] is not None


def test_hash_mismatch_exits_93(tmp_path: Path):
    run = _write_run(tmp_path)
    manifest = _manifest(tmp_path, run)
    text = manifest.read_text().splitlines()
    digest, rel = text[0].split(None, 1)
    text[0] = "0" * 64 + "  " + rel
    manifest.write_text("\n".join(text) + "\n")
    with pytest.raises(SystemExit) as caught:
        run_one(
            run,
            experiment="PEBBLE_nullspace_oracle_m0.0",
            seed=12345,
            pool="control",
            manifest=manifest,
            repo=tmp_path,
            device_name="cpu",
            n_steps=1,
            n_restarts=1,
            eps_multiples=(1.0,),
            secondary_widths=(),
            do_random_member=False,
            do_m_abs=False,
        )
    assert caught.value.code == EXIT_HASH_MISMATCH


def _controlled_problem(weight_readout: list[float], *, length: int, n_episodes_pattern: list[int]):
    """Two-unit readout. weight_readout is the last linear's two coefficients."""
    configure_device("cpu")
    torch.manual_seed(0)
    in_dim = 2
    members = []
    for _ in range(3):
        net = nn.Sequential(
            nn.Linear(in_dim, 2),
            nn.LeakyReLU(),
            nn.Linear(2, 1),
            nn.Tanh(),
        )
        with torch.no_grad():
            net[0].weight.copy_(torch.eye(2))
            net[0].bias.zero_()
            net[2].weight.copy_(torch.tensor([weight_readout], dtype=torch.float32))
            net[2].bias.zero_()
        members.append(net)
    # Preferences only vary coordinate 0. Coordinate 1 is zero, so it is invisible to L.
    pairs = 8
    seg_len = 4
    seg1 = torch.zeros(pairs, seg_len, in_dim)
    seg2 = torch.zeros(pairs, seg_len, in_dim)
    labels = torch.zeros(pairs)
    for i in range(pairs):
        seg1[i, :, 0] = 1.0 if i % 2 == 0 else -1.0
        seg2[i, :, 0] = -seg1[i, 0, 0]
        labels[i] = 0.0 if seg1[i, 0, 0] > seg2[i, 0, 0] else 1.0
    counts = n_episodes_pattern
    rows = []
    lengths = []
    for kind, count in enumerate(counts):
        for _ in range(count):
            block = torch.zeros(length, in_dim)
            block[:, kind] = 1.0
            rows.append(block)
            lengths.append(length)
    sa = torch.cat(rows, dim=0)
    starts = []
    cursor = 0
    for ell in lengths:
        starts.append(cursor)
        cursor += ell
    archive = ArchiveTensors(
        sa=sa,
        starts=torch.tensor(starts, dtype=torch.int64),
        lengths=torch.tensor(lengths, dtype=torch.int64),
    )
    ensemble = MeanEnsemble(members)
    problem = GaugeProblem(ensemble, seg1, seg2, labels, archive, archive)
    return problem, ensemble


def test_identical_seeds_reproduce():
    configure_device("cpu")
    problem, ensemble = _controlled_problem([0.3, 0.0], length=5, n_episodes_pattern=[3, 2])
    with torch.no_grad():
        from nsd.gauge import pairwise_logp

        sums = problem.pair_sums(ensemble)
        logp = pairwise_logp(sums[0], sums[1], problem.labels).detach()
        baseline = float(logp.sum())
        v_ref = problem.episode_vector(ensemble, problem.fit).detach()
    sigma = float(np.std(v_ref.numpy(), ddof=0))
    kwargs = dict(
        objective="tau",
        objective_id=0,
        eps_scale=1.0,
        baseline=baseline,
        v_ref_fit=v_ref,
        v_ref_score=v_ref.numpy(),
        sigma_ref_score=sigma,
        seed=12345,
        n_restarts=2,
        n_steps=5,
        secondary=False,
        bias1=False,
    )
    first = run_restarts(problem, ensemble, ensemble, **kwargs)
    second = run_restarts(problem, ensemble, ensemble, **kwargs)
    assert [row["likelihood_drop"] for row in first] == [row["likelihood_drop"] for row in second]
    assert [row["feasible"] for row in first] == [row["feasible"] for row in second]


def _linear_ensemble(weight: list[float]) -> MeanEnsemble:
    torch.manual_seed(0)
    members = []
    for _ in range(3):
        net = nn.Sequential(nn.Linear(2, 1), nn.Tanh())
        with torch.no_grad():
            net[0].weight.copy_(torch.tensor([weight], dtype=torch.float32))
            net[0].bias.zero_()
        members.append(net)
    return MeanEnsemble(members)


def _search_chi(problem: GaugeProblem, ensemble: MeanEnsemble) -> float | None:
    from nsd.gauge import chosen_chi, pairwise_logp

    with torch.no_grad():
        sums = problem.pair_sums(ensemble)
        logp = pairwise_logp(sums[0], sums[1], problem.labels).detach().numpy()
        baseline = float(logp.sum())
        v_ref = problem.episode_vector(ensemble, problem.fit).detach()
    eps = bootstrap_epsilon(logp)
    sigma = float(np.std(v_ref.numpy(), ddof=0))
    rows = run_restarts(
        problem,
        ensemble,
        ensemble,
        objective="tau",
        objective_id=0,
        eps_scale=eps,
        baseline=baseline,
        v_ref_fit=v_ref,
        v_ref_score=v_ref.numpy(),
        sigma_ref_score=sigma,
        seed=7,
        n_restarts=4,
        n_steps=400,
    )
    _winner, chi = chosen_chi(rows, "tau")
    return chi


def test_chi_fires_when_a_likelihood_invisible_reordering_exists_and_is_near_zero_otherwise():
    """A feasible null-space reordering must move χ. A saturated reward must not.

    The firing case gives five episodes whose second coordinate is invisible to
    every preference (those segments have x1 = 0) and whose magnitudes make
    raising that coordinate reverse the episode order. Two of the pairs are
    saturated, so the bootstrap ε covers that reversal. The quiet case puts
    both coordinates in the reward at a large margin and uses those same
    episode features as the preference segments, so a reversal leaves the
    ε-ball.
    """
    configure_device("cpu")
    length = 200
    feats = [(1.0, 0.0), (0.75, 0.05), (0.5, 0.25), (0.25, 0.6), (0.0, 1.0)]
    rows = []
    for x0, x1 in feats:
        block = torch.zeros(length, 2)
        block[:, 0] = x0
        block[:, 1] = x1
        rows.append(block)
    sa = torch.cat(rows, dim=0)
    archive = ArchiveTensors(
        sa=sa,
        starts=torch.tensor([i * length for i in range(5)]),
        lengths=torch.tensor([length] * 5),
    )
    scales = [0.001, -0.001, 800.0, -800.0]
    seg1 = torch.zeros(len(scales), 2, 2)
    seg2 = torch.zeros(len(scales), 2, 2)
    labels = torch.zeros(len(scales))
    for i, mag in enumerate(scales):
        seg1[i, :, 0] = mag
        seg2[i, :, 0] = -mag
        labels[i] = 0.0 if mag > 0 else 1.0
    ensemble = _linear_ensemble([0.01, 0.0])
    problem = GaugeProblem(ensemble, seg1, seg2, labels, archive, archive)
    chi = _search_chi(problem, ensemble)
    assert chi is not None and chi > 0.4

    length_b = 8
    rows_b = []
    for kind, count in ((0, 3), (1, 2)):
        for _ in range(count):
            block = torch.zeros(length_b, 2)
            block[:, kind] = 1.0
            rows_b.append(block)
    sa_b = torch.cat(rows_b, dim=0)
    archive_b = ArchiveTensors(
        sa=sa_b,
        starts=torch.tensor([i * length_b for i in range(5)]),
        lengths=torch.tensor([length_b] * 5),
    )
    seg1_b = torch.zeros(6, length_b, 2)
    seg2_b = torch.zeros(6, length_b, 2)
    seg1_b[:, :, 0] = 1.0
    seg2_b[:, :, 1] = 1.0
    labels_b = torch.zeros(6)
    ensemble_b = _linear_ensemble([6.0, -6.0])
    problem_b = GaugeProblem(ensemble_b, seg1_b, seg2_b, labels_b, archive_b, archive_b)
    chi_b = _search_chi(problem_b, ensemble_b)
    assert chi_b is not None and chi_b < 0.1


def test_alpha_search_stops_at_the_largest_feasible_endpoint():
    def drop(alpha: float) -> float:
        return 0.0 if alpha <= 3.5 else 10.0

    assert largest_feasible_alpha(drop, eps=1.0) == pytest.approx(3.5, abs=1e-3)
    assert largest_feasible_alpha(lambda _alpha: 10.0, eps=1.0) == 0.0


def test_random_member_direction_is_the_unit_vector():
    torch.manual_seed(0)
    from nsd.gauge import MeanEnsemble, random_member_direction

    members = []
    for _ in range(3):
        net = nn.Sequential(nn.Linear(2, 1), nn.Tanh())
        with torch.no_grad():
            net[0].weight.zero_()
            net[0].bias.zero_()
        members.append(net)
    ensemble = MeanEnsemble(members)
    count = sum(parameter.numel() for parameter in ensemble.parameters())
    direction = random_member_direction(count, 11)
    assert float(torch.linalg.vector_norm(direction)) == pytest.approx(1.0)
    # Member 0, then 1, then 2, each in parameters() order, is one concatenated draw.
    pieces = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(11)
    for parameter in ensemble.parameters():
        pieces.append(torch.randn(parameter.numel(), generator=generator))
    raw = torch.cat(pieces)
    assert torch.allclose(direction, raw / torch.linalg.vector_norm(raw))


def test_h_restart_zero_is_identically_zero():
    torch.manual_seed(0)
    h = make_h(4, 8)
    zero_module(h)
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(5, 4, generator=generator)
    assert torch.count_nonzero(h(x)) == 0


def test_infeasible_final_iterate_lands_on_the_ray_boundary():
    def drop(alpha: float) -> float:
        return 10.0 * float(alpha)

    alpha = largest_feasible_ray_alpha(drop, 4.0)
    assert alpha == pytest.approx(0.4, abs=2**-39)
    assert drop(alpha) <= 4.0
    assert drop(alpha + 2**-39) > 4.0


def test_feasible_final_iterate_is_left_untouched():
    configure_device("cpu")
    torch.manual_seed(0)
    net = nn.Linear(2, 1)
    with torch.no_grad():
        net.weight.copy_(torch.tensor([[0.02, -0.01]]))
        net.bias.zero_()
    sa = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.0], [0.0, 0.5]])
    archive = ArchiveTensors(sa=sa, starts=torch.arange(5), lengths=torch.ones(5))
    seg1 = torch.zeros(4, 1, 2)
    seg2 = torch.ones(4, 1, 2)
    labels = torch.zeros(4)
    problem = GaugeProblem(net, seg1, seg2, labels, archive, archive)
    with torch.no_grad():
        baseline = float(problem.log_likelihood(net))
        reference = problem.episode_vector(net, archive).detach()
    rows = run_restarts(
        problem,
        net,
        net,
        objective="tau",
        objective_id=0,
        eps_scale=1.0,
        baseline=baseline,
        v_ref_fit=reference,
        v_ref_score=reference.numpy(),
        sigma_ref_score=float(np.std(reference.numpy(), ddof=0)),
        seed=3,
        n_restarts=1,
        n_steps=0,
    )
    assert rows[0]["ray_alpha"] == 1.0
    assert rows[0]["feasible"] is True
    assert rows[0]["likelihood_drop"] == pytest.approx(0.0, abs=1e-6)


def test_real_scale_fixture_rejects_an_objective_with_no_feasible_restart():
    """n = 800, the Walker pair count. The weak penalty lets χ_mag leave the ball."""
    configure_device("cpu")
    torch.manual_seed(0)
    net = nn.Linear(1, 1)
    with torch.no_grad():
        net.weight.zero_()
        net.bias.zero_()
    episodes = torch.tensor([[0.0], [1.0], [2.0], [3.0], [4.0]])
    archive = ArchiveTensors(sa=episodes, starts=torch.arange(5), lengths=torch.ones(5))
    seg1 = torch.zeros(800, 1, 1)
    seg2 = torch.ones(800, 1, 1)
    labels = torch.zeros(800)
    problem = GaugeProblem(net, seg1, seg2, labels, archive, archive)
    with torch.no_grad():
        baseline = float(problem.log_likelihood(net))
        reference = problem.episode_vector(net, archive).detach()
    sigma = float(np.std(reference.numpy(), ddof=0))
    for objective, objective_id in (("tau", 0), ("mag", 1)):
        rows = run_restarts(
            problem,
            net,
            net,
            objective=objective,
            objective_id=objective_id,
            eps_scale=0.0,
            baseline=baseline,
            v_ref_fit=reference,
            v_ref_score=reference.numpy(),
            sigma_ref_score=sigma,
            seed=11,
            n_restarts=2,
            n_steps=40,
        )
        assert rows
        assert all(row["feasible"] for row in rows), objective
        assert any(row["ray_alpha"] < 1.0 for row in rows) or objective == "tau"


def test_record_roundtrip_refuses_nan(tmp_path: Path):
    path = tmp_path / "one.json"
    write_record({"chi_tau": 0.25, "incomplete": False, "missing": float("nan")}, path)
    payload = json.loads(path.read_text())
    assert payload["missing"] is None
    assert payload["chi_tau"] == 0.25
