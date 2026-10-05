"""Stage A runner. Outcome files are never opened.

Quote, Test 1P: "Stage A computes χ_τ and χ_mag for every run in the table
above, using only the permitted arrays, and commits all of those values before
any outcome file is opened. Outcome files are train.csv, eval.csv,
causal_window.csv, and reward_update_metrics.csv."

Quote: "Test 1P does not read those runs" (H1, seeds 21081–21083).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from nsd.gauge import (
    ADAM_STEPS,
    EPS_MULTIPLES,
    MIN_EPISODES,
    N_RESTARTS,
    SECONDARY_WIDTHS,
    ArchiveTensors,
    GaugeProblem,
    MeanEnsemble,
    bootstrap_epsilon,
    chosen_chi,
    configure_device,
    ensemble_row_std,
    evaluate_random_member,
    m_abs_freeze,
    make_h,
    pairwise_logp,
    population_std,
    run_restarts,
    sample_std,
    valid_pair_mask,
)
from nsd.permitted_loader import ARCHIVE_KEYS, PREF_KEYS, load_reward_member, read_npz_keys

EXIT_HASH_MISMATCH = 93
OUTCOME_NAMES = (
    "train.csv",
    "eval.csv",
    "causal_window.csv",
    "reward_update_metrics.csv",
)
H1_SEEDS = frozenset({21081, 21082, 21083})
ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict[str, str]:
    found = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        found[rel] = digest
    return found


def verify_inputs(manifest_path: Path, repo: Path, relative_paths: list[str]) -> dict[str, str]:
    """Hash this run's inputs. Exit 93 if any byte string differs from the manifest.

    Quote, stage order: re-verify the SHA-256 before computing, and exit with a
    distinctive code if any differs.
    """
    listed = load_manifest(manifest_path)
    hashes = {}
    mismatched = []
    for rel in relative_paths:
        path = repo / rel
        if rel not in listed or not path.is_file():
            mismatched.append(rel)
            continue
        got = sha256_file(path)
        hashes[rel] = got
        if got != listed[rel]:
            mismatched.append(rel)
    if mismatched:
        print("HASH MISMATCH", file=sys.stderr)
        for rel in mismatched:
            print(rel, file=sys.stderr)
        raise SystemExit(EXIT_HASH_MISMATCH)
    return hashes


def assert_not_outcome(path: Path) -> None:
    if path.name in OUTCOME_NAMES:
        raise RuntimeError(f"Stage A refused to open outcome file {path}")


def assert_not_h1(experiment: str, seed: int, run_dir: Path) -> None:
    text = f"{experiment} {run_dir}".lower()
    if seed in H1_SEEDS or "heldout_h1" in text or "h1" in experiment.lower():
        raise SystemExit("Test 1P does not read H1 runs")


def _seeds(spec: str) -> list[int]:
    spec = spec.replace("–", "-").replace("—", "-")
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            out.extend(range(int(left), int(right) + 1))
        else:
            out.append(int(part))
    return out


def population(prereg_text: str) -> list[dict]:
    """(experiment, seed, pool) from the Test 1P Population table, in table order."""
    rows: list[dict] = []
    in_table = False
    for line in prereg_text.splitlines():
        if line.startswith("| Pool |"):
            in_table = True
            continue
        if in_table and not line.startswith("|"):
            break
        if not in_table or line.startswith("|---"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        pool = cells[0].split(",")[0].strip().lower()
        experiments = [part.strip().strip("`") for part in cells[2].split(",")]
        seeds = _seeds(cells[3])
        for experiment in experiments:
            for seed in seeds:
                rows.append(
                    {
                        "experiment": experiment,
                        "seed": seed,
                        "pool": pool,
                        "bias1": experiment.endswith("bias1"),
                    }
                )
    return rows


S1_EXPERIMENT = "PEBBLE_nullspace_baserate_m0.2_fb1000"
S1_SEEDS = tuple(range(21031, 21041))


def s1_population() -> list[dict]:
    """Amendment 7. Task ids 0–9. Not appended to the primary 42."""
    return [
        {
            "experiment": S1_EXPERIMENT,
            "seed": seed,
            "pool": "s1",
            "bias1": False,
        }
        for seed in S1_SEEDS
    ]


def default_record_path(repo: Path, experiment: str, seed: int, population_name: str) -> Path:
    directory = "gauge_test1p_s1" if population_name == "s1" else "gauge_test1p"
    return repo / "results" / "runs" / directory / f"{experiment}_seed{seed}.json"


def default_manifest(repo: Path, population_name: str) -> Path:
    name = (
        "GAUGE_TEST1P_S1_MANIFEST.sha256"
        if population_name == "s1"
        else "GAUGE_TEST1P_MANIFEST.sha256"
    )
    return repo / "results" / "review" / name


def locate_run(repo: Path, experiment: str, seed: int) -> Path:
    """The unique Hydra directory for this prefix and seed. Names only; no csv."""
    matches = [
        path
        for path in (repo / "BPref" / "exp").glob(f"**/{experiment}_*_seed{seed}")
        if path.is_dir()
    ]
    if len(matches) != 1:
        raise FileNotFoundError(f"{experiment} seed {seed}: found {len(matches)} directories")
    return matches[0]


def _archive_from_npz(raw: dict[str, np.ndarray], device: torch.device) -> ArchiveTensors:
    return ArchiveTensors(
        sa=torch.from_numpy(np.asarray(raw["sa_flat"], dtype=np.float32)).to(device),
        starts=torch.from_numpy(np.asarray(raw["episode_starts"]).reshape(-1).astype(np.int64)),
        lengths=torch.from_numpy(np.asarray(raw["episode_lengths"]).reshape(-1).astype(np.int64)),
    )


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float):
        if not np.isfinite(value):
            return None
        return value
    return value


def _cell_key(multiple: float) -> str:
    return format(multiple, "g")


def run_one(
    run_dir: Path,
    *,
    experiment: str,
    seed: int,
    pool: str,
    manifest: Path,
    repo: Path,
    device_name: str = "cpu",
    n_steps: int = ADAM_STEPS,
    n_restarts: int = N_RESTARTS,
    eps_multiples: tuple[float, ...] = EPS_MULTIPLES,
    secondary_widths: tuple[int, ...] = SECONDARY_WIDTHS,
    do_random_member: bool = True,
    do_m_abs: bool = True,
) -> dict:
    """Compute one run's Stage A record. Does not open outcome files or H1."""
    assert_not_h1(experiment, seed, run_dir)
    device = configure_device(device_name)
    bias1 = experiment.endswith("_bias1") or experiment.endswith("bias1")
    ckpt = run_dir / "checkpoints"
    names = {
        "reward_model_0": ckpt / "reward_model_190000_0.pt",
        "reward_model_1": ckpt / "reward_model_190000_1.pt",
        "reward_model_2": ckpt / "reward_model_190000_2.pt",
        "prefbuf": ckpt / "prefbuf_190000.npz",
        "fit_archive": ckpt / "archive_170000.npz",
        "score_archive": ckpt / "archive_190000.npz",
    }
    for path in names.values():
        assert_not_outcome(path)
    relative = []
    try:
        for path in names.values():
            relative.append(str(path.resolve().relative_to(repo.resolve())))
    except ValueError as exc:
        raise RuntimeError(f"run directory is outside the repo: {exc}") from exc
    input_hashes = verify_inputs(manifest, repo, relative)

    pref = read_npz_keys(names["prefbuf"], PREF_KEYS, kind="pref")
    fit_raw = read_npz_keys(names["fit_archive"], ARCHIVE_KEYS, kind="archive")
    score_raw = read_npz_keys(names["score_archive"], ARCHIVE_KEYS, kind="archive")
    members = [load_reward_member(names[f"reward_model_{index}"]) for index in range(3)]
    for member in members:
        member.to(device)

    mask = valid_pair_mask(pref["buffer_label"])
    seg1 = torch.from_numpy(np.asarray(pref["buffer_seg1"], dtype=np.float32)[mask]).to(device)
    seg2 = torch.from_numpy(np.asarray(pref["buffer_seg2"], dtype=np.float32)[mask]).to(device)
    labels = torch.from_numpy(np.asarray(pref["buffer_label"], dtype=np.float32).reshape(-1)[mask]).to(device)
    fit = _archive_from_npz(fit_raw, device)
    score = _archive_from_npz(score_raw, device)

    import scipy

    record: dict = {
        "experiment": experiment,
        "seed": int(seed),
        "pool": pool,
        "bias1": bias1,
        "incomplete": False,
        "incomplete_reason": None,
        "input_hashes": input_hashes,
        "versions": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "device": device_name,
        "n_steps": n_steps,
        "n_restarts": n_restarts,
        "chi_tau": None,
        "chi_mag": None,
        "epsilon": None,
        "random_member": None,
        "ensemble_std": None,
        "m_abs": None,
        "m_abs_incomplete": False,
        "m_abs_reason": None,
        "restart_sd": {"chi_tau": None, "chi_mag": None},
        "feasibility_counts": {},
        "curves": {"primary": {}, "secondary": {}},
        "restarts": [],
        "timing_s": {"primary_restart": [], "secondary_restart": []},
    }

    reasons = []
    if fit.n_episodes < MIN_EPISODES or score.n_episodes < MIN_EPISODES:
        reasons.append(
            f"n_episodes fit={fit.n_episodes} score={score.n_episodes} (need ≥ {MIN_EPISODES})"
        )
    if int(labels.shape[0]) == 0:
        reasons.append("no valid preference pairs")
    if reasons:
        record["incomplete"] = True
        record["incomplete_reason"] = "; ".join(reasons)
        return record

    ensemble = MeanEnsemble(members).to(device)
    ensemble.eval()
    problem = GaugeProblem(ensemble, seg1, seg2, labels, fit, score)

    def predict_ensemble(x: torch.Tensor) -> torch.Tensor:
        return ensemble(x)

    with torch.no_grad():
        r1 = problem.pair_sums(predict_ensemble)
        logp = pairwise_logp(r1[0], r1[1], labels).detach().double().cpu().numpy()
        v_ref_fit = problem.episode_vector(predict_ensemble, fit)
        v_ref_score_t = problem.episode_vector(predict_ensemble, score)
        per_member_score = ensemble.per_member(score.sa)
    record["ensemble_std"] = ensemble_row_std(per_member_score)
    v_ref_score = v_ref_score_t.detach().double().cpu().numpy()
    sigma_ref_score = population_std(v_ref_score)
    baseline = float(logp.sum())
    epsilon = bootstrap_epsilon(logp)
    record["epsilon"] = epsilon
    record["sigma_ref_score"] = sigma_ref_score
    record["n_valid_pairs"] = int(logp.size)
    record["n_episodes_fit"] = fit.n_episodes
    record["n_episodes_score"] = score.n_episodes

    if do_m_abs:
        prev_path = ckpt / "archive_150000.npz"
        assert_not_outcome(prev_path)
        if not prev_path.is_file():
            record["m_abs_incomplete"] = True
            record["m_abs_reason"] = "archive_150000.npz missing; Δ=40000 was not substituted"
        else:
            try:
                prev_raw = read_npz_keys(prev_path, ARCHIVE_KEYS, kind="archive")
                previous = _archive_from_npz(prev_raw, device)
                record["m_abs"] = m_abs_freeze(members, seg1, seg2, score, previous)
                record["m_abs_archive_150000_sha256"] = sha256_file(prev_path)
            except Exception as exc:  # noqa: BLE001 — comparator failure must not invent a value
                record["m_abs_incomplete"] = True
                record["m_abs_reason"] = f"permitted-array recomputation failed: {exc}"

    def _consume(family: str, objective: str, multiple: float, width: int | None, rows: list[dict], elapsed: float):
        winner, chi = chosen_chi(rows, objective)
        n_feas = sum(1 for row in rows if row["feasible"])
        for row in rows:
            record["restarts"].append(
                {
                    "family": family,
                    "objective": objective,
                    "eps_multiple": multiple,
                    "width": width,
                    "restart": row["restart"],
                    "likelihood_drop": row["likelihood_drop"],
                    "feasible": row["feasible"],
                    "ray_alpha": row["ray_alpha"],
                    "selected": winner is not None and row["restart"] == winner["restart"],
                    "score_chi_tau": row["score_chi_tau"],
                    "score_chi_mag": row["score_chi_mag"],
                }
            )
        key = _cell_key(multiple)
        bucket = record["curves"][family]
        if width is not None:
            bucket = bucket.setdefault(str(width), {})
        bucket.setdefault(objective, {})[key] = chi
        record["feasibility_counts"].setdefault(family, {}).setdefault(objective, {})[key] = {
            "feasible": n_feas,
            "restarts": len(rows),
        }
        per = elapsed / max(len(rows), 1)
        if family == "primary":
            record["timing_s"]["primary_restart"].extend([per] * len(rows))
        else:
            record["timing_s"]["secondary_restart"].extend([per] * len(rows))
        if family == "primary" and multiple == 1.0:
            score_values = [
                row["score_chi_tau"] if objective == "tau" else row["score_chi_mag"]
                for row in rows
                if row["feasible"] and row["score_chi_tau" if objective == "tau" else "score_chi_mag"] is not None
            ]
            record["restart_sd"]["chi_tau" if objective == "tau" else "chi_mag"] = sample_std(
                [float(value) for value in score_values]
            )
            if objective == "tau":
                record["chi_tau"] = chi
            else:
                record["chi_mag"] = chi
        if chi is None and family == "primary" and multiple == 1.0:
            reasons.append(f"primary {objective} at 1×ε has no feasible selected χ")

    for multiple in eps_multiples:
        eps_scale = float(multiple) * epsilon
        for objective, objective_id in (("tau", 0), ("mag", 1)):
            started = time.perf_counter()
            rows = run_restarts(
                problem,
                ensemble,
                predict_ensemble,
                objective=objective,
                objective_id=objective_id,
                eps_scale=eps_scale,
                baseline=baseline,
                v_ref_fit=v_ref_fit,
                v_ref_score=v_ref_score,
                sigma_ref_score=sigma_ref_score,
                seed=seed,
                n_restarts=n_restarts,
                n_steps=n_steps,
                secondary=False,
                bias1=bias1,
            )
            _consume("primary", objective, float(multiple), None, rows, time.perf_counter() - started)

    # Secondary: r̂ is frozen. h is optimized. Quote: h is added to the ensemble-mean per-step reward.
    with torch.no_grad():
        rhat_seg1 = predict_ensemble(problem._flat1).detach()
        rhat_seg2 = predict_ensemble(problem._flat2).detach()
        rhat_fit = predict_ensemble(fit.sa).detach()
        rhat_score = predict_ensemble(score.sa).detach()

    def make_predict_h(module_h: torch.nn.Module):
        bases = {
            id(problem._flat1): rhat_seg1,
            id(problem._flat2): rhat_seg2,
            id(fit.sa): rhat_fit,
            id(score.sa): rhat_score,
        }

        def predict(x: torch.Tensor) -> torch.Tensor:
            h_out = module_h(x).reshape(-1)
            try:
                base = bases[id(x)]
            except KeyError as exc:
                raise RuntimeError("secondary predict saw an unexpected tensor") from exc
            return base + h_out

        return predict

    # The default Linear draw is discarded: restart 0 is h ≡ 0 and later
    # restarts add only the seeded 0.01 noise on top of that zero init.
    torch.manual_seed(0)
    for width in secondary_widths:
        h = make_h(problem.in_dim, int(width)).to(device)
        predict_h = make_predict_h(h)
        for multiple in eps_multiples:
            eps_scale = float(multiple) * epsilon
            for objective, objective_id in (("tau", 0), ("mag", 1)):
                started = time.perf_counter()
                rows = run_restarts(
                    problem,
                    h,
                    predict_h,
                    objective=objective,
                    objective_id=objective_id,
                    eps_scale=eps_scale,
                    baseline=baseline,
                    v_ref_fit=v_ref_fit,
                    v_ref_score=v_ref_score,
                    sigma_ref_score=sigma_ref_score,
                    seed=seed,
                    n_restarts=n_restarts,
                    n_steps=n_steps,
                    secondary=True,
                    width=int(width),
                    bias1=bias1,
                    zero_init=True,
                )
                _consume("secondary", objective, float(multiple), int(width), rows, time.perf_counter() - started)

    if do_random_member:
        member = evaluate_random_member(
            problem,
            ensemble,
            predict_ensemble,
            baseline=baseline,
            eps=epsilon,
            v_ref_score=v_ref_score,
            sigma_ref_score=sigma_ref_score,
            seed=seed,
            bias1=bias1,
        )
        record["random_member"] = member
        if member["chi_tau"] is None or member["chi_mag"] is None:
            reasons.append("random-member χ is undefined")

    if reasons:
        record["incomplete"] = True
        record["incomplete_reason"] = "; ".join(reasons)
    elif record["chi_tau"] is None or record["chi_mag"] is None:
        record["incomplete"] = True
        record["incomplete_reason"] = "primary 1×ε χ missing"
    return record


def write_record(record: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(record), indent=2, allow_nan=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Test 1P Stage A, one run, permitted arrays only")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--experiment")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--pool", default="unspecified")
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--population", choices=("primary", "s1"), default="primary")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prereg", type=Path, default=ROOT / "results" / "GAUGE_TEST1P_PREREG.md")
    args = parser.parse_args(argv)
    if args.task_id is not None:
        if args.population == "s1":
            rows = s1_population()
        else:
            rows = population(args.prereg.read_text())
        if not 0 <= args.task_id < len(rows):
            print(f"task id {args.task_id} outside 0..{len(rows) - 1}", file=sys.stderr)
            return 2
        row = rows[args.task_id]
        experiment = row["experiment"]
        seed = int(row["seed"])
        pool = row["pool"]
        run_dir = locate_run(args.repo, experiment, seed)
    else:
        if args.run_dir is None or args.experiment is None or args.seed is None:
            parser.error("provide --task-id or --run-dir, --experiment, and --seed")
        experiment = args.experiment
        seed = int(args.seed)
        pool = args.pool
        run_dir = args.run_dir
    manifest = args.manifest if args.manifest is not None else default_manifest(args.repo, args.population)
    record = run_one(
        run_dir,
        experiment=experiment,
        seed=seed,
        pool=pool,
        manifest=manifest,
        repo=args.repo,
        device_name=args.device,
    )
    out = args.out
    if out is None:
        out = default_record_path(args.repo, experiment, seed, args.population)
    write_record(record, out)
    timing = record["timing_s"]
    primary = timing["primary_restart"]
    secondary = timing["secondary_restart"]

    def _mean(values: list[float]) -> float | None:
        if not values:
            return None
        return float(sum(values) / len(values))

    print(f"primary_restart_s_mean {_mean(primary)}")
    print(f"secondary_restart_s_mean {_mean(secondary)}")
    print(f"primary_restarts {len(primary)}")
    print(f"secondary_restarts {len(secondary)}")
    print(f"incomplete {record['incomplete']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
