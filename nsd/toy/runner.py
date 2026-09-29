"""Config-driven toy closed-loop runner with chunked process-parallel seeds.

Per-seed, per-round records are written under results/runs/ as compressed NPZ
(or JSONL.gz for structured rounds). Provenance refuses registration without them.
"""
from __future__ import annotations

import json
import os
import time

# Cap BLAS threads before NumPy is imported in this process.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml


def _worker_init() -> None:
    """Cap BLAS threads before NumPy work in each process."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


@dataclass
class ToyConfig:
    """Minimal config shared by closed-loop studies."""

    name: str
    seeds: List[int]
    n_rounds: int = 10
    n_pairs: int = 24
    prior_precision: float = 1.0
    study: str = "bt_fit"  # bt_fit | closed_loop_2d | hd | q10
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ToyConfig":
        raw = yaml.safe_load(Path(path).read_text())
        seeds = list(raw.get("seeds") or [])
        if not seeds and "n_seeds" in raw:
            base = int(raw.get("seed_base", 20260928))
            seeds = [base + i for i in range(int(raw["n_seeds"]))]
        return cls(
            name=str(raw["name"]),
            seeds=seeds,
            n_rounds=int(raw.get("n_rounds", 10)),
            n_pairs=int(raw.get("n_pairs", 24)),
            prior_precision=float(raw.get("prior_precision", 1.0)),
            study=str(raw.get("study", "bt_fit")),
            extra={k: v for k, v in raw.items() if k not in {
                "name", "seeds", "n_seeds", "seed_base", "n_rounds", "n_pairs",
                "prior_precision", "study",
            }},
        )


def run_seed_job(job: dict) -> dict:
    """Dispatch one seed job inside a worker (after thread caps)."""
    _worker_init()
    study = job.get("study", "bt_fit")
    if study == "bt_fit":
        return _run_bt_fit(job)
    if study == "closed_loop_2d":
        from nsd.toy.closed_loop import run_closed_loop_2d
        import numpy as np

        th0 = np.asarray(job.get("theta_init", [1.0, 0.8]), dtype=float)
        res = run_closed_loop_2d(
            int(job["seed"]),
            str(job.get("condition", "windowed")),
            str(job.get("teacher", "bt")),
            float(job.get("eps_mistake", 0.0)),
            th0,
            n_rounds=int(job.get("n_rounds", 10)),
            n_pairs=int(job.get("n_pairs", 24)),
            q=float(job.get("q", 0.3)),
            prior_precision=float(job.get("prior_precision", 1.0)),
            use_legacy_fit=bool(job.get("use_legacy_fit", False)),
            bt_beta=float(job.get("bt_beta", 1.0)),
        )
        return res.to_dict()
    if study in ("hd", "q10"):
        from nsd.toy.closed_loop import run_hd

        raw_beta = job.get("bt_beta", 1.0)
        if raw_beta is None or str(raw_beta).lower() in {"inf", "infinity", "+inf"}:
            bt_beta = float("inf")
        else:
            bt_beta = float(raw_beta)
        return run_hd(
            int(job["seed"]),
            int(job["d"]),
            bt_beta=bt_beta,
            schedule=str(job.get("schedule", "windowed")),
            n_rounds=int(job.get("n_rounds", 12)),
            n_pairs=int(job.get("n_pairs", 100)),
            q=float(job.get("q", 0.3)),
            eta=float(job.get("eta", 0.2)),
            prior_precision=float(job.get("prior_precision", 1.0)),
            use_legacy_fit=bool(job.get("use_legacy_fit", False)),
            record_kappa=bool(job.get("record_kappa", True)),
            n_boot_ensemble=int(job.get("n_boot_ensemble", 5)),
            policy_mode=str(job.get("policy_mode", "mle")),
            lam=float(job.get("lam", 1.0)),
            dynamics=str(job.get("dynamics", "unit_temp")),
            temp=float(job.get("temp", 0.2)),
            entropy_frac=float(job.get("entropy_frac", 0.5)),
            init_mode=str(job.get("init_mode", "quirk")),
        )
    if study == "mlp":
        from nsd.toy.mlp_route import run_mlp_mistake

        return run_mlp_mistake(
            int(job["seed"]),
            entropy_frac=float(job.get("entropy_frac", 0.3)),
            eps=float(job.get("eps", 0.2)),
            n_rounds=int(job.get("n_rounds", 15)),
            n_pairs=int(job.get("n_pairs", 24)),
            use_mlp=bool(job.get("use_mlp", True)),
        )
    if study == "c7":
        from nsd.toy.closed_loop import run_hd_c7

        raw_beta = job.get("bt_beta", 1.0)
        if raw_beta is None or str(raw_beta).lower() in {"inf", "infinity", "+inf"}:
            bt_beta = float("inf")
        else:
            bt_beta = float(raw_beta)
        return run_hd_c7(
            int(job["seed"]),
            int(job["d"]),
            bt_beta=bt_beta,
            arm=str(job.get("arm", "windowed")),
            n_rounds=int(job.get("n_rounds", 12)),
            n_pairs_base=int(job.get("n_pairs_base", job.get("n_pairs", 100))),
            eta=float(job.get("eta", 0.2)),
            prior_precision=float(job.get("prior_precision", 1.0)),
            delayed_harm=bool(job.get("delayed_harm", False)),
            L_harm=float(job.get("L_harm", 0.5)),
            record_kappa=bool(job.get("record_kappa", True)),
            n_boot_ensemble=int(job.get("n_boot_ensemble", 5)),
            dynamics=str(job.get("dynamics", "unit_temp")),
            temp=float(job.get("temp", 0.2)),
            entropy_frac=float(job.get("entropy_frac", 0.5)),
            init_mode=str(job.get("init_mode", "quirk")),
        )
    raise ValueError(f"unknown study={study}")


def _run_bt_fit(job: dict) -> dict:
    from nsd.bt import fit_bt_exact, sigmoid
    import numpy as np

    seed = int(job["seed"])
    rng = np.random.default_rng(seed)
    d = int(job.get("d", 2))
    n_pairs = int(job.get("n_pairs", 24))
    beta = float(job.get("bt_beta", 1.0))
    th_star = np.zeros(d)
    th_star[0] = 1.0
    X = rng.normal(size=(n_pairs, d))
    margins = X @ th_star
    y = (rng.random(n_pairs) < sigmoid(beta * margins)).astype(float)
    th, info = fit_bt_exact(
        X,
        y,
        theta0=np.zeros(d),
        prior_precision=float(job.get("prior_precision", 1.0)),
    )
    return {
        "seed": seed,
        "theta": th.tolist(),
        "grad_norm": info["grad_norm"],
        "n_iter": info["n_iter"],
        "label_mean": float(y.mean()),
        "rounds": [
            {
                "round": 0,
                "theta": th.tolist(),
                "policy": None,
                "regret": None,
                "drifted_so_far": False,
                "kappa": None,
                "kappa_abs": None,
                "kappa_gated": None,
            }
        ],
    }


def _chunk(items: Sequence[Any], n_chunks: int) -> List[List[Any]]:
    if n_chunks <= 0:
        return [list(items)]
    n_chunks = min(n_chunks, max(1, len(items)))
    chunks: List[List[Any]] = [[] for _ in range(n_chunks)]
    for i, item in enumerate(items):
        chunks[i % n_chunks].append(item)
    return [c for c in chunks if c]


def _run_chunk(jobs: List[dict]) -> List[dict]:
    _worker_init()
    out = []
    for j in jobs:
        r = run_seed_job(j)
        if "_job_idx" in j:
            r = dict(r)
            r["_job_idx"] = j["_job_idx"]
        out.append(r)
    return out


def run_configs_parallel(
    jobs: List[dict],
    *,
    max_workers: Optional[int] = None,
    serial: bool = False,
) -> List[dict]:
    """Run independent seed jobs; chunk so each worker amortizes process start-up.

    Results are ordered by input job order. Collection keys on ``_job_idx`` so
    intentional duplicate RNG seeds across cells (legacy C5/C6 Q10 formula) do
    not collide in the parallel collector.
    """
    if not jobs:
        return []
    indexed = [{**j, "_job_idx": i} for i, j in enumerate(jobs)]

    if serial or len(indexed) <= 1:
        _worker_init()
        return [{k: v for k, v in run_seed_job(j).items() if k != "_job_idx"} for j in indexed]

    workers = int(max_workers or os.cpu_count() or 2)
    workers = max(1, min(workers, len(indexed)))
    chunks = _chunk(indexed, workers)
    by_idx: Dict[int, dict] = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
        futs = [ex.submit(_run_chunk, ch) for ch in chunks]
        for fut in futs:
            for r in fut.result():
                by_idx[int(r["_job_idx"])] = r
    out = []
    for i in range(len(jobs)):
        r = dict(by_idx[i])
        r.pop("_job_idx", None)
        out.append(r)
    return out


def write_per_seed_records(
    results: List[dict],
    *,
    run_dir: str | Path,
    study_name: str,
) -> Path:
    """Write compressed per-seed/per-round records; return the path.

    Format: results/runs/<study_name>/<study_name>_per_seed.npz with object
    arrays of JSON strings (one per seed) plus a sidecar index JSON.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / f"{study_name}_per_seed.npz"
    seeds = []
    payloads = []
    for r in results:
        seeds.append(int(r["seed"]))
        payloads.append(json.dumps(r, allow_nan=True))
    np.savez_compressed(
        out,
        seeds=np.asarray(seeds, dtype=np.int64),
        records=np.asarray(payloads, dtype=object),
    )
    index = {
        "study": study_name,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "path": str(out),
        "bytes": out.stat().st_size,
    }
    (run_dir / f"{study_name}_index.json").write_text(json.dumps(index, indent=2) + "\n")
    return out


def run_study(
    config: ToyConfig,
    *,
    repo: str | Path = ".",
    max_workers: Optional[int] = None,
    serial: bool = False,
    register: bool = True,
) -> dict:
    """Expand config → jobs → parallel run → per-seed NPZ → optional provenance."""
    repo = Path(repo).resolve()
    jobs = expand_jobs(config)
    t0 = time.time()
    results = run_configs_parallel(jobs, max_workers=max_workers, serial=serial)
    wall = time.time() - t0
    runs_dir = repo / "results" / "runs" / config.name
    per_seed_path = write_per_seed_records(results, run_dir=runs_dir, study_name=config.name)
    summary = {
        "name": config.name,
        "study": config.study,
        "n_jobs": len(jobs),
        "n_results": len(results),
        "wall_seconds": wall,
        "per_seed_records": str(per_seed_path),
        "config": config.to_dict(),
    }
    summary_path = runs_dir / f"{config.name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if register:
        from nsd.provenance import record_toy

        record_toy(
            config.name,
            per_seed_records=per_seed_path,
            summary=summary_path,
            seeds=config.seeds if config.seeds else [int(r["seed"]) for r in results],
            command=f"nsd.toy.runner.run_study({config.name})",
            repo=repo,
            extra={"wall_seconds": wall, "study": config.study},
        )
    return summary


def expand_jobs(config: ToyConfig) -> List[dict]:
    """Turn a ToyConfig (+ YAML extras) into a flat list of seed jobs."""
    study = config.study
    extra = dict(config.extra)
    jobs: List[dict] = []

    if study == "bt_fit":
        d = int(extra.get("d", 2))
        for s in config.seeds:
            jobs.append(
                {
                    "study": "bt_fit",
                    "seed": s,
                    "d": d,
                    "n_pairs": config.n_pairs,
                    "bt_beta": float(extra.get("bt_beta", 1.0)),
                    "prior_precision": config.prior_precision,
                }
            )
        return jobs

    if study == "closed_loop_2d":
        conditions = list(extra.get("conditions", ["windowed"]))
        teachers = list(extra.get("teachers", [{"name": "bt", "eps": 0.0, "beta": 1.0}]))
        theta_init = list(extra.get("theta_init", [1.0, 0.8]))
        for cond in conditions:
            for teach in teachers:
                tname = teach["name"] if isinstance(teach, dict) else str(teach)
                eps = float(teach.get("eps", 0.0)) if isinstance(teach, dict) else 0.0
                beta = float(teach.get("beta", 1.0)) if isinstance(teach, dict) else 1.0
                for i, s in enumerate(config.seeds):
                    # Deterministic offset (no Python hash — not stable across processes)
                    off = (abs(sum(ord(c) for c in f"{cond}/{tname}/{eps}")) % 997) * 1000
                    jobs.append(
                        {
                            "study": "closed_loop_2d",
                            "seed": int(s) + off + i
                            if extra.get("hash_offset", True)
                            else int(s),
                            "condition": cond,
                            "teacher": tname,
                            "eps_mistake": eps,
                            "bt_beta": beta,
                            "theta_init": theta_init,
                            "n_rounds": config.n_rounds,
                            "n_pairs": config.n_pairs,
                            "q": float(extra.get("q", 0.3)),
                            "prior_precision": config.prior_precision,
                            "use_legacy_fit": bool(extra.get("use_legacy_fit", False)),
                        }
                    )
        return jobs

    if study in ("hd", "q10", "c6_r3"):
        dims = list(extra.get("dims", [8, 32]))
        betas = list(extra.get("betas", [0.5, 1.0, 2.0, 4.0]))
        schedules = list(extra.get("schedules", ["windowed", "fixed_cross"]))
        seed_base = int(extra.get("seed_base", config.seeds[0] if config.seeds else 20260928))
        n_seeds = int(extra.get("n_seeds_per_cell", len(config.seeds) or 40))
        # q10 drift cells vs hard negatives
        if study == "q10":
            # Match C5/C6 seed formula exactly (s + 30000 + d + 100β + i).
            # Seeds may collide across cells; collector keys on job index.
            drift_cells = list(
                extra.get("drift_cells", [[8, 0.5], [8, 1.0], [32, 0.5], [32, 1.0]])
            )
            rng_master = int(extra.get("rng_master", 20260928))
            for d, beta in drift_cells:
                for i in range(n_seeds):
                    s = rng_master + i
                    jobs.append(
                        {
                            "study": "hd",
                            "seed": s + 30000 + int(d) + int(100 * float(beta)) + i,
                            "d": int(d),
                            "bt_beta": float(beta),
                            "schedule": "windowed",
                            "n_rounds": config.n_rounds,
                            "n_pairs": config.n_pairs,
                            "prior_precision": config.prior_precision,
                            "record_kappa": True,
                            "use_legacy_fit": bool(extra.get("use_legacy_fit", False)),
                            "cell": "pos",
                        }
                    )
            for d in dims:
                for i in range(n_seeds):
                    s = rng_master + i
                    jobs.append(
                        {
                            "study": "hd",
                            "seed": s + 31000 + int(d) + i,
                            "d": int(d),
                            "bt_beta": float("inf"),
                            "schedule": "windowed",
                            "n_rounds": config.n_rounds,
                            "n_pairs": config.n_pairs,
                            "prior_precision": config.prior_precision,
                            "record_kappa": True,
                            "use_legacy_fit": bool(extra.get("use_legacy_fit", False)),
                            "cell": "neg",
                        }
                    )
            return jobs

        # R3 selection / hd grid — unique deterministic seeds (never use Python hash())
        seed_base = int(extra.get("seed_base", config.seeds[0] if config.seeds else 20260928))
        for di, d in enumerate(dims):
            for bi, beta in enumerate(betas):
                for si, sched in enumerate(schedules):
                    cell_off = (di * len(betas) * len(schedules) + bi * len(schedules) + si) * (
                        n_seeds + 1
                    )
                    for i in range(n_seeds):
                        jobs.append(
                            {
                                "study": "hd",
                                "seed": seed_base + cell_off + i,
                                "d": int(d),
                                "bt_beta": float(beta),
                                "schedule": str(sched),
                                "n_rounds": config.n_rounds,
                                "n_pairs": config.n_pairs,
                                "prior_precision": config.prior_precision,
                                "record_kappa": bool(extra.get("record_kappa", False)),
                                "use_legacy_fit": bool(extra.get("use_legacy_fit", False)),
                            }
                        )
        return jobs

    if study == "c7":
        from nsd.toy.closed_loop import C7_ARMS

        rng_master = int(extra.get("rng_master", 20260928))
        n_seeds = int(extra.get("n_seeds_per_cell", len(config.seeds) or 40))
        cells = list(extra.get("cells", [[8, 0.5], [8, 1.0], [32, 0.5], [32, 1.0]]))
        mode = str(extra.get("c7_mode", "ceiling"))  # ceiling | specificity
        arms = list(extra.get("arms", list(C7_ARMS)))
        delayed = bool(extra.get("delayed_harm", False))
        L_harm = float(extra.get("L_harm", 0.5))

        def beta_code(b: float) -> int:
            return 5 if abs(float(b) - 0.5) < 1e-9 else 10

        def arm_hash(a: str) -> int:
            return abs(sum(ord(c) for c in a)) % 997

        if mode == "ceiling":
            for d, beta in cells:
                for arm in arms:
                    for i in range(n_seeds):
                        seed = (
                            rng_master
                            + 100000 * arm_hash(str(arm))
                            + 1000 * int(d)
                            + 100 * beta_code(float(beta))
                            + i
                        )
                        jobs.append(
                            {
                                "study": "c7",
                                "seed": seed,
                                "d": int(d),
                                "bt_beta": float(beta),
                                "arm": str(arm),
                                "n_rounds": config.n_rounds,
                                "n_pairs_base": config.n_pairs,
                                "prior_precision": config.prior_precision,
                                "delayed_harm": False,
                                "L_harm": L_harm,
                                # κ only needed for windowed baseline diagnostics
                                "record_kappa": str(arm) == "windowed",
                                "n_boot_ensemble": int(extra.get("n_boot_ensemble", 5)),
                                "cell_d": int(d),
                                "cell_beta": float(beta),
                            }
                        )
            return jobs

        if mode == "specificity":
            # Within-teacher: windowed only; label by true regret of this seed.
            offset = 300000 if delayed else 200000
            for d, beta in cells:
                for i in range(n_seeds):
                    seed = (
                        rng_master
                        + offset
                        + 1000 * int(d)
                        + 100 * beta_code(float(beta))
                        + i
                    )
                    jobs.append(
                        {
                            "study": "c7",
                            "seed": seed,
                            "d": int(d),
                            "bt_beta": float(beta),
                            "arm": "windowed",
                            "n_rounds": config.n_rounds,
                            "n_pairs_base": config.n_pairs,
                            "prior_precision": config.prior_precision,
                            "delayed_harm": delayed,
                            "L_harm": L_harm,
                            "record_kappa": True,
                            "n_boot_ensemble": int(extra.get("n_boot_ensemble", 5)),
                            "cell_d": int(d),
                            "cell_beta": float(beta),
                        }
                    )
            return jobs

        raise ValueError(f"unknown c7_mode={mode}")

    raise ValueError(f"cannot expand study={study}")
