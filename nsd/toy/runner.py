"""Config-driven toy closed-loop runner with process-parallel seeds."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


def _worker_init() -> None:
    """Cap BLAS threads before NumPy work in each process."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


@dataclass
class ToyConfig:
    """Minimal config shared by closed-loop studies."""

    name: str
    seeds: List[int]
    n_rounds: int = 10
    n_pairs: int = 24
    prior_precision: float = 1.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def run_seed_job(job: dict) -> dict:
    """Import-heavy work happens inside the worker after thread caps."""
    _worker_init()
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
    }


def run_configs_parallel(
    jobs: List[dict],
    *,
    max_workers: Optional[int] = None,
    serial: bool = False,
) -> List[dict]:
    """Run independent seed jobs; serial=True for bit-identical baseline."""
    if serial or max_workers == 1 or len(jobs) <= 1:
        _worker_init()
        return [run_seed_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=max_workers, initializer=_worker_init) as ex:
        futs = {ex.submit(run_seed_job, j): j["seed"] for j in jobs}
        by_seed = {}
        for fut in as_completed(futs):
            r = fut.result()
            by_seed[r["seed"]] = r
        return [by_seed[j["seed"]] for j in jobs]
