"""CLI for one Test 1P population row.

    python -m replica_test1p.run --task-id N --device cuda --manifest PATH --repo PATH
    python -m replica_test1p.run --task-id N --population s1 --device cpu --manifest PATH --repo PATH
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import torch

from replica_test1p.compute import compute_gauge
from replica_test1p.loader import load_allowed_npz
from replica_test1p.population import task_by_id
from replica_test1p.spec import INPUT_FILENAMES
from replica_test1p.verify import VerifyError, hash_inputs, parse_manifest, resolve_inputs

EXIT_USAGE = 2
EXIT_HASH = 93


def _device(name: str) -> torch.device | None:
    if name == "mps":
        print("refusing device mps", file=sys.stderr)
        return None
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            print("cuda is not available", file=sys.stderr)
            return None
        return torch.device("cuda")
    print("device must be cpu or cuda", file=sys.stderr)
    return None


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict):
        raise ValueError("checkpoint is not a state dict")
    tensors = {}
    for key, value in obj.items():
        if torch.is_tensor(value):
            tensors[str(key)] = value.detach().cpu().float().clone()
    return tensors


def _default_out(
    repo: Path,
    experiment: str,
    seed: int,
    population: str | None = None,
) -> Path:
    if population is None:
        directory = "gauge_test1p_replica"
    elif population == "s1":
        directory = "gauge_test1p_s1_replica"
    else:
        raise ValueError(population)
    return repo / "results" / "runs" / directory / f"{experiment}_seed{seed}.json"


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent Test 1P Stage A replica, one population row.")
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--population", choices=("s1",), default=None)
    parser.add_argument("--device", type=str, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    device = _device(args.device)
    if device is None:
        return EXIT_USAGE
    try:
        task = task_by_id(args.task_id, args.population)
    except IndexError:
        print("task-id out of range", file=sys.stderr)
        return EXIT_USAGE
    manifest_path = args.manifest
    repo = args.repo
    if not manifest_path.is_file():
        print("manifest not found", file=sys.stderr)
        return EXIT_USAGE
    try:
        manifest = parse_manifest(manifest_path.read_text())
    except VerifyError:
        print("manifest unreadable", file=sys.stderr)
        return EXIT_USAGE
    try:
        resolved = resolve_inputs(manifest, task.experiment, task.seed)
        hashes = hash_inputs(repo, resolved)
    except VerifyError:
        print("input hash check failed", file=sys.stderr)
        return EXIT_HASH

    state_dicts = [
        _load_state_dict(repo / resolved[name][0]) for name in INPUT_FILENAMES[:3]
    ]
    pref = load_allowed_npz(
        repo / resolved["prefbuf_190000.npz"][0],
        ["buffer_seg1", "buffer_seg2", "buffer_label"],
    )
    fit = load_allowed_npz(
        repo / resolved["archive_170000.npz"][0],
        ["sa_flat", "episode_starts", "episode_lengths", "n_episodes"],
    )
    score = load_allowed_npz(
        repo / resolved["archive_190000.npz"][0],
        ["sa_flat", "episode_starts", "episode_lengths", "n_episodes"],
    )
    result = compute_gauge(
        state_dicts=state_dicts,
        seg1=pref["buffer_seg1"],
        seg2=pref["buffer_seg2"],
        labels=pref["buffer_label"],
        fit_sa=fit["sa_flat"],
        fit_starts=fit["episode_starts"],
        fit_lengths=fit["episode_lengths"],
        fit_n=fit["n_episodes"],
        score_sa=score["sa_flat"],
        score_starts=score["episode_starts"],
        score_lengths=score["episode_lengths"],
        score_n=score["n_episodes"],
        seed=task.seed,
        bias1=task.bias1,
        device=device,
    )

    out = (
        args.out
        if args.out is not None
        else _default_out(repo, task.experiment, task.seed, args.population)
    )
    payload = {
        "experiment": task.experiment,
        "seed": task.seed,
        "pool": task.pool,
        "incomplete": result["incomplete"],
        "incomplete_reason": result["incomplete_reason"],
        "epsilon": result["epsilon"],
        "chi_tau": result["chi_tau"],
        "chi_mag": result["chi_mag"],
        "random_member": result["random_member"],
        "input_hashes": {name: hashes[name] for name in INPUT_FILENAMES},
        "versions": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "device": args.device,
        "selected_restart_tau": result["selected_restart_tau"],
        "selected_restart_mag": result["selected_restart_mag"],
    }
    _write(out, payload)
    elapsed = time.perf_counter() - started
    print(f"{elapsed:.3f} {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
