#!/usr/bin/env python3
"""Show that rime=false matches PEBBLE at 4d5ba58 on one CPU.

The reward model picks MPS at import when that backend exists. MPS is not
deterministic, so both processes install a sitecustomize hook that sets
reward_model.device to cpu after import and before any network is built.
The parent tree has no rime key, so that override is omitted there. HEAD
passes rime=false.

train.csv column ``duration`` is wall-clock and is not part of the identity
check. Every other requested artifact is.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PARENT_COMMIT = "4d5ba58"
WALL_CLOCK_COLUMNS = frozenset({"duration"})

FULL_OVERRIDES = [
    "env=walker_walk",
    "seed=99999",
    "device=cpu",
    "num_train_steps=6000",
    "num_unsup_steps=1000",
    "num_interact=2000",
    "max_feedback=40",
    "reward_batch=10",
    "ensemble_size=3",
    "teacher_eps_mistake=0",
    "dump_nullspace=true",
    "deterministic=true",
]

# Same flags, short enough for pytest. Still crosses the unsupervised
# update, the first preference update, critic reset, and one online update.
SHORT_OVERRIDES = [
    "env=walker_walk",
    "seed=99999",
    "device=cpu",
    "num_seed_steps=15",
    "num_unsup_steps=5",
    "num_train_steps=30",
    "num_interact=6",
    "max_feedback=8",
    "reward_batch=4",
    "reward_update=2",
    "ensemble_size=3",
    "segment=8",
    "teacher_eps_mistake=0",
    "dump_nullspace=true",
    "deterministic=true",
    "eval_frequency=100000",
    "onpolicy_acc_pairs=2",
    "onpolicy_acc_episodes=1",
    "agent.params.batch_size=8",
]

# Fixture README recipe, on CPU. dump_nullspace and save_rm_every_update are
# what make a probe CSV exist; the README's numbered list does not name them.
GOLDEN_OVERRIDES = [
    "env=walker_walk",
    "seed=99999",
    "device=cpu",
    "num_train_steps=6000",
    "num_unsup_steps=1000",
    "num_interact=2000",
    "max_feedback=40",
    "ensemble_size=3",
    "teacher_eps_mistake=0",
    "dump_nullspace=true",
    "save_rm_every_update=true",
]

SITECUSTOMIZE = '''\
"""Set reward_model.device to cpu once that module has been imported."""
import builtins

_real_import = builtins.__import__


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    module = _real_import(name, globals, locals, fromlist, level)
    if name == "reward_model" and hasattr(module, "device"):
        module.device = "cpu"
    return module


builtins.__import__ = _import

import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass
'''


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _hook_dir(work: Path) -> Path:
    hook = work / "cpu_hook"
    hook.mkdir(parents=True, exist_ok=True)
    (hook / "sitecustomize.py").write_text(SITECUSTOMIZE)
    return hook


def tree_has_rime_flag(bpref: Path) -> bool:
    text = (bpref / "config" / "train_PEBBLE.yaml").read_text()
    return any(line.startswith("rime:") for line in text.splitlines())


def run_pebble(bpref: Path, out_dir: Path, overrides: list[str], hook: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    args = list(overrides)
    if tree_has_rime_flag(bpref):
        args.append("rime=false")
    args.append(f"hydra.run.dir={out_dir}")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(hook)
    env["PYTHONHASHSEED"] = "0"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["MUJOCO_GL"] = "glfw"
    subprocess.run(
        [sys.executable, "-u", "train_PEBBLE.py", *args],
        cwd=bpref,
        env=env,
        check=True,
    )


def _load_state(path: Path) -> dict:
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict):
        raise TypeError(f"{path} did not contain a state dict")
    return obj


def _first_array_mismatch(left: np.ndarray, right: np.ndarray) -> str | None:
    if left.shape != right.shape:
        return f"shape {left.shape} vs {right.shape}"
    if left.dtype != right.dtype:
        return f"dtype {left.dtype} vs {right.dtype}"
    if left.dtype.kind == "f":
        mismatch = (left != right) & ~(np.isnan(left) & np.isnan(right))
    else:
        mismatch = left != right
    if not np.any(mismatch):
        return None
    index = tuple(int(i) for i in np.argwhere(mismatch)[0])
    return f"index {index}: {left[index]!r} vs {right[index]!r}"


def compare_state_dicts(left: Path, right: Path) -> str | None:
    a = _load_state(left)
    b = _load_state(right)
    if list(a) != list(b):
        return f"state-dict keys {list(a)} vs {list(b)}"
    for key in a:
        ta, tb = a[key], b[key]
        if torch.is_tensor(ta) or torch.is_tensor(tb):
            if not torch.is_tensor(ta) or not torch.is_tensor(tb):
                return f"{key}: tensor vs non-tensor"
            note = _first_array_mismatch(ta.detach().cpu().numpy(), tb.detach().cpu().numpy())
            if note:
                return f"{key} {note}"
        elif ta != tb:
            return f"{key}: {ta!r} vs {tb!r}"
    return None


def compare_npz(left: Path, right: Path) -> str | None:
    with np.load(left) as a, np.load(right) as b:
        if list(a.files) != list(b.files):
            return f"npz keys {list(a.files)} vs {list(b.files)}"
        for key in a.files:
            note = _first_array_mismatch(np.asarray(a[key]), np.asarray(b[key]))
            if note:
                return f"{key} {note}"
    return None


def _csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        return fields, list(reader)


def compare_csv(left: Path, right: Path) -> str | None:
    fields_l, rows_l = _csv_rows(left)
    fields_r, rows_r = _csv_rows(right)
    if fields_l != fields_r:
        return f"header {fields_l} vs {fields_r}"
    if len(rows_l) != len(rows_r):
        return f"row count {len(rows_l)} vs {len(rows_r)}"
    fields = [name for name in fields_l if name not in WALL_CLOCK_COLUMNS]
    for index, (row_l, row_r) in enumerate(zip(rows_l, rows_r)):
        for name in fields:
            if row_l.get(name) != row_r.get(name):
                return (
                    f"row {index} column {name}: "
                    f"{row_l.get(name)!r} vs {row_r.get(name)!r}"
                )
    return None


def _collect(run_dir: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for path in run_dir.rglob("*"):
        if not path.is_file():
            continue
        if "tb" in path.parts or ".hydra" in path.parts:
            continue
        name = path.name
        keep = (
            name.startswith("actor_")
            or name.startswith("critic_")
            or name.startswith("reward_model_")
            or name.startswith("prefbuf_")
            or name.startswith("archive_")
            or name in {"train.csv", "reward_update_metrics.csv"}
        )
        if keep:
            found[str(path.relative_to(run_dir))] = path
    return found


def compare_runs(parent_dir: Path, head_dir: Path) -> list[str]:
    """Return human-readable differences. Empty means the requested artifacts match."""
    parent = _collect(parent_dir)
    head = _collect(head_dir)
    notes: list[str] = []
    for rel in sorted(set(parent) | set(head)):
        if rel not in parent:
            notes.append(f"missing from parent: {rel}")
            continue
        if rel not in head:
            notes.append(f"missing from HEAD: {rel}")
            continue
        left, right = parent[rel], head[rel]
        if rel.endswith(".pt"):
            note = compare_state_dicts(left, right)
        elif rel.endswith(".npz"):
            note = compare_npz(left, right)
        elif rel.endswith(".csv"):
            note = compare_csv(left, right)
        else:
            note = None
        if note:
            notes.append(f"{rel}: {note}")
    return notes


def _add_worktree(repo: Path, dest: Path) -> None:
    if dest.exists():
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(dest)],
            cwd=repo,
            check=False,
        )
        if dest.exists():
            shutil.rmtree(dest)
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(dest), PARENT_COMMIT],
        cwd=repo,
        check=True,
    )


def run_pair(parent_bpref: Path, head_bpref: Path, work: Path, overrides: list[str]) -> list[str]:
    hook = _hook_dir(work)
    parent_out = work / "parent"
    head_out = work / "head"
    run_pebble(parent_bpref, parent_out, overrides, hook)
    run_pebble(head_bpref, head_out, overrides, hook)
    return compare_runs(parent_out, head_out)


def short_check(repo: Path | None = None) -> list[str]:
    repo = repo or repo_root()
    parent_tree = Path(tempfile.mkdtemp(prefix="rime-parent-"))
    shutil.rmtree(parent_tree)
    work = Path(tempfile.mkdtemp(prefix="rime-short-"))
    try:
        _add_worktree(repo, parent_tree)
        return run_pair(parent_tree / "BPref", repo / "BPref", work, SHORT_OVERRIDES)
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(parent_tree)],
            cwd=repo,
            check=False,
        )
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(parent_tree, ignore_errors=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--compare", nargs=2, metavar=("PARENT", "HEAD"))
    args = parser.parse_args(argv)
    if args.short:
        notes = short_check()
    elif args.compare:
        notes = compare_runs(Path(args.compare[0]), Path(args.compare[1]))
    else:
        parser.error("pass --short or --compare PARENT HEAD")
    if notes:
        print(notes[0])
        for extra in notes[1:]:
            print(extra)
        return 1
    print("identical")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
