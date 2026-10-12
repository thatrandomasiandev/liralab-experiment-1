#!/usr/bin/env python3
"""Show that qpa, enslcb, and mcp off match the pre-flag tree on one CPU.

The parent is 31cf602, the commit before those flags entered BPref.
HEAD passes each new flag false when the key exists. flap, rime, and
oracle_filter are forced off the same way as tools/flap_false_differential.py.
train.csv column duration is wall-clock and is not part of the identity check.

The 30-step overrides are a wiring check. They are not a 2000-step smoke.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from oracle_filter_false_differential import tree_has_oracle_filter
from rime_false_differential import (
    SHORT_OVERRIDES,
    _hook_dir,
    compare_runs,
    tree_has_rime_flag,
)

PARENT_COMMIT = "31cf60288fa9f39edbda58bb1a635c76e023578b"
OFF_FLAGS = ("qpa", "enslcb", "mcp", "flap")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _yaml_has_key(bpref: Path, key: str) -> bool:
    text = (bpref / "config" / "train_PEBBLE.yaml").read_text()
    prefix = f"{key}:"
    return any(line.startswith(prefix) for line in text.splitlines())


def run_pebble(bpref: Path, out_dir: Path, overrides: list[str], hook: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    args = list(overrides)
    if tree_has_rime_flag(bpref):
        args.append("rime=false")
    if tree_has_oracle_filter(bpref):
        args.append("oracle_filter=false")
    for key in OFF_FLAGS:
        if _yaml_has_key(bpref, key):
            args.append(f"{key}=false")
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
    parent_tree = Path(tempfile.mkdtemp(prefix="baselines-parent-"))
    shutil.rmtree(parent_tree)
    work = Path(tempfile.mkdtemp(prefix="baselines-short-"))
    try:
        _add_worktree(repo, parent_tree)
        return run_pair(parent_tree / "BPref", repo / "BPref", work, list(SHORT_OVERRIDES))
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(parent_tree)],
            cwd=repo,
            check=False,
        )
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(parent_tree, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short", action="store_true")
    args = parser.parse_args(argv)
    if not args.short:
        parser.error("pass --short")
    notes = short_check()
    if notes:
        print(notes[0])
        for extra in notes[1:]:
            print(extra)
        return 1
    print("identical")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
