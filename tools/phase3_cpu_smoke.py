#!/usr/bin/env python3
"""2000-step CPU smoke for the phase-3 Tier-1 tasks.

Measures episode length, a 20-step reward range, and wall-clock per
environment step. Meta-World tasks whose import fails are marked blocked.
The printed command is what would have been run. This is a wiring smoke,
not a paper-scale return.

No phase-2 outcome file is read. Run directories stay in a temporary
folder and are deleted after the summary is written.
"""
from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
BPREF = ROOT / "BPref"
OUT = ROOT / "results" / "review" / "phase3_cpu_smoke.json"
STEPS = 2000

# Quoted from docs/RIME_SPEC.md Section 5 and from CJReinforce/RIME_ICML2024
# run_parallel.sh at 4ad03f4944e9e4a770bb4d8d7b0e07ea960b77f2.
# Segment length 50 is config/RIME.py via docs/RIME_SPEC.md.
# Door-open is not in RIME Table 1 or that shell. Hammer is.
TASKS = [
    {
        "name": "walker_walk",
        "env": "walker_walk",
        "kind": "dmc",
        "rime_feedback_total_eps_ge_0.2": 1000,
        "rime_feedback_per_session_eps_ge_0.2": 100,
        "rime_segment": 50,
        "rime_unsup_steps": 9000,
        "rime_num_interact": 20000,
        "rime_task": True,
    },
    {
        "name": "cheetah_run",
        "env": "cheetah_run",
        "kind": "dmc",
        "rime_feedback_total_eps_ge_0.2": 1000,
        "rime_feedback_per_session_eps_ge_0.2": 100,
        "rime_segment": 50,
        "rime_unsup_steps": 2000,
        "rime_num_interact": 20000,
        "rime_task": True,
    },
    {
        "name": "quadruped_walk",
        "env": "quadruped_walk",
        "kind": "dmc",
        "rime_feedback_total_eps_ge_0.2": 4000,
        "rime_feedback_per_session_eps_ge_0.2": 400,
        "rime_segment": 50,
        "rime_unsup_steps": 9000,
        "rime_num_interact": 30000,
        "rime_task": True,
    },
    {
        "name": "button-press",
        "env": "metaworld_button-press-v2",
        "kind": "metaworld",
        "rime_feedback_total_eps_ge_0.2": 20000,
        "rime_feedback_per_session_eps_ge_0.2": 100,
        "rime_segment": 50,
        "rime_unsup_steps": 9000,
        "rime_num_interact": 5000,
        "rime_task": True,
        "rime_env_id": "metaworld_button-press-v2",
    },
    {
        "name": "sweep-into",
        "env": "metaworld_sweep-into-v2",
        "kind": "metaworld",
        "rime_feedback_total_eps_ge_0.2": 20000,
        "rime_feedback_per_session_eps_ge_0.2": 100,
        "rime_segment": 50,
        "rime_unsup_steps": 9000,
        "rime_num_interact": 5000,
        "rime_task": True,
        "rime_env_id": "metaworld_sweep-into-v2",
    },
    {
        "name": "door-open",
        "env": "metaworld_door-open-v2",
        "kind": "metaworld",
        "rime_feedback_total_eps_ge_0.2": None,
        "rime_feedback_per_session_eps_ge_0.2": None,
        "rime_segment": None,
        "rime_unsup_steps": None,
        "rime_num_interact": None,
        "rime_task": False,
        "rime_note": (
            "run_parallel.sh at 4ad03f49 comments metaworld_hammer-v2, "
            "not door-open. The env id here is the Meta-World v2 id used "
            "by AIR-DI/QPA run_QPA.sh, not a RIME budget."
        ),
    },
]

SMOKE_FLAGS = [
    "device=cpu",
    "seed=1",
    "num_train_steps=2000",
    "num_seed_steps=100",
    "num_unsup_steps=100",
    "num_interact=400",
    "max_feedback=20",
    "reward_batch=8",
    "reward_update=2",
    "ensemble_size=3",
    "segment=16",
    "eval_frequency=100000",
    "log_frequency=100000",
    "deterministic=true",
    "enable_causal_metrics=false",
    "save_video=false",
    "log_save_tb=false",
    "agent.params.batch_size=64",
    "qpa=false",
    "enslcb=false",
    "mcp=false",
    "flap=false",
    "rime=false",
    "oracle_filter=false",
]


def _metaworld_importable() -> tuple[bool, str]:
    try:
        module = importlib.import_module("metaworld")
    except ImportError as exc:
        return False, str(exc)
    version = getattr(module, "__version__", "unknown")
    return True, str(version)


def smoke_command(env: str, run_dir: Path) -> list[str]:
    return [
        sys.executable,
        "-u",
        "train_PEBBLE.py",
        f"env={env}",
        *SMOKE_FLAGS,
        f"hydra.run.dir={run_dir}",
    ]


def probe_env(env_name: str) -> dict:
    sys.path.insert(0, str(BPREF))
    import utils

    cfg = SimpleNamespace(env=env_name, seed=1)
    if "metaworld" in env_name:
        env = utils.make_metaworld_env(cfg)
    else:
        env = utils.make_env(cfg)
    length = int(env._max_episode_steps)
    reset = env.reset()
    if isinstance(reset, tuple):
        reset = reset[0]
    rewards = []
    for _ in range(20):
        action = env.action_space.sample()
        step = env.step(action)
        reward = float(step[1])
        done = bool(step[2])
        rewards.append(reward)
        if done:
            env.reset()
    return {
        "episode_length": length,
        "probe_steps": 20,
        "probe_reward_min": min(rewards),
        "probe_reward_max": max(rewards),
    }


def _last_train_step(run_dir: Path) -> int | None:
    matches = list(run_dir.rglob("train.csv"))
    if not matches:
        return None
    last = None
    with matches[0].open() as handle:
        header = handle.readline().strip().split(",")
        if "step" not in header:
            return None
        index = header.index("step")
        for line in handle:
            parts = line.strip().split(",")
            if len(parts) > index and parts[index]:
                last = int(float(parts[index]))
    return last


def run_one(task: dict, work: Path) -> dict:
    row = {
        "name": task["name"],
        "env": task["env"],
        "kind": task["kind"],
        "rime_task": task["rime_task"],
        "rime_feedback_total_eps_ge_0.2": task["rime_feedback_total_eps_ge_0.2"],
        "rime_feedback_per_session_eps_ge_0.2": task["rime_feedback_per_session_eps_ge_0.2"],
        "rime_segment": task["rime_segment"],
        "rime_unsup_steps": task["rime_unsup_steps"],
        "rime_num_interact": task["rime_num_interact"],
    }
    if task.get("rime_note"):
        row["rime_note"] = task["rime_note"]
    if task["kind"] == "metaworld":
        ok, detail = _metaworld_importable()
        row["metaworld_import"] = detail
        if not ok:
            run_dir = work / task["name"]
            command = smoke_command(task["env"], run_dir)
            row["status"] = "blocked"
            row["reason"] = f"import metaworld failed: {detail}"
            row["command"] = " ".join(command)
            row["ran"] = False
            return row
    try:
        row["probe"] = probe_env(task["env"])
    except Exception as exc:
        run_dir = work / task["name"]
        command = smoke_command(task["env"], run_dir)
        row["status"] = "blocked"
        row["reason"] = f"{type(exc).__name__}: {exc}"
        row["command"] = " ".join(command)
        row["ran"] = False
        return row
    run_dir = work / task["name"]
    command = smoke_command(task["env"], run_dir)
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    env["MUJOCO_GL"] = "glfw"
    started = time.perf_counter()
    proc = subprocess.run(command, cwd=BPREF, env=env, check=False)
    elapsed = time.perf_counter() - started
    row["returncode"] = proc.returncode
    row["wall_clock_s"] = elapsed
    row["command"] = " ".join(command)
    if proc.returncode != 0:
        row["status"] = "failed"
        row["ran"] = False
        return row
    last_step = _last_train_step(run_dir)
    row["last_train_step"] = last_step
    row["status"] = "ran"
    row["ran"] = True
    row["steps"] = STEPS
    row["seconds_per_step"] = elapsed / STEPS
    return row


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="phase3-cpu-smoke-"))
    try:
        rows = [run_one(task, work) for task in TASKS]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    payload = {
        "steps": STEPS,
        "device": "cpu",
        "note": (
            "2000-step wiring smoke. Reward-model budget is the SMOKE_FLAGS "
            "block, not the RIME session budget. seconds_per_step is wall "
            "clock of the whole process divided by 2000."
        ),
        "tasks": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(OUT)
    for row in rows:
        print(f"{row['name']}: {row['status']}")
    return 0 if all(row["status"] in {"ran", "blocked"} for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
