#!/usr/bin/env python3
"""GPU throughput for one GPU type. Josh runs this. Do not submit it.

Once per GPU type, on a machine that already has that GPU:

    python3 tools/phase3_gpu_throughput.py --gpu-type P100 --device cuda
    python3 tools/phase3_gpu_throughput.py --gpu-type A40 --device cuda
    python3 tools/phase3_gpu_throughput.py --gpu-type L40S --device cuda

The script does not call ssh, scp, or sbatch. It writes
results/review/phase3_gpu_<type>.json. Meta-World tasks that do not import
are marked blocked. Each task is the same 2000-step wiring budget as
tools/phase3_cpu_smoke.py, with device set to the argument.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BPREF = ROOT / "BPref"
STEPS = 2000
GPU_TYPES = ("P100", "A40", "L40S")

ENVS = [
    "walker_walk",
    "cheetah_run",
    "quadruped_walk",
    "metaworld_button-press-v2",
    "metaworld_sweep-into-v2",
    "metaworld_door-open-v2",
]


def _flags(device: str, run_dir: Path, env_name: str) -> list[str]:
    return [
        sys.executable,
        "-u",
        "train_PEBBLE.py",
        f"env={env_name}",
        f"device={device}",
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
        f"hydra.run.dir={run_dir}",
    ]


def _cuda_name() -> str | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_name(0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-type", required=True, choices=GPU_TYPES)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    name = _cuda_name()
    if args.device.startswith("cuda") and name is None:
        print("cuda is not available in this process; not writing a throughput file")
        return 1
    out = ROOT / "results" / "review" / f"phase3_gpu_{args.gpu_type}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    work = Path(tempfile.mkdtemp(prefix=f"phase3-gpu-{args.gpu_type}-"))
    try:
        for env_name in ENVS:
            if env_name.startswith("metaworld"):
                try:
                    __import__("metaworld")
                except ImportError as exc:
                    command = _flags(args.device, work / env_name, env_name)
                    rows.append(
                        {
                            "env": env_name,
                            "status": "blocked",
                            "reason": f"import metaworld failed: {exc}",
                            "command": " ".join(command),
                            "ran": False,
                        }
                    )
                    continue
            run_dir = work / env_name
            command = _flags(args.device, run_dir, env_name)
            started = time.perf_counter()
            proc = subprocess.run(command, cwd=BPREF, env=os.environ.copy(), check=False)
            elapsed = time.perf_counter() - started
            row = {
                "env": env_name,
                "returncode": proc.returncode,
                "wall_clock_s": elapsed,
                "command": " ".join(command),
            }
            if proc.returncode != 0:
                row["status"] = "failed"
                row["ran"] = False
            else:
                row["status"] = "ran"
                row["ran"] = True
                row["steps"] = STEPS
                row["seconds_per_step"] = elapsed / STEPS
            rows.append(row)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    payload = {
        "gpu_type_arg": args.gpu_type,
        "cuda_device_name": name,
        "device": args.device,
        "steps": STEPS,
        "note": (
            "Wiring throughput, same step budget as tools/phase3_cpu_smoke.py. "
            "seconds_per_step is process wall clock divided by 2000. "
            "Josh runs this once per GPU type. This file is not a CARC job."
        ),
        "tasks": rows,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(out)
    return 0 if all(row["status"] in {"ran", "blocked"} for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
