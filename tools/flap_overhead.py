#!/usr/bin/env python3
"""CPU wall clock of a short Walker pair, flap on versus flap off.

The pair uses SHORT_OVERRIDES from tools/flap_false_differential.py.
flap=true forces flap_bound=bernstein_cs. The projection onto a 500k-step
P100 job is median_s * (cpu_flap_s / cpu_off_s), with median_s and the job
limit read from results/planb/planb_rime_power.json. That product is not a
measured P100 time. One 30-step pair is too short to treat the ratio as stable.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from flap_false_differential import tree_has_flap
from oracle_filter_false_differential import tree_has_oracle_filter
from rime_false_differential import SHORT_OVERRIDES, _hook_dir, tree_has_rime_flag

ROOT = Path(__file__).resolve().parents[1]
POWER_JSON = ROOT / "results" / "planb" / "planb_rime_power.json"
OUT_JSON = ROOT / "results" / "flap_overhead" / "overhead.json"


def _run(bpref: Path, out_dir: Path, overrides: list[str], hook: Path) -> float:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    args = list(overrides)
    if tree_has_rime_flag(bpref):
        args.append("rime=false")
    if tree_has_oracle_filter(bpref):
        args.append("oracle_filter=false")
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
    start = time.perf_counter()
    subprocess.run(
        [sys.executable, "-u", "train_PEBBLE.py", *args],
        cwd=bpref,
        env=env,
        check=True,
    )
    return time.perf_counter() - start


def main() -> int:
    if not tree_has_flap(ROOT / "BPref"):
        raise SystemExit("train_PEBBLE.yaml has no flap key")
    power = json.loads(POWER_JSON.read_text())
    wall = power["wallclock"]
    median_s = float(wall["median_s"])
    limit_s = float(wall["slurm_limit_s"])
    work = Path(tempfile.mkdtemp(prefix="flap-overhead-"))
    hook = _hook_dir(work)
    bpref = ROOT / "BPref"
    try:
        off_overrides = list(SHORT_OVERRIDES) + ["flap=false"]
        on_overrides = list(SHORT_OVERRIDES) + ["flap=true", "flap_bound=bernstein_cs"]
        cpu_off_s = _run(bpref, work / "off", off_overrides, hook)
        cpu_flap_s = _run(bpref, work / "on", on_overrides, hook)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if cpu_off_s <= 0.0:
        raise SystemExit(f"cpu_off_s must be positive, got {cpu_off_s}")
    ratio = cpu_flap_s / cpu_off_s
    projected_s = median_s * ratio
    payload = {
        "protocol": "SHORT_OVERRIDES Walker CPU pair; flap_bound=bernstein_cs versus flap=false",
        "short_overrides": list(SHORT_OVERRIDES),
        "device": "cpu",
        "n_repeats": 1,
        "cpu_off_s": cpu_off_s,
        "cpu_flap_s": cpu_flap_s,
        "ratio_flap_over_off": ratio,
        "median_s": median_s,
        "median_s_key": "results/planb/planb_rime_power.json wallclock.median_s",
        "slurm_limit_s": limit_s,
        "slurm_limit_key": "results/planb/planb_rime_power.json wallclock.slurm_limit_s",
        "projected_s": projected_s,
        "projection_formula": "median_s * (cpu_flap_s / cpu_off_s)",
        "exceeds_job_limit": bool(projected_s > limit_s),
        "extrapolation_is_measured_p100": False,
        "noisy": True,
        "noisy_reason": (
            "One 30-step CPU pair. Episode length and a single K-fold rebuild "
            "move the ratio. The projection is not a measured 500k-step P100 time."
        ),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: payload[k] for k in (
        "cpu_off_s", "cpu_flap_s", "ratio_flap_over_off", "projected_s", "exceeds_job_limit", "noisy"
    )}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
