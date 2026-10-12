"""A short CPU Walker run with flap=true writes the update log and finishes."""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def test_flap_true_cpu_smoke_writes_update_metrics():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    from rime_false_differential import SHORT_OVERRIDES, _hook_dir

    work = Path(tempfile.mkdtemp(prefix="flap-smoke-"))
    out = work / "run"
    hook = _hook_dir(work)
    overrides = list(SHORT_OVERRIDES) + [
        "rime=false",
        "oracle_filter=false",
        "flap=true",
        "flap_mode=last_layer",
        "flap_folds=2",
        "flap_fold_steps=5",
        "flap_seed=7",
        f"hydra.run.dir={out}",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(hook)
    env["PYTHONHASHSEED"] = "0"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["MUJOCO_GL"] = "glfw"
    try:
        completed = subprocess.run(
            [sys.executable, "-u", "train_PEBBLE.py", *overrides],
            cwd=root / "BPref",
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        path = out / "flap_update_metrics.csv"
        assert path.is_file(), completed.stdout + completed.stderr
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert rows
        fields = set(rows[0])
        for name in (
            "eps_hat",
            "p_q10",
            "p_q50",
            "p_q90",
            "H_trace",
            "H_cond",
            "penalty_q10",
            "frac_penalty_gt_abs_r",
            "diag_rseg_agree",
            "rebuild_s",
        ):
            assert name in fields
        steps = [row["step"] for row in rows]
        assert len(steps) == len(set(steps))
        for row in rows:
            assert float(row["rebuild_s"]) >= 0.0
        eps = float(rows[-1]["eps_hat"])
        assert 0.0 <= eps <= 0.49
        pref = list(out.rglob("prefbuf_*.npz"))
        assert pref, "dump_nullspace should write a preference buffer"
        with np.load(pref[0]) as archive:
            assert "p_i" in archive.files
            assert "fold_i" in archive.files
            assert archive["p_i"].shape[0] == archive["buffer_label"].shape[0]
    finally:
        shutil.rmtree(work, ignore_errors=True)
