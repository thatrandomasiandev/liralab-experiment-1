#!/usr/bin/env python3
"""Integrity inventory for the Phase 1, oracle, and planted runs.

Does not read true-return columns or κ. Row counts use step and actual_lag only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results"))
import probe_nullspace_drift as probe  # noqa: E402

EXP = ROOT / "BPref/exp"
OUT = ROOT / "results" / "phase1" / "integrity.json"

PREFIXES = (
    "PEBBLE_nullspace_phase1_m0.2_init",
    "PEBBLE_nullspace_oracle_m0.0_init",
    "PEBBLE_nullspace_planted_m0.2_bias0_init",
    "PEBBLE_nullspace_planted_m0.2_bias1_init",
)


def discover() -> list[Path]:
    found = []
    for p in EXP.rglob("*"):
        if p.is_dir() and any(p.name.startswith(pref) for pref in PREFIXES):
            found.append(p)
    return sorted(found, key=lambda x: x.name)


def role_of(name: str) -> str:
    if "phase1" in name:
        return "phase1"
    if "oracle" in name:
        return "oracle"
    if "bias0" in name:
        return "planted_bias0"
    if "bias1" in name:
        return "planted_bias1"
    raise ValueError(name)


def expected_eps(role: str) -> float:
    return 0.0 if role == "oracle" else 0.2


def main() -> None:
    runs = []
    for run in discover():
        role = role_of(run.name)
        seed = int(run.name.rsplit("seed", 1)[-1])
        versions_path = run / "versions.json"
        versions = json.loads(versions_path.read_text())
        steps = probe.list_artifact_steps(run / "checkpoints")
        arch, rm, pref = steps["archive"], steps["reward_model"], steps["prefbuf"]
        gaps = [b - a for a, b in zip(arch, arch[1:])]
        num_interact = int(pd.Series(gaps).median()) if gaps else None
        tol = num_interact / 2.0
        lag_rows = []
        for t in arch:
            prev = probe.nearest_within(arch, t - 40_000, tol)
            if prev is None:
                continue
            if probe.latest_at_or_before(rm, t) is None:
                continue
            if probe.latest_at_or_before(pref, t) is None:
                continue
            lag_rows.append({"step": t, "prev": prev, "actual_lag": t - prev})
        primary_csv = run / "nullspace_drift_primary.csv"
        probe_n = None
        probe_lags = None
        if primary_csv.exists() and primary_csv.stat().st_size > 0:
            df = pd.read_csv(primary_csv, usecols=["step", "actual_lag"])
            probe_n = int(len(df))
            probe_lags = sorted({int(x) for x in df["actual_lag"]})
        train_steps = pd.read_csv(run / "train.csv", usecols=["step"])
        eval_steps = pd.read_csv(run / "eval.csv", usecols=["step"])
        last_rm = max(rm) if rm else None
        after = [s for s in arch if last_rm is not None and s > last_rm]
        end_rm = sorted(p.name for p in run.glob("reward_model_260000_*.pt"))
        hydra = (run / ".hydra" / "config.yaml").exists()
        node = versions.get("node", versions.get("hostname"))
        gpu = versions.get("gpu", versions.get("gpu_name"))
        runs.append(
            {
                "role": role,
                "seed": seed,
                "dir": str(run.relative_to(ROOT)),
                "hydra_config_present": hydra,
                "versions_seed": versions.get("seed"),
                "versions_deterministic_cfg": versions.get("deterministic_cfg"),
                "versions_cublas_workspace": versions.get("cubLAS_workspace"),
                "versions_nuisance_obs": versions.get("nuisance_obs"),
                "versions_rm_init_bias": versions.get("rm_init_bias"),
                "versions_node_field": node if node is not None else "ABSENT",
                "versions_gpu_field": gpu if gpu is not None else "ABSENT",
                "path_eps": expected_eps(role),
                "train_csv_max_step": int(train_steps["step"].max()),
                "n_train_rows": int(len(train_steps)),
                "eval_csv_max_step": int(eval_steps["step"].max()),
                "end_of_loop_reward_model_files": end_rm,
                "archive_steps": arch,
                "reward_model_steps": rm,
                "prefbuf_steps": pref,
                "num_interact": num_interact,
                "last_rm_step": last_rm,
                "archive_steps_after_final_rm": after,
                "nearest_archive_lags_delta_40000": lag_rows,
                "probe_primary_nrows": probe_n,
                "probe_primary_actual_lags": probe_lags,
                "excluded": False,
            }
        )
    payload = {
        "n_runs": len(runs),
        "rule_lag": (
            "NULLSPACE_PHASE1_PREREG_AMENDMENT_2026-09-28.md §3: nearest archive "
            "to t-Δ within ± num_interact/2. Primary Δ = 40000."
        ),
        "rule_min_rows": (
            "Amendment §3: on a full run the probe errors if fewer than 5 primary rows remain."
        ),
        "runs": runs,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {OUT} n={len(runs)}")
    for r in runs:
        print(
            r["role"],
            r["seed"],
            "probe_n",
            r["probe_primary_nrows"],
            "lags",
            r["probe_primary_actual_lags"],
            "train_max",
            r["train_csv_max_step"],
            "end_rm",
            len(r["end_of_loop_reward_model_files"]),
            "after",
            r["archive_steps_after_final_rm"],
            "node",
            r["versions_node_field"],
            "gpu",
            r["versions_gpu_field"],
            "bias",
            r["versions_rm_init_bias"],
            "det",
            r["versions_deterministic_cfg"],
            "seed_ok",
            r["versions_seed"] == r["seed"],
        )


if __name__ == "__main__":
    main()
