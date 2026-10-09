#!/usr/bin/env python3
"""Render carc/jobs/*.job from a shared template + YAML spec."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SPECS_DIR = ROOT / "carc" / "jobs" / "specs"
PRELAUNCH_SMOKE = ROOT / "results" / "review" / "GAUGE_TEST1P_PRELAUNCH_SMOKE.json"

# Distinctive watchdog exit codes (fail fast; do not burn the walltime).
EXIT_NVIDIA_SMI = 91
EXIT_CUDA_SANITY = 92
EXIT_VERSION = 94

# Watchdog + CARC env bootstrap. Heartbeat is the first action after set -euo.
# Literal bash ${...} — do NOT pass this string through str.format.
STARTUP_WATCHDOG = f"""\
# --- startup watchdog: fail within minutes on bad GPU nodes ---
# Heartbeat is the very first action after set -euo (before modules/CUDA).
echo "[startup $(date -Is)] heartbeat host=$(hostname) job=${{SLURM_JOB_ID:-na}} task=${{SLURM_ARRAY_TASK_ID:-na}}"

ROOT="/project2/biyik_1165/jjt_373/LIRALab-Experiment-1"
mkdir -p "${{ROOT}}/carc/logs"
# shellcheck source=/dev/null
source "${{ROOT}}/carc/env.sh"
export CARC_NETID="${{CARC_NETID:-$USER}}"
# shellcheck source=/dev/null
source "${{ROOT}}/carc/env.sh"

if [[ -f /etc/profile.d/modules.sh ]]; then
  source /etc/profile.d/modules.sh
fi
module purge
module load gcc/11.3.0 2>/dev/null || module load gcc/13.3.0
module load cuda/11.8.0 2>/dev/null || module load cuda/12.4.0

# shellcheck source=/dev/null
source "${{CARC_CONDA_DIR}}/etc/profile.d/conda.sh"
conda activate "${{CARC_ENV_NAME}}"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
# O35: CUDA BLAS workspace for deterministic algorithms
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
export NSD_HOSTNAME="$(hostname)"

echo "[startup $(date -Is)] running nvidia-smi under timeout 60 on host=$(hostname)"
if ! timeout 60 nvidia-smi; then
  echo "[startup-watchdog] FAIL: nvidia-smi timed out or failed on host=$(hostname) (exit {EXIT_NVIDIA_SMI})"
  exit {EXIT_NVIDIA_SMI}
fi
NSD_GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
export NSD_GPU_NAME

echo "[startup $(date -Is)] running Python CUDA sanity under timeout 120"
if ! timeout 120 python -u -c "
import sys
import torch
print('[startup-cuda] torch', torch.__version__, 'cuda_available', torch.cuda.is_available())
if not torch.cuda.is_available():
    print('[startup-watchdog] FAIL: torch.cuda.is_available() is False')
    sys.exit(1)
dev = torch.device('cuda')
a = torch.randn(64, 64, device=dev)
b = torch.randn(64, 64, device=dev)
c = a @ b
torch.cuda.synchronize()
name = torch.cuda.get_device_name(0)
print('[startup-cuda] OK device=', name, 'matmul_sum=', float(c.sum().item()))
"; then
  echo "[startup-watchdog] FAIL: CUDA sanity check timed out or failed on host=$(hostname) gpu=${{NSD_GPU_NAME:-unknown}} (exit {EXIT_CUDA_SANITY})"
  exit {EXIT_CUDA_SANITY}
fi
echo "[startup-watchdog] OK host=$(hostname) gpu=${{NSD_GPU_NAME:-unknown}}"
# --- end startup watchdog ---
"""

# Test 1 pins χ to CPU. No nvidia-smi. Version mismatch exits 94.
CPU_PIN_STARTUP = f"""\
# --- cpu pin: Test 1 says No CUDA ---
echo "[startup $(date -Is)] heartbeat host=$(hostname) job=${{SLURM_JOB_ID:-na}} task=${{SLURM_ARRAY_TASK_ID:-na}}"

ROOT="/project2/biyik_1165/jjt_373/LIRALab-Experiment-1"
mkdir -p "${{ROOT}}/carc/logs"
# shellcheck source=/dev/null
source "${{ROOT}}/carc/env.sh"

export OMP_NUM_THREADS="${{SLURM_CPUS_PER_TASK:-1}}"
export MKL_NUM_THREADS="${{OMP_NUM_THREADS}}"
export OPENBLAS_NUM_THREADS="${{OMP_NUM_THREADS}}"
export NUMEXPR_NUM_THREADS="${{OMP_NUM_THREADS}}"
export PYTHONHASHSEED=0

PIN="${{CARC_PROJECT_ROOT}}/${{CARC_NETID}}/envs/gauge-test1p-pin"
mkdir -p "$(dirname "${{PIN}}")"
exec 9>"${{PIN}}.lock"
flock 9
if [[ ! -x "${{PIN}}/bin/python" ]]; then
  python3 -m venv "${{PIN}}"
  "${{PIN}}/bin/pip" install --upgrade pip
  "${{PIN}}/bin/pip" install 'torch==2.14.0' 'numpy==1.26.4' 'scipy==1.17.1'
fi
flock -u 9
if ! "${{PIN}}/bin/python" - << 'PY'
import sys
import numpy
import scipy
import torch

def base(version):
    return version.split("+", 1)[0]

print("[pin]", torch.__version__, numpy.__version__, scipy.__version__)
torch.use_deterministic_algorithms(True)
if not (
    base(torch.__version__) == "2.14.0"
    and base(numpy.__version__) == "1.26.4"
    and base(scipy.__version__) == "1.17.1"
):
    sys.exit({EXIT_VERSION})
PY
then
  echo "[pin] FAIL: torch/numpy/scipy are not 2.14.0 / 1.26.4 / 1.17.1 (exit {EXIT_VERSION})"
  exit {EXIT_VERSION}
fi
export PATH="${{PIN}}/bin:${{PATH}}"
# --- end cpu pin ---
"""


def walltime_for_gpu(gpu: str) -> str:
    # Measured median × 2.5 rounded up — placeholders until re-measured.
    if gpu.upper() == "V100":
        return "08:00:00"
    if gpu.upper() == "P100":
        return "10:00:00"
    return "08:00:00"


def _startup_for_spec(spec: dict, cpu: bool) -> str:
    """Watchdog text. omit_pythonhashseed drops the one export and nothing else."""
    startup = (CPU_PIN_STARTUP if cpu else STARTUP_WATCHDOG).rstrip()
    if not spec.get("omit_pythonhashseed"):
        return startup
    needle = "export PYTHONHASHSEED=0\n"
    if startup.count(needle) != 1:
        raise SystemExit("omit_pythonhashseed: expected exactly one PYTHONHASHSEED export")
    startup = startup.replace(needle, "", 1)
    if "PYTHONHASHSEED" in startup:
        raise SystemExit("omit_pythonhashseed: PYTHONHASHSEED still present")
    return startup


def render_spec(spec: dict) -> str:
    """Assemble a SLURM job script. Body/watchdog are concatenated (not format()-ed)."""
    cpu = bool(spec.get("cpu"))
    gpu = str(spec.get("gpu", "P100"))
    array = spec.get("array")
    header = str(spec.get("header_comment", "")).rstrip()
    time_limit = spec.get("time_limit", walltime_for_gpu(gpu))
    account = spec.get("account", "biyik_1165")
    partition = spec.get("partition", "main" if cpu else "gpu")
    log_stem = spec["log_stem"]
    job_name = spec["job_name"]
    body = str(spec["body"]).rstrip() + "\n"
    cpus = int(spec.get("cpus", 8))
    mem = str(spec.get("mem", "8G" if cpu else "32G"))

    lines = ["#!/bin/bash"]
    if header:
        lines.append(header)
    lines.extend(
        [
            f"#SBATCH --job-name={job_name}",
            f"#SBATCH --account={account}",
            f"#SBATCH --partition={partition}",
            "#SBATCH --nodes=1",
            "#SBATCH --ntasks=1",
            f"#SBATCH --cpus-per-task={cpus}",
        ]
    )
    if not cpu:
        lines.append(f"#SBATCH --gpus-per-task={gpu.lower()}:1")
    lines.extend(
        [
            f"#SBATCH --mem={mem}",
            f"#SBATCH --time={time_limit}",
        ]
    )
    if array:
        lines.append(f"#SBATCH --array={array}")
    lines.extend(
        [
            f"#SBATCH --output=/project2/biyik_1165/jjt_373/LIRALab-Experiment-1/carc/logs/{log_stem}-%A_%a.out",
            f"#SBATCH --error=/project2/biyik_1165/jjt_373/LIRALab-Experiment-1/carc/logs/{log_stem}-%A_%a.err",
            "",
            "set -euo pipefail",
            "# Generated by tools/make_job.py — do not hand-edit divergent copies.",
            "",
            _startup_for_spec(spec, cpu),
            "",
            body.rstrip(),
            "",
        ]
    )
    return "\n".join(lines)


def _finite(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def require_prelaunch_smoke(path: Path = PRELAUNCH_SMOKE) -> None:
    """Refuse array generation until one full local run defines both co-primaries."""
    if not path.is_file():
        raise SystemExit(f"refusing to generate the array: pre-launch smoke is missing ({path})")
    payload = json.loads(path.read_text())
    missing = []
    for field in ("chi_tau", "chi_mag"):
        if not _finite(payload.get(field)):
            missing.append(field)
    curves = payload.get("curves", {}).get("primary", {})
    for objective in ("tau", "mag"):
        for multiple in ("0.5", "1", "2", "4"):
            if not _finite(curves.get(objective, {}).get(multiple)):
                missing.append(f"{objective} at {multiple}×ε")
    if payload.get("incomplete") is True or missing:
        detail = ", ".join(missing) if missing else "incomplete"
        raise SystemExit(f"refusing to generate the array: pre-launch smoke has undefined χ ({detail})")


def write_spec(spec_path: Path, *, write: bool) -> str:
    spec = yaml.safe_load(spec_path.read_text())
    if spec.get("requires_prelaunch_smoke"):
        require_prelaunch_smoke()
    text = render_spec(spec)
    out = ROOT / "carc" / "jobs" / spec["outfile"]
    if write:
        out.write_text(text)
        print(f"Wrote {out}")
    else:
        print(text)
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=Path, help="YAML job spec")
    ap.add_argument(
        "--all-nullspace",
        action="store_true",
        help=f"Render every YAML under {SPECS_DIR}/nullspace_*.yaml",
    )
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if args.all_nullspace:
        specs = sorted(SPECS_DIR.glob("nullspace_*.yaml"))
        if not specs:
            print(f"No specs found in {SPECS_DIR}", file=sys.stderr)
            return 1
        for sp in specs:
            write_spec(sp, write=args.write)
    elif args.spec:
        write_spec(args.spec, write=args.write)
    else:
        ap.error("provide --spec PATH or --all-nullspace")
    print(
        "NOTE: regenerating existing null-space jobs should only change time_limit/GPU "
        "and inject the startup watchdog. Record actual submission GPU/walltime in seed_registry."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
