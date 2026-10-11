#!/usr/bin/env bash
#
# Print names and byte sizes of the phase-2 flip-audit artifacts.
# Josh runs this from the repo. It reaches CARC through ssh discovery.
# The remote program uses stat(2) only. It does not read file contents.

set -euo pipefail

ssh discovery "PHASE2_AUDIT_ROOT=/project2/biyik_1165/jjt_373/LIRALab-Experiment-1 python3 -" <<'PY'
import os
from pathlib import Path

ROOT = Path(os.environ.get(
    "PHASE2_AUDIT_ROOT",
    "/project2/biyik_1165/jjt_373/LIRALab-Experiment-1",
))

ARMS = (
    ("A", "PEBBLE_phase2_control_m0.2_fb1000", 21204, 21239),
    ("B", "PEBBLE_phase2_rime_m0.2_fb1000", 21240, 21275),
)

PREF_NAME = "prefbuf"
ARCHIVE_NAME = "archive"
REWARD_MEMBERS = ("0", "1", "2")


def parse_seed(name, tag):
    prefix = tag + "_"
    if not name.startswith(prefix):
        return None
    marker = "_seed"
    if marker not in name:
        return None
    tail = name.rsplit(marker, 1)[1]
    if not tail.isdigit():
        return None
    return int(tail)


def discover(tag, lo, hi):
    found = {seed: [] for seed in range(lo, hi + 1)}
    exp = ROOT / "BPref" / "exp"
    if not exp.is_dir():
        return found
    for dirpath, _dirnames, _filenames in os.walk(exp):
        name = os.path.basename(dirpath)
        seed = parse_seed(name, tag)
        if seed is None or seed < lo or seed > hi:
            continue
        found[seed].append(Path(dirpath))
    for seed in found:
        found[seed].sort()
    return found


def step_from(name, kind):
    if kind == "prefbuf":
        prefix, suffix = "prefbuf_", ".npz"
    elif kind == "archive":
        prefix, suffix = "archive_", ".npz"
    else:
        return None
    if name.startswith(prefix) and name.endswith(suffix):
        middle = name[len(prefix):-len(suffix)]
        if middle.isdigit():
            return int(middle)
    return None


def reward_step(name, member):
    prefix = "reward_model_"
    suffix = f"_{member}.pt"
    if name.startswith(prefix) and name.endswith(suffix):
        middle = name[len(prefix):-len(suffix)]
        if middle.isdigit():
            return int(middle)
    return None


def emit_size(path):
    size = path.stat().st_size
    rel = path.relative_to(ROOT).as_posix()
    print(f"SIZE {size} {rel}")


def emit_kind(kind, paths, steps):
    print(f"COUNT {kind} {len(paths)}")
    for path in paths:
        emit_size(path)
    if steps:
        joined = ",".join(str(step) for step in sorted(set(steps)))
        print(f"STEPS {kind} {joined}")
    else:
        print(f"STEPS {kind} NONE")


def report_run(run_dir):
    rel = run_dir.relative_to(ROOT).as_posix()
    print(f"RUN {rel}")
    versions = run_dir / "versions.json"
    rime_csv = run_dir / "rime_update_metrics.csv"
    for label, path in (("versions.json", versions), ("rime_update_metrics.csv", rime_csv)):
        if path.is_file():
            print(f"COUNT {label} 1")
            emit_size(path)
        else:
            print(f"COUNT {label} 0")

    ckpt = run_dir / "checkpoints"
    pref_paths, pref_steps = [], []
    arch_paths, arch_steps = [], []
    reward = {member: [] for member in REWARD_MEMBERS}
    reward_steps = {member: [] for member in REWARD_MEMBERS}
    if ckpt.is_dir():
        for name in sorted(os.listdir(ckpt)):
            path = ckpt / name
            if not path.is_file():
                continue
            pref_step = step_from(name, "prefbuf")
            if pref_step is not None:
                pref_paths.append(path)
                pref_steps.append(pref_step)
                continue
            arch_step = step_from(name, "archive")
            if arch_step is not None:
                arch_paths.append(path)
                arch_steps.append(arch_step)
                continue
            for member in REWARD_MEMBERS:
                got = reward_step(name, member)
                if got is not None:
                    reward[member].append(path)
                    reward_steps[member].append(got)
                    break
    emit_kind("prefbuf", pref_paths, pref_steps)
    emit_kind("archive", arch_paths, arch_steps)
    for member in REWARD_MEMBERS:
        emit_kind(f"reward_model_{member}", reward[member], reward_steps[member])


def main():
    print("PHASE2_AUDIT_LISTING")
    for arm, tag, lo, hi in ARMS:
        print(f"ARM {arm} TAG {tag} SEEDS {lo}-{hi}")
        found = discover(tag, lo, hi)
        for seed in range(lo, hi + 1):
            runs = found[seed]
            if not runs:
                print(f"SEED {seed} MISSING")
                continue
            print(f"SEED {seed} NRUN {len(runs)}")
            for run_dir in runs:
                report_run(run_dir)


if __name__ == "__main__":
    main()
PY
