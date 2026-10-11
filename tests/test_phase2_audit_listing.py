"""The phase-2 listing prints names and sizes and does not read artifacts."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "phase2_audit_listing.sh"
FORBIDDEN = re.compile(
    r"\b(cat|sha256sum|shasum|md5sum|md5|scp|rsync|tar|xxd|od|base64)\b"
)


def _remote_python(script: str) -> str:
    marker = "<<'PY'\n"
    start = script.index(marker) + len(marker)
    end = script.rindex("\nPY\n")
    return script[start:end]


def test_listing_script_parses_and_has_no_content_readers():
    text = SCRIPT.read_text()
    assert "ssh discovery" in text
    assert FORBIDDEN.search(text) is None
    subprocess.check_call(["bash", "-n", str(SCRIPT)])
    remote = _remote_python(text)
    assert "open(" not in remote
    assert ".read(" not in remote
    compile(remote, str(SCRIPT), "exec")


def test_listing_prints_sizes_and_skips_outcome_files(tmp_path: Path):
    tag = "PEBBLE_phase2_control_m0.2_fb1000"
    run = (
        tmp_path
        / "BPref"
        / "exp"
        / "walker"
        / f"{tag}_init1000_unsup9000_seed21204"
    )
    ckpt = run / "checkpoints"
    ckpt.mkdir(parents=True)
    (run / "versions.json").write_text("{}\n")
    (run / "rime_update_metrics.csv").write_bytes(b"step,reward_epoch\n")
    (run / "train.csv").write_bytes(b"true_episode_reward\n1\n")
    (ckpt / "prefbuf_10000.npz").write_bytes(b"pref")
    (ckpt / "archive_30000.npz").write_bytes(b"arch-bytes")
    (ckpt / "reward_model_30000_0.pt").write_bytes(b"m0")
    (ckpt / "reward_model_30000_1.pt").write_bytes(b"m1")
    (ckpt / "reward_model_30000_2.pt").write_bytes(b"m2xx")
    (ckpt / "reward_model_30000_3.pt").write_bytes(b"extra-member")
    other = (
        tmp_path
        / "BPref"
        / "exp"
        / "walker"
        / "PEBBLE_phase2_rime_m0.2_fb1000_init1000_seed21154"
    )
    other.mkdir(parents=True)
    (other / "versions.json").write_text("not-in-range\n")

    remote = _remote_python(SCRIPT.read_text())
    env = os.environ.copy()
    env["PHASE2_AUDIT_ROOT"] = str(tmp_path)
    completed = subprocess.run(
        ["python3", "-c", remote],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    out = completed.stdout
    assert "train.csv" not in out
    assert "21154" not in out
    assert "SEED 21204 NRUN 1" in out
    assert "SEED 21205 MISSING" in out
    assert "SEED 21239 MISSING" in out
    assert "SEED 21240 MISSING" in out
    assert "COUNT prefbuf 1" in out
    assert "STEPS prefbuf 10000" in out
    assert "STEPS archive 30000" in out
    assert "STEPS reward_model_0 30000" in out
    assert "STEPS reward_model_2 30000" in out
    assert "extra-member" not in out
    assert "reward_model_30000_3.pt" not in out
    pref = ckpt / "prefbuf_10000.npz"
    rel = pref.relative_to(tmp_path).as_posix()
    assert f"SIZE {pref.stat().st_size} {rel}" in out
    assert f"SIZE {(ckpt / 'reward_model_30000_2.pt').stat().st_size} " in out


def test_remote_python_rejects_a_truncated_extract():
    with pytest.raises(ValueError):
        _remote_python("no heredoc here")
