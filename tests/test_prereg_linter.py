"""Per-document pre-registration clock.

These tests build a fake run tree. They do not read BPref/exp.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_prereg", ROOT / "tools" / "check_prereg.py")
check_prereg = importlib.util.module_from_spec(spec)
sys.modules["check_prereg"] = check_prereg
spec.loader.exec_module(check_prereg)

COMMIT_BEFORE = datetime.fromisoformat("2026-09-28T12:00:00-07:00")
COMMIT_AFTER = datetime.fromisoformat("2026-09-30T10:00:00-07:00")
RUN_START = datetime.fromisoformat("2026-09-28T19:00:00-07:00")
MANIFEST_REL = "results/review/FAKE_MANIFEST.sha256"
DECL = """## Data-present declaration

The data existed before this document was committed.
Who could have seen what: anyone with the checkout could have seen the input file.
The analysis is forbidden to read the payload array.
The lock manifest is results/review/FAKE_MANIFEST.sha256.
"""


def _tree(tmp_path: Path) -> tuple[Path, Path]:
    run = tmp_path / "BPref" / "exp" / "job" / "PEBBLE_nullspace_phase1_m0.2_seed1"
    ckpt = run / "checkpoints"
    ckpt.mkdir(parents=True)
    target = ckpt / "reward_model_190000_0.pt"
    target.write_bytes(b"frozen-weights")
    (run / "versions.json").write_text('{"start": "2026-09-28T19:00:00-07:00", "seed": 1}\n')
    return run, target


def _manifest(root: Path, target: Path, digest: str | None = None) -> Path:
    rel = target.resolve().relative_to(root.resolve()).as_posix()
    recorded = digest if digest is not None else check_prereg.sha256_file(target)
    path = root / MANIFEST_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{recorded}  {rel}\n")
    return path


def _assess(root: Path, target: Path, committed, declaration: str) -> check_prereg.DocResult:
    rel = target.resolve().relative_to(root.resolve()).as_posix()
    return check_prereg.assess_document(
        doc_label="results/FAKE_PREREG.md",
        committed_at=committed,
        earliest=RUN_START,
        earliest_run=target.parent.parent.name + " via start",
        declaration=declaration,
        manifest_path=(root / MANIFEST_REL) if declaration else None,
        expected_inputs={rel} if declaration else set(),
        root=root,
    )


def test_document_committed_before_data_passes(tmp_path: Path):
    _, target = _tree(tmp_path)
    result = _assess(tmp_path, target, COMMIT_BEFORE, declaration="")
    assert result.ok, result.messages


def test_versions_mtime_is_outcome_blind_fallback_when_start_is_absent(tmp_path: Path):
    run, _ = _tree(tmp_path)
    versions = run / "versions.json"
    versions.write_text('{"seed": 1}\n')
    os.utime(versions, (RUN_START.timestamp(), RUN_START.timestamp()))

    observed, source = check_prereg.run_start(run)

    assert observed == RUN_START
    assert source == "versions.json mtime"


def test_document_committed_after_data_without_declaration_fails(tmp_path: Path):
    _, target = _tree(tmp_path)
    result = _assess(tmp_path, target, COMMIT_AFTER, declaration="No declaration here.\n")
    assert not result.ok
    assert any("Data-present declaration" in msg for msg in result.messages)


def test_document_committed_after_data_with_declaration_and_manifest_passes(tmp_path: Path):
    _, target = _tree(tmp_path)
    _manifest(tmp_path, target)
    result = _assess(tmp_path, target, COMMIT_AFTER, declaration=DECL)
    assert result.ok, result.messages


def test_manifest_hash_mismatch_fails(tmp_path: Path):
    _, target = _tree(tmp_path)
    _manifest(tmp_path, target)
    target.write_bytes(b"weights-changed-after-lock")
    result = _assess(tmp_path, target, COMMIT_AFTER, declaration=DECL)
    assert not result.ok
    assert any("hash mismatch" in msg for msg in result.messages)
