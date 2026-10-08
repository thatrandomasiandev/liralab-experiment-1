"""SHIPPED_COMMIT is the git_hash of an archive that has no .git."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "BPref"))

import train_PEBBLE  # noqa: E402

TOKEN = "ab" * 20


class _Cfg:
    seed = 1
    deterministic = False


def test_versions_records_shipped_commit_without_git(tmp_path, monkeypatch):
    root = tmp_path / "norepo"
    root.mkdir()
    (root / "SHIPPED_COMMIT").write_text(TOKEN + "\n", encoding="utf-8")
    work = tmp_path / "run"
    work.mkdir()
    monkeypatch.setattr(train_PEBBLE, "_repo_root", lambda: str(root))
    train_PEBBLE._write_versions_json(str(work), _Cfg())
    info = json.loads((work / "versions.json").read_text(encoding="utf-8"))
    assert info["git_hash"] == TOKEN


def test_versions_records_null_when_neither_source_exists(tmp_path, monkeypatch):
    root = tmp_path / "empty"
    root.mkdir()
    work = tmp_path / "run"
    work.mkdir()
    monkeypatch.setattr(train_PEBBLE, "_repo_root", lambda: str(root))
    train_PEBBLE._write_versions_json(str(work), _Cfg())
    info = json.loads((work / "versions.json").read_text(encoding="utf-8"))
    assert info["git_hash"] is None


def test_shipped_commit_wins_over_rev_parse(tmp_path):
    repo = tmp_path / "checkout"
    repo.mkdir()
    (repo / "f").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "f"], cwd=repo, check=True, capture_output=True)
    env = os.environ.copy()
    env["GIT_AUTHOR_NAME"] = "test"
    env["GIT_AUTHOR_EMAIL"] = "test@example.com"
    env["GIT_COMMITTER_NAME"] = "test"
    env["GIT_COMMITTER_EMAIL"] = "test@example.com"
    subprocess.run(
        ["git", "commit", "-m", "t"],
        cwd=repo,
        check=True,
        capture_output=True,
        env=env,
    )
    (repo / "SHIPPED_COMMIT").write_text(TOKEN + "\n", encoding="utf-8")
    assert train_PEBBLE._resolve_git_hash(str(repo)) == TOKEN
