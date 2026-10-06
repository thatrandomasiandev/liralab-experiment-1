"""The replica sandbox contains only allowlisted files."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from replica_sandbox import ReplicaSandboxError, build_sandbox  # noqa: E402


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    keep = repo / "keep"
    keep.mkdir(parents=True)
    (keep / "ok.txt").write_text("yes", encoding="utf-8")
    (keep / "secret.txt").write_text("forbidden-bytes", encoding="utf-8")
    (repo / "secret.txt").write_text("also-forbidden", encoding="utf-8")
    return repo


def test_forbidden_file_is_absent(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    dest = tmp_path / "outside" / "sandbox"
    manifest_path = build_sandbox(repo, dest, ["keep/ok.txt"])
    assert (dest / "keep" / "ok.txt").read_text(encoding="utf-8") == "yes"
    assert not (dest / "secret.txt").exists()
    assert not (dest / "keep" / "secret.txt").exists()
    copied = [
        path
        for path in dest.rglob("*")
        if path.is_file() and path.name != "SANDBOX_MANIFEST.json"
    ]
    assert copied == [dest / "keep" / "ok.txt"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["files"] == [
        {
            "relative_path": "keep/ok.txt",
            "sha256": hashlib.sha256(b"yes").hexdigest(),
            "bytes": 3,
            "kind": "copy",
        }
    ]
    assert manifest["n_files"] == 1


def test_name_listing_does_not_copy_forbidden_bytes(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    dest = tmp_path / "sandbox"
    build_sandbox(
        repo,
        dest,
        ["keep/ok.txt"],
        name_listings=[("keep", "keep/RUN_DIRECTORY_LISTING.txt")],
    )
    assert not (dest / "keep" / "secret.txt").exists()
    names = (dest / "keep" / "RUN_DIRECTORY_LISTING.txt").read_text(encoding="utf-8").splitlines()
    assert names == ["ok.txt", "secret.txt"]
    present = b"".join(path.read_bytes() for path in dest.rglob("*") if path.is_file())
    assert b"forbidden-bytes" not in present
    assert b"also-forbidden" not in present


def test_destination_inside_repo_is_refused_before_copy(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    dest = repo / "scratch"
    with pytest.raises(ReplicaSandboxError, match="inside the repo"):
        build_sandbox(repo, dest, ["keep/ok.txt"])
    assert not dest.exists()


def test_unmatched_pattern_refuses_and_creates_nothing(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    dest = tmp_path / "sandbox"
    with pytest.raises(ReplicaSandboxError, match="matched no files"):
        build_sandbox(repo, dest, ["keep/missing.txt"])
    assert not dest.exists()
