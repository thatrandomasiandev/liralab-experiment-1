"""Checkpointed shards for generation, gold scoring, proxy training, and fold refits.

A shard that is already on disk is not recomputed. ``interrupt_after`` raises
once that many new shards have been written, which is the simulated kill.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

STAGES = ("generation", "gold_scoring", "proxy_training", "fold_refits")


def shard_path(root: Path, stage: str, shard_id: int) -> Path:
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage}")
    return Path(root) / stage / f"{int(shard_id):05d}.json"


def write_shard(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    tmp.replace(path)


def run_sharded(
    root: Path,
    stage: str,
    n_shards: int,
    produce: Callable[[int], dict],
    *,
    interrupt_after: int | None = None,
) -> list[dict]:
    """Write missing shards. Existing shard bytes are left untouched."""
    count = int(n_shards)
    if count < 1:
        raise ValueError(f"n_shards must be >= 1, got {n_shards}")
    written = 0
    for shard_id in range(count):
        path = shard_path(root, stage, shard_id)
        if path.is_file():
            continue
        write_shard(path, produce(shard_id))
        written += 1
        if interrupt_after is not None and written >= int(interrupt_after):
            raise RuntimeError("simulated interruption")
    return [json.loads(shard_path(root, stage, i).read_text()) for i in range(count)]
