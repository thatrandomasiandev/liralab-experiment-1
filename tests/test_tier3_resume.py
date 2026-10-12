"""A simulated kill leaves shard bytes that a second pass does not rewrite."""

from __future__ import annotations

import json

import pytest

from tier3.shards import STAGES, run_sharded
from tier3.stages import fill_generation_shards, fill_gold_shards


def _produce(shard_id: int) -> dict:
    return {"shard": shard_id, "value": shard_id * 17 + 3}


def test_resume_matches_an_uninterrupted_stage(tmp_path):
    full = tmp_path / "full"
    partial = tmp_path / "partial"
    run_sharded(full, "generation", 5, _produce)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_sharded(partial, "generation", 5, _produce, interrupt_after=2)
    calls: list[int] = []

    def counting(shard_id: int) -> dict:
        calls.append(shard_id)
        return _produce(shard_id)

    run_sharded(partial, "generation", 5, counting)
    assert calls == [2, 3, 4]
    for shard_id in range(5):
        name = f"{shard_id:05d}.json"
        assert (full / "generation" / name).read_bytes() == (partial / "generation" / name).read_bytes()


def test_each_stage_name_is_accepted(tmp_path):
    for stage in STAGES:
        run_sharded(tmp_path / stage, stage, 1, _produce)
        payload = json.loads((tmp_path / stage / stage / "00000.json").read_text())
        assert payload["shard"] == 0


def test_generation_rewrite_skips_finished_prompts(tmp_path):
    prompts = ["a", "b", "c"]
    calls: list[list[str]] = []

    def pool(pending: list[str], n: int) -> list[list[str]]:
        calls.append(list(pending))
        return [[f"{prompt}-{i}" for i in range(n)] for prompt in pending]

    fill_generation_shards(tmp_path, prompts, 2, pool)
    before = (tmp_path / "generation" / "00000.json").read_bytes()
    (tmp_path / "generation" / "00001.json").unlink()
    fill_generation_shards(tmp_path, prompts, 2, pool)
    assert calls == [["a", "b", "c"], ["b"]]
    assert (tmp_path / "generation" / "00000.json").read_bytes() == before


def test_gold_scores_are_written_once(tmp_path):
    calls = {"n": 0}

    def score(prompts: list[str], responses: list[str]) -> list[float]:
        calls["n"] += 1
        return [float(len(text)) for text in responses]

    prompts = ["p0", "p1"]
    completions = [["aa", "bbb"], ["c"]]
    fill_gold_shards(tmp_path, prompts, completions, score)
    fill_gold_shards(tmp_path, prompts, completions, score)
    assert calls["n"] == 1
    saved = json.loads((tmp_path / "gold_scoring" / "00000.json").read_text())
    assert saved["scores"] == [2.0, 3.0]
