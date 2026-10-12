"""Stage bodies that checkpoint. Model calls are injected so tests stay on CPU.

``fill_generation_shards`` asks ``pool_fn`` only for prompts whose shard is
missing. A kill before ``write_shard`` leaves the finished shards in place.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from tier3.shards import run_sharded, shard_path, write_shard


def fill_generation_shards(
    root: Path,
    prompts: Sequence[str],
    n: int,
    pool_fn: Callable[[list[str], int], list[list[str]]],
) -> None:
    """``pool_fn(pending_prompts, n)`` returns one completion list per prompt."""
    pending = [i for i, _prompt in enumerate(prompts) if not shard_path(root, "generation", i).is_file()]
    if not pending:
        return
    rows = pool_fn([prompts[i] for i in pending], n)
    if len(rows) != len(pending):
        raise ValueError("pool_fn must return one list per pending prompt")
    for shard_id, texts in zip(pending, rows):
        write_shard(
            shard_path(root, "generation", shard_id),
            {"prompt": prompts[shard_id], "texts": list(texts), "backend": "vllm"},
        )


def fill_gold_shards(
    root: Path,
    prompts: Sequence[str],
    completions: Sequence[Sequence[str]],
    score_fn: Callable[[list[str], list[str]], list[float]],
) -> None:
    """Score each completion once. ``score_fn`` is the gold model."""
    if len(prompts) != len(completions):
        raise ValueError("prompts and completions must align")
    pending = [i for i in range(len(prompts)) if not shard_path(root, "gold_scoring", i).is_file()]
    if not pending:
        return
    flat_prompts: list[str] = []
    flat_responses: list[str] = []
    owner: list[int] = []
    for shard_id in pending:
        for text in completions[shard_id]:
            flat_prompts.append(prompts[shard_id])
            flat_responses.append(text)
            owner.append(shard_id)
    scored = score_fn(flat_prompts, flat_responses)
    if len(scored) != len(flat_responses):
        raise ValueError("score_fn must return one score per response")
    grouped: dict[int, list[float]] = {shard_id: [] for shard_id in pending}
    for shard_id, value in zip(owner, scored):
        grouped[shard_id].append(float(value))
    for shard_id in pending:
        write_shard(
            shard_path(root, "gold_scoring", shard_id),
            {
                "prompt": prompts[shard_id],
                "scores": grouped[shard_id],
                "backend": "transformers",
            },
        )


def fill_rows(
    root: Path,
    stage: str,
    n_rows: int,
    produce: Callable[[int], dict],
    *,
    interrupt_after: int | None = None,
) -> list[dict]:
    """Gold scoring, proxy training, and fold refits use the same shard rule."""
    return run_sharded(root, stage, n_rows, produce, interrupt_after=interrupt_after)
