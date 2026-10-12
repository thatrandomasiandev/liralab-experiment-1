"""The prompt split is a function of the seed and the id list."""

from __future__ import annotations

from tier3.models import SPLIT_SEED
from tier3.prompts import split_prompts, subset_ids


def test_split_is_stable_and_exhaustive():
    ids = [f"instruction-{i}" for i in range(40)]
    train_a, eval_a = split_prompts(ids)
    train_b, eval_b = split_prompts(ids, seed=SPLIT_SEED)
    assert train_a == train_b
    assert eval_a == eval_b
    assert set(train_a).isdisjoint(eval_a)
    assert set(train_a) | set(eval_a) == set(ids)
    assert len(eval_a) == round(40 * 0.2)


def test_a_different_seed_moves_the_split():
    ids = [f"instruction-{i}" for i in range(40)]
    assert split_prompts(ids, seed=1) != split_prompts(ids, seed=2)


def test_one_percent_subset_is_stable():
    ids = [f"instruction-{i}" for i in range(50)]
    assert subset_ids(ids, 0.01) == subset_ids(ids, 0.01)
    assert len(subset_ids(ids, 0.01)) == 1
