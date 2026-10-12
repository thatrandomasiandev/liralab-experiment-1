"""Policy generation with vLLM.

The policy config at the pinned revision has architecture
``Qwen2ForCausalLM``. The vLLM supported-models page lists that class.
The vLLM quickstart (fetched 2026-10-12) serves ``Qwen/Qwen2.5-1.5B-Instruct``
and shows ``LLM.chat`` plus ``SamplingParams(temperature=0.8, top_p=0.95)``.
``n`` is the number of completions per prompt. That field is not in the
quickstart snippet. Confirm it on the node if the installed vLLM rejects it.

This module imports vLLM only inside ``generate_pool``. Tests do not call it.
"""

from __future__ import annotations


def sampling_kwargs(n: int) -> dict[str, float | int]:
    """Quickstart temperature and top_p, plus the best-of-n pool size."""
    count = int(n)
    if count < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return {"temperature": 0.8, "top_p": 0.95, "n": count}


def generate_pool(model_path: str, prompts: list[str], n: int) -> list[list[str]]:
    """Chat-template completions. One inner list per prompt, length ``n``."""
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_path)
    params = SamplingParams(**sampling_kwargs(n))
    messages = [[{"role": "user", "content": prompt}] for prompt in prompts]
    outputs = llm.chat(messages, params)
    pool: list[list[str]] = []
    for output in outputs:
        pool.append([item.text for item in output.outputs])
    return pool
