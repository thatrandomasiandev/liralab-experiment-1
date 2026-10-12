"""Gold scores. Scoring only. The logits are not a training target.

The Skywork-Reward-V2 model card's transformers example reads
``logits[0][0]`` after ``apply_chat_template``. The published snippet is
for ``Skywork-Reward-V2-Llama-3.1-8B`` and passes
``attn_implementation="flash_attention_2"``. This function uses the same
logit read on the 0.6B checkpoint and leaves attention on the library
default, so a missing flash-attn package does not change the score definition.

Imported only when ``score_texts`` runs. Tests do not call it.
"""

from __future__ import annotations


def score_texts(model_path: str, prompts: list[str], responses: list[str]) -> list[float]:
    """One gold scalar per ``(prompt, response)`` pair. Same length required."""
    if len(prompts) != len(responses):
        raise ValueError("prompts and responses must be the same length")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=1,
        torch_dtype=torch.bfloat16,
    )
    model.eval()
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    scores: list[float] = []
    for prompt, response in zip(prompts, responses):
        conversation = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
        formatted = tokenizer.apply_chat_template(conversation, tokenize=False)
        if tokenizer.bos_token is not None and formatted.startswith(tokenizer.bos_token):
            formatted = formatted[len(tokenizer.bos_token) :]
        tokens = tokenizer(formatted, return_tensors="pt").to(device)
        with torch.no_grad():
            logit = model(**tokens).logits[0][0]
        scores.append(float(logit.item()))
    return scores
