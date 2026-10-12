"""Model cards recorded from pages opened on 2026-10-12. No weights are downloaded here."""

from __future__ import annotations

# Planned proxy-training seeds. Absent from results/seed_registry.yaml on this
# date. Not registered, not run. P9 still owns the empty-check before any job.
PROXY_SEEDS = (74001, 74002, 74003)

POLICY = {
    "role": "policy",
    "id": "Qwen/Qwen2.5-0.5B-Instruct",
    "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
    "license": "apache-2.0",
    "parameters": 494032768,
    "hidden_size": 896,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "architecture": "Qwen2ForCausalLM",
    "torch_dtype": "bfloat16",
    "config_transformers_version": "4.43.1",
    "source": "https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct",
    "config_source": (
        "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/"
        "7ae557604adf67be50417f59c2c2f167def9a775/config.json"
    ),
}

PROXY_BACKBONE = {
    "role": "proxy_backbone",
    "id": "Qwen/Qwen2.5-0.5B",
    "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
    "license": "apache-2.0",
    "parameters": 494032768,
    "hidden_size": 896,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "architecture": "Qwen2ForCausalLM",
    "torch_dtype": "bfloat16",
    "config_transformers_version": "4.40.1",
    "scalar_head": "nn.Linear(896, 1) on the frozen last hidden state",
    "source": "https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B",
    "config_source": (
        "https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/"
        "060db6499f32faf8b98477b0a26969ef7d8b9987/config.json"
    ),
}

GOLD = {
    "role": "gold_reward_scoring_only",
    "id": "Skywork/Skywork-Reward-V2-Qwen3-0.6B",
    "revision": "8c14a4e9e6321deaf572544339b16b8d6bbe8886",
    "license": "apache-2.0",
    "parameters": 596050944,
    "hidden_size": 1024,
    "num_hidden_layers": 28,
    "architecture": "Qwen3ForSequenceClassification",
    "torch_dtype": "bfloat16",
    "config_transformers_version": "4.52.3",
    "paper": "arxiv:2507.01352",
    "source": "https://huggingface.co/api/models/Skywork/Skywork-Reward-V2-Qwen3-0.6B",
    "config_source": (
        "https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-0.6B/resolve/"
        "8c14a4e9e6321deaf572544339b16b8d6bbe8886/config.json"
    ),
}

PROMPTS = {
    "id": "tatsu-lab/alpaca_farm",
    "revision": "e576524ca841af3c36fd6912e68e5920430928c1",
    "license": "cc-by-nc-4.0",
    "use": "research only",
    "card_rows": 91661,
    "card_file_size": "53.4 MB",
    "source": "https://huggingface.co/api/datasets/tatsu-lab/alpaca_farm",
    "files": (
        "alpaca_instructions/unlabeled.json",
        "alpaca_instructions/sft.json",
    ),
}

# vLLM quickstart (fetched 2026-10-12) serves a Qwen2.5 instruct model and
# shows LLM.chat. The supported-models table lists Qwen2ForCausalLM.
GENERATION_BACKEND = "vllm"
GOLD_SCORE_BACKEND = "transformers"
SPLIT_SEED = 20261012
EVAL_FRACTION = 0.2
SUBSET_FRACTION = 0.01
MISTAKE_EPS = 0.2
BT_TARGET_ACC = 0.8
BON_N = (1, 2, 4, 8, 16, 32, 64, 128, 256)
POOL_N = 256
