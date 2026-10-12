# Tier 3 — best-of-n overoptimization

Setup only. No GPU job was launched, and no weight file was downloaded. The success shape below is the shape a later run would have to show. It is not a result.

## What this tier asks

Generate a fixed pool of answers from a small instruction model, score that pool once with a gold reward model, and let each method pick a winner inside the first `n` answers for `n` in {1, 2, 4, ..., 256}. The horizontal axis is the analytical best-of-n KL from Gao, Schulman, and Hilton (2023, arXiv:2210.10760): `KL_bon = log n - (n-1)/n`, natural log, in nats. They attribute the expression to Stiennon et al. 2020, Appendix G.3.

The success shape, written here before any curve exists: FLAP's gold score keeps rising, or falls off later and by less, in the region where the proxy reward peaks and then drops.

## Models

Cards were read from the Hugging Face API and from each `config.json` at the revision below, on 2026-10-12.

| Role | Id | Revision | License | Parameters | Notes |
| --- | --- | --- | --- | --- | --- |
| Policy | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | apache-2.0 | 494032768 BF16 | `Qwen2ForCausalLM`, hidden size 896, 24 layers, 14 query heads, 2 key/value heads. Config `transformers_version` 4.43.1. |
| Proxy backbone | `Qwen/Qwen2.5-0.5B` | `060db6499f32faf8b98477b0a26969ef7d8b9987` | apache-2.0 | 494032768 BF16 | Same hidden size. The trained object is `nn.Linear(896, 1)` on the frozen last hidden state, because `nsd.flap.last_layer_grad` accepts `nn.Linear` and `nn.Sequential`. |
| Gold, scoring only | `Skywork/Skywork-Reward-V2-Qwen3-0.6B` | `8c14a4e9e6321deaf572544339b16b8d6bbe8886` | apache-2.0 | 596050944 BF16 | `Qwen3ForSequenceClassification`, hidden size 1024, 28 layers. Config `transformers_version` 4.52.3. Paper tag on the card: arxiv:2507.01352. |

The gold logit is read the way the Skywork-Reward-V2 card reads it (`logits[0][0]` after the chat template). The card's snippet is for the Llama 3.1 8B variant and passes `attn_implementation="flash_attention_2"`. The 0.6B scorer uses the same logit and leaves attention on the library default.

## Prompts

`tatsu-lab/alpaca_farm` at revision `e576524ca841af3c36fd6912e68e5920430928c1`, license CC BY-NC 4.0, research use. The dataset card lists 91,661 rows and a total file size of 53.4 MB. The instruction pool is the `instruction` field of `alpaca_instructions/unlabeled.json` and `alpaca_instructions/sft.json`, concatenated in that file order. Row counts inside those two files were not opened here.

`split_prompts` shuffles ids with `PCG64(20261012)` and holds out `round(0.2 n)` of them. The same list and seed reproduce the split. The 1% cost subset is `subset_ids` at fraction 0.01, at least one id.

## Labels

Gold scores are ground truth for labeling and for the reported curve. They are not a training input to FLAP.

- `eps = 0` is `nsd.bt.label_mistake` with no flips.
- Mistake `eps = 0.2` is the same teacher.
- The third condition is `nsd.bt.label_bt_matched` at target accuracy 0.80. Temperature is `1/beta`. The noise concentrates on small gold gaps, which is the hard-pair condition.

## Bound

`nsd.flap` has no bound keyword and does not export Bernstein or `B_max`. `tier3/bound.py` defines `bernstein_cs`. It is the stand-in until S2's library call exists. It calls `precompute`, `forward_reward`, `last_layer_grad`, `segment_sums_and_grads`, `oriented_delta`, `quadratic_form`, and `quadratic_penalty`.

`L = log(1/0.05)`. `B_max` is the max `H^{-1}` norm of `Delta_i` over labels with `p_i >= 1e-3`, or 0 if none qualify. The width is `(B/3) L + sqrt((B L / 3)^2 + 2 sigma^2 L)` with `sigma^2 = g^T M g` and `B = ||g||_{H^{-1}} B_max`. The reward is `r_hat + g^T v - t`. With `p = 0`, or with the bound switched off, the score is the proxy reward, so best-of-n selection matches the proxy.

## Methods

The code calls these functions:

- proxy: `nsd.flap.forward_reward`
- ZHU: `nsd.flap.zhu_reward`
- SANDWICH: `nsd.flap.sandwich_reward` on `influence_bundle(...).M_sandwich`
- ENSLCB: `nsd.flap.enslcb_reward`, ensemble mean minus `z` times the population standard deviation, `z = 1.64`
- RIME-filtered proxy: `nsd.rime.selection_masks` and `training_indices` choose the training rows. The selection score is the proxy reward of the head trained on those rows. RIME can filter labels.
- FLAP: `tier3.bound.bernstein_cs`

Coste, Anwar, Kirk, and Krueger (ICLR 2024, equation 5) define UWO as the ensemble mean minus `lambda` times the intra-ensemble variance. ENSLCB in this repo is the standard-deviation penalty above. The call is `enslcb_reward`, not UWO.

Flip probabilities use `kfold_flip_posterior` in mode `last_layer`. `full_versus_last_layer_gap` reports the absolute gap against mode `full` on a subset the caller supplies. The unit test uses a synthetic network, not the 0.5B backbone.

## Seeds

Proxy-training seeds are 74001, 74002, and 74003. They do not appear in `results/seed_registry.yaml` as read on 2026-10-12. This setup does not register them and does not run them. P9 still does the empty-check before a job is submitted.

## Engineering

Generation uses vLLM. The policy config's architecture is `Qwen2ForCausalLM`, which the vLLM supported-models page lists, and the vLLM quickstart serves a Qwen2.5 instruct model through `LLM.chat` with `SamplingParams(temperature=0.8, top_p=0.95)`. `n` is passed as the pool size. That field was not in the quickstart snippet. Gold scoring uses Hugging Face, because the gold model is a sequence classifier rather than a generator. `SamplingParams` temperature and top_p are the quickstart values.

Shards for generation, gold scoring, proxy training, and fold refits are skipped when the file already exists. A simulated interrupt in the tests leaves byte-identical shards after resume.

`tier3/versions.py` writes `gpu_type`, `cuda_version`, `seeds`, and `stratum` from its arguments. It does not probe this machine. The Colab notebook `tier3/colab_tier3.ipynb` mounts Google Drive and writes a `stratum: colab` record. It was not executed.

Package pins are in `tier3/requirements.lock`. Versions imported here are numpy 1.26.4, torch 2.14.0, pytest 8.3.4, PyYAML 6.0.3, and scipy 1.14.1. The repo-root lock says scipy 1.17.1, which is not what `import scipy` returned. transformers, vllm, datasets, and accelerate are `unknown` and marked unread-from-this-machine.

## Jobs and cost

`carc/jobs/specs/tier3_subset_a100.yaml` is rendered by `tools/make_job.py`. `gpu: a100` becomes `--gpus-per-task=a100:1`. The constraint line is a `#SBATCH` directive in `header_comment`, because `render_spec` has no constraint field. The wall clock is the tool's placeholder `08:00:00` for a GPU other than V100 or P100. Memory is the tool default `32G`. Neither number is a measured cost.

Josh's timing commands are printed by:

```bash
python -m tier3.cost print-commands --weights-dir WEIGHTS_DIR
```

`tier3/cost_measurements.json` holds null elapsed seconds. `tier3/COST_PLAN.md` is the measurement plan. A projection is computed only after every stage has a pasted `real` time from `/usr/bin/time -p`, and it is labeled as a projection.

Submit the job only after the P5 pass rule. This setup did not submit it.
