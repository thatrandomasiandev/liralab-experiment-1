# RIME specification (implementation lock)

**Status:** locked before code. The training flag is not implemented in this commit.  
**Method:** Cheng, Xiong, Dai, Miao, Lv, and Wang, “RIME: Robust Preference-based Reinforcement Learning with Noisy Preferences,” ICML 2024, PMLR 235, pp. 8229–8247.  
**Paper read:** PMLR camera-ready `cheng24k.pdf` (https://raw.githubusercontent.com/mlresearch/v235/main/assets/cheng24k/cheng24k.pdf). Equation numbers below are the numbers printed in that PDF.  
**Code read:** https://github.com/CJReinforce/RIME_ICML2024 at commit cloned 2026-10-02 (`main`). File and line numbers refer to that tree.  
**Rule:** where the paper and the official code disagree, implement the code and record the disagreement here. This repository’s PEBBLE loop is unchanged when `rime=false`.

RIME, in this repo, is an opt-in modification of the reward-model update inside B-Pref PEBBLE. It is not a claim that we invented the method.

---

## 0. What is in scope

| Piece | Where it will live | Source of the behavior |
| --- | --- | --- |
| Thresholds, masks, KL-style score, running stats, warm-start targets, warmup multiplier | `nsd/rime.py` (pure NumPy) | Official code, cited below |
| Discriminator inside the reward-model update | `BPref/reward_model.py`, only if `rime=true` | `reward_model_RIME.py` `train_reward` |
| Unsupervised reward-model fit, no critic reset, warmup schedule, logging | `BPref/train_PEBBLE.py` and `BPref/agent/sac.py`, only if `rime=true` | `train_RIME.py`, `agent/sac_RIME.py` |
| Flag and locomotion defaults | `BPref/config/train_PEBBLE.yaml` | `run_parallel.sh` locomotion branch + `train_RIME.py` |

Out of scope: Meta-World architecture (hidden size 256, depth 3, batch 512), the human labeller, SURF / RUNE / MRN, and any CARC submission.

---

## 1. Sample-selection discriminator

### 1.1 Score that the code calls “KL”

For each stored pair, each ensemble member produces a length-2 vector of summed segment rewards. The code stacks `softmax` over the last dimension and averages those probabilities across the ensemble (`reward_model_RIME.py` 59–73):

```text
predict = mean_member softmax([sum_t r_hat_m(σ0), sum_t r_hat_m(σ1)])
```

The hard or soft annotation `target` is built in `reward_model_RIME.py` 74–82:

- If `label_margin > 0` or `teacher_eps_equal > 0`: one-hot of `clamp(label, min=0)`, except label `-1` which becomes `(0.5, 0.5)`.
- Otherwise: one-hot of the stored label.

The scalar used for selection (`reward_model_RIME.py` 84) is

```text
s = sum_c ( - target_c * log predict_c )
```

That is the cross-entropy `H(target, predict)`, not `D_KL(target || predict) = H(target, predict) - H(target)`.

**Discrepancy D1.** Paper Eq. (4), Eq. (5), Eq. (6), and Eq. (7) write `D_KL(ỹ || P_ψ)`. For a one-hot Mistake label, `H(ỹ) = 0`, so the two numbers match. For an equal label `(0.5, 0.5)`, the code is larger than the KL by `ln 2`. We implement the code’s cross-entropy. Walker Mistake labels are in `{0, 1}`, so the numerical gap is idle on the planned arm.

### 1.2 Lower threshold

Paper Eq. (5), Section 4.1:

```text
τ_lower = -ln ρ + α ρ + β_t * s_KL
```

with `ρ` the maximum cross-entropy on trustworthy samples from the last update, and `s_KL` the standard deviation of that score.

Code (`reward_model_RIME.py` 86–93, `utils.py` `RunningMeanStd` 195–227):

```text
ρ ← KL_div.max          # previous value, see §1.4
base = -log(ρ + 1e-8) + α * ρ
if threshold_variance == 'kl':
    uncertainty = min(β_t * KL_div.var, 3.0)
else:  # 'prob'
    uncertainty = β_t * std(predict[:, 0])   # one scalar for the whole buffer
τ_lower = base + uncertainty
trust = { i | s_i < τ_lower }               # strict
```

`1e-8` is the additive constant on line 88. The cap `3.0` is the second argument of `min` on line 92. The `'prob'` branch is not capped. Locomotion runs set `threshold_variance='kl'` (`run_parallel.sh` 103).

**Discrepancy D2.** The code multiplies `β_t` by `RunningMeanStd.var` (the second-moment statistic maintained in `utils.py` 220–223), not by a standard deviation. It then caps that product at 3. Paper Eq. (5) has neither the variance substitution nor the cap. We implement the code, including the cap, on the `'kl'` path.

**Discrepancy D3.** The `'prob'` uncertainty is the unbiased standard deviation of the buffer’s class-0 probabilities, one number for every pair (`predict_label[:, 0].std(0)`, line 90). Appendix E’s disagreement ablation is the standard deviation of `P_ψ[σ0 ≻ σ1]` across ensemble members, which would be sample-wise. We implement line 90 if the variance mode is `'prob'`. The locomotion default does not use it.

### 1.3 Upper threshold, flip, and exclusion

Paper Eq. (7) and Table 14:

```text
τ_upper = 3 ln(10)
D_f = { pairs with D_KL > τ_upper }, label replaced by 1 - ỹ
```

Code (`reward_model_RIME.py` 26, 96–116, 176–178; `train_RIME.py` 38 and 43):

```text
flipping_tau = 0.001
τ_upper = -log(flipping_tau)          # natural log; equals 3 ln(10) = ln(1000)
flip = { i | s_i > τ_upper }           # strict
```

`3 * ln(10) = 6.907755278982138` and `-log(0.001) = 6.907755278982137`. The last bit differs. We implement `-log(0.001)`.

Selection (`reward_model_RIME.py` 104–115), with both `trust_sample` and `label_flipping` left at their defaults `True`:

1. Write `buffer_label[flip] ← 1 - buffer_label[flip]` before any gradient step.
2. Training index = `concatenate(trust_index, flip_index)`.
3. After the epoch, write the flipped entries back (lines 176–178).

**Partition we log** (a pair is in exactly one of kept / flipped-only / excluded, and overlap is also reported):

| Set | Rule | Training label |
| --- | --- | --- |
| kept | `s < τ_lower` and not `s > τ_upper` | original, once |
| flipped | `s > τ_upper` | reversed |
| excluded | not kept and not flipped | dropped |
| overlap | in both trust and flip | reversed, and the index is duplicated |

**Discrepancy D4.** Paper Eq. (8) trains on the union `D_t ∪ D_f` with the original label on `D_t` and the reversed label on `D_f`. The code concatenates the index arrays after the in-place flip, so an overlapping pair is trained twice, both times on the reversed label. A pair with `τ_lower ≤ s ≤ τ_upper` is in neither set and is excluded. We implement the concatenation.

**Discrepancy D5.** Algorithm 1 lines 19–22 apply the thresholds once per query session. The code applies them on every call to `train_reward`, and `learn_reward` calls that up to `reward_update` times per session (`train_RIME.py` 174–179). We do the same: one discriminator pass per reward-model update.

On the first update, `τ_lower ≈ 21.42` sits above `τ_upper ≈ 6.91`, so the excluded band is empty. A score between those two numbers is overlap: trusted and flipped. Exclusion appears only after `τ_lower` falls to or below `τ_upper`.

Empty training set: the official loop divides accuracy by `total` (line 180) and would hit division by zero. We skip the optimizer step, record kept/flipped/excluded, and still advance the schedule and `update_step`. That guard is not in the official file.

Empty trust set: `RunningMeanStd.update` on a length-0 array is `np.mean` of an empty slice. We skip the statistics update in that case. That guard is not in the official file.

### 1.4 Statistics that feed ρ and the variance

`KL_div = RunningMeanStd(mode='fixed', lr=0.1)` (`reward_model_RIME.py` 35; `utils.py` 195–227).

Initial state: `mean = 0`, `var = 1` (the constructor argument `std=1.0` is stored in `.var`, line 198), `max = 0`, `count = 0`.

On the trust scores only, after the masks are computed and before the gradient step (lines 101–102):

```text
batch_mean = mean(data)
batch_var  = var(data)          # NumPy population variance, ddof=0
delta = batch_mean - mean
total = count + batch_count
mean ← mean + delta * 0.1
max  ← max + (max(data) - max) * 0.1
var  ← (var * count + batch_var * batch_count
        + delta^2 * count * batch_count / total) / total
count ← total
```

The threshold on this update uses the statistics from before this assignment. The first update therefore sees `ρ = 0`, `var = 1`.

Worked first-update numbers with the locomotion defaults `α = 0.5`, `β_0 = 3`:

```text
base = -log(0 + 1e-8) + 0.5 * 0 = 18.420680743952367
uncertainty = min(3 * 1, 3) = 3
τ_lower = 21.420680743952367
τ_upper = 6.907755278982137
```

Worked statistics update on scores `[1, 3]` from the initial state: `mean → 0.2`, `var → 1`, `max → 0.3`, `count → 2`.

**Discrepancy D6.** Algorithm 1 line 13 sets `ρ = ∞`, and line 24 replaces it with the maximum KL on `D_t ∪ D_f` after the reward update. Section 4.1 says `ρ` is the maximum cross-entropy on trustworthy samples from the last update. The code is an exponential moving maximum (`lr = 0.1`) of the cross-entropy on the trust set only, read before the gradient step, starting at 0 rather than `∞`. We implement the code. The first threshold is therefore loose (`τ_lower ≈ 21.42`), not infinite.

### 1.5 β schedule

Paper Section 4.1 (the sentence after Eq. (5)) and Appendix E:

```text
β_t = max(β_min, β_max - k t)
```

Table 14: `α = 0.5`, `β_min = 1`, `β_max = 3`, `k = 1/30` on DMControl and `k = 1/300` on Meta-World. `t` counts reward-model updates (Appendix E: about 150–200 epochs on Walker).

Code (`reward_model_RIME.py` 50–51; `train_RIME.py` 35–43):

```text
k_code = 600 if 'metaworld' in env else 60
β(t) = max(β_min, β_init - (β_init - β_min) / k_code * t)
```

`t` is `update_step`, incremented once per `train_reward` return (line 181), starting at 0.

With `β_init = 3`, `β_min = 1`, `k_code = 60`:

```text
β(t) = max(1, 3 - t/30)
```

which is the paper’s `max(1, 3 - (1/30) t)`. Worked values: `β(0) = 3`, `β(30) = 2`, `β(60) = 1`, `β(90) = 1`.

**Discrepancy D7.** The paper’s `k` and the code’s `k` are different symbols. They agree on Walker only because `(3 - 1) / 60 = 1/30`. `config/RIME.py` 29–34 defaults `α = 1.0`, `β_init = 2.0`, `β_min = 0.1`, which would not match Table 14 and are not what `run_parallel.sh` passes. We implement `get_threshold_beta` and the locomotion launch values, not the `RIMEConfig` fallbacks.

---

## 2. Preference loss on the selected pairs

`reward_model_RIME.py` 125–174. One Adam step per mini-batch. The mini-batch size is the existing `train_batch_size` (128 in this repo’s `RewardModel`). Each ensemble member has its own permutation of the training index (lines 118–120).

- If `label_margin > 0` or `teacher_eps_equal > 0`: the soft target in lines 153–160 (`label_target` on the annotated class, plus `label_margin`, and `0.5` where the label is `-1`), optimized with `softXEnt_loss`.
- Otherwise: `CrossEntropyLoss` on the integer label (line 162).

The Walker arm uses `label_margin = 0` and `teacher_eps_equal = 0`, so the second branch runs.

After the mini-batches: restore flipped labels, `lr_schedule.step()` once, `update_step += 1`.

Early stop inside a query session (`train_RIME.py` 182–184), which differs from this repo’s current PEBBLE stop (`train_PEBBLE.py`, stop when mean accuracy `> 0.97`):

```text
if mean_ensemble_acc > 0.98 and epoch > least_reward_update:
    break
```

`epoch` is the zero-based index of the `train_reward` call inside `learn_reward`. Locomotion `least_reward_update = 15` (`run_parallel.sh` 103), so the stop cannot fire before the 17th call (`epoch` 16). `reward_update = 50` caps the session (`run_parallel.sh` 103). We use this stop only when `rime=true`.

**Discrepancy D8.** `config/RIME.py` 13 defaults `least_reward_update = 5`. The shell overrides locomotion to 15. We use 15.

---

## 3. Learning-rate warmup

`train_RIME.py` 77 and 268; `reward_model_RIME.py` 47–48. The schedule is Hugging Face Transformers 4.32.0 `get_constant_schedule_with_warmup` (`conda_env.yaml` pins `transformers==4.32.0`). The lambda in `transformers/optimization.py` at tag `v4.32.0` is:

```text
if current_step < num_warmup_steps:
    multiplier = current_step / max(1, num_warmup_steps)
else:
    multiplier = 1
```

wrapped in `torch.optim.lr_scheduler.LambdaLR` with `last_epoch=-1`. `LambdaLR` applies the lambda at step 0 on construction, so the first `train_reward` runs at learning rate 0. Each later `train_reward` calls `scheduler.step()` once (line 174), not once per mini-batch.

```text
num_warmup_steps = int(1/3 * max_feedback / reward_batch * least_reward_update + 0.5)
```

For the locomotion launch (`max_feedback = 1000`, `reward_batch = 100`, `least_reward_update = 15`) this is `int(50.5) = 50`. Worked multipliers at warmup 50: step 0 → 0, step 1 → 0.02, step 25 → 0.5, step 50 → 1.

The schedule is created at the pretrain-to-online boundary (`train_RIME.py` 268), after the unsupervised fit. Unsupervised Adam steps use the raw reward learning rate.

We copy this lambda into `nsd/rime.py` and attach it with `LambdaLR`. We do not import `transformers`.

---

## 4. Reward-model warm start

### 4.1 What the paper states

Section 4.2, Eq. (9) and Eq. (10), Table 14 `δ = 1e-8`:

```text
r_norm(s) = clip( (r_int(s) - mean) / (3 σ) , -1+δ, 1-δ )
L = E[ (1/2) (r_hat(s, a) - r_norm(s))^2 ]
```

`r_int` is the k-nearest-neighbor state entropy, Eq. (3): `log(||s - s_{k-NN}||)`. Algorithm 1 lines 7–10 and 24 say the reward model is fit to that normalized intrinsic reward on every pre-training gradient step, and the Q-network is kept.

### 4.2 What the code does for the reward model

`train_RIME.py` 314–336, during `num_seed_steps < step < num_seed_steps + num_unsup_steps`, after `agent.update_state_ent`:

Five times per environment step:

1. Draw a fresh `sample_state_ent` batch (this consumes the replay buffer’s NumPy RNG).
2. `state_entropy = compute_state_entropy(obs, full_obs, k=topK)` in `agent/sac_RIME.py` 11–26. The value is the k-th nearest-neighbor L2 distance (`kthvalue` at `k+1`), not the log in Eq. (3). `topK = 5` (`config/RIME.py` 49).
3. Normalize with the agent’s running statistics from the critic update that just finished, not with Eq. (9):

```text
norm = (state_entropy - state_ent.mean) / state_ent.std
scale = max | (s_ent_minmax - state_ent.mean) / state_ent.std |
target = norm / scale
```

`s_ent_minmax` is the pair `(min, max)` of raw kNN distances seen by the critic (`sac_RIME.py` 47, 188–191), initialized to `(+∞, -∞)`.

4. Loss (`train_RIME.py` 330–336): sum over ensemble members of `F.mse_loss(r_hat_member(s, a), target)`. `F.mse_loss` is the mean of squares, with no factor `1/2`. One `optimizer.step` per inner loop. The reward-model optimizer is the same Adam used later for preferences.

Worked target, not Eq. (9): entropy `[1, 3]`, mean `2`, std `1`, min/max `(0, 4)` gives scale `2` and target `[-0.5, 0.5]`. Eq. (9) on the same inputs is `[-1/3, 1/3]` (the `δ` clip does not bind). Three members predicting 0 have loss `3 * mean([0.25, 0.25]) = 0.75`. The minimizer of this loss, for an unconstrained prediction, is the code target.

### 4.3 Statistics the warm start reads

`state_ent` is `TorchRunningMeanStd` (`sac_RIME.py` 48; `utils.py` 229–265), updated on the critic’s raw kNN distances before the five MSE steps.

**Discrepancy D9.** `utils.py` 258 is

```text
new_mean = mean + delta + batch_count / total_count
```

The Welford term `delta * batch_count / total_count` is written as addition. `batch_var` comes from `torch.var`, which is unbiased (`ddof = 1`), unlike the KL tracker’s population `np.var`. Initial `count = 1e-4`, `mean = 0`, `var = 1` (lines 230–233). We copy this update, including the addition, for the tracker the warm start reads. We do not change this repo’s existing `utils.TorchRunningMeanStd`, which the `rime=false` critic still uses.

Worked first update on distances `[1, 3, 2]` (`ddof = 1` variance `1`, batch mean `2`) from the initial state: `mean → 2.999966667777741`, `var → 1.000133324444889`.

### 4.4 Critic target during unsupervised steps

`sac_RIME.py` 194–197, the normalization actually used as the SAC intrinsic reward (the scale-by-max lines under it are comments):

```text
norm = clip( (state_entropy - state_ent.mean) / (3 * state_ent.std) , -1, 1 )
```

**Discrepancy D10.** Eq. (9) clips to `(-1+δ, 1-δ)` with `δ = 1e-8` and divides by `3σ`. The critic code clips to `[-1, 1]` and does not apply `δ`. The reward-model target in §4.2 is a third formula (divide by the max absolute standardized min/max, no clip, no factor 3). The paper’s claim that the reward model is trained to match the intrinsic reward the agent receives is not what the two code paths compute. We implement both code paths when `rime=true`: critic uses §4.4, reward model uses §4.2, both reading the §4.3 tracker. This repo’s current PEBBLE critic (divide the kNN distance by `s_ent_stats.std` only) stays on the `rime=false` path.

### 4.5 Transition into online training

`train_RIME.py` 247–278 versus this repo’s `train_PEBBLE.py` (which calls `agent.reset_critic()` before `update_after_reset`):

1. `change_batch` and teacher skip/equal margins, same as PEBBLE.
2. `replay_buffer.relabel_with_predictor` on the warm-started reward model, before the first preference update.
3. Build the warmup schedule (§3).
4. `learn_reward(first_flag=1)` (uniform queries on the first session, then the discriminator).
5. Relabel again.
6. `update_after_reset` with `reset_update` gradient steps and `policy_update=True`.
7. Do not call `reset_critic`.

**Discrepancy D11.** Section 4.2 says PEBBLE resets Q and RIME keeps it. This repo’s PEBBLE does call `reset_critic`. Official `train_RIME.py` does not. We skip `reset_critic` only when `rime=true`.

`reset_update = 100` (`config/RIME.py` 66), already this repo’s default.

---

## 5. DMControl locomotion defaults we will use

Taken from the non-Meta-World branch of `run_parallel.sh` (the script that actually launches runs) and from `train_RIME.py` 35–43. `config/RIME.py` fallbacks that the shell overrides are listed in the discrepancy table and are not the defaults.

| Quantity | Walker (and other non-Meta-World, except the Cheetah note) | Source |
| --- | --- | --- |
| `threshold_variance` | `kl` | `run_parallel.sh` 103 |
| `α` | `0.5` | shell 103; Table 14; constructor default line 23. Not `RIMEConfig`’s `1.0` |
| `β_init` | `3.0` | shell 103; Table 14 `β_max`. Not `RIMEConfig`’s `2.0` |
| `β_min` | `1.0` | shell 103; Table 14. Not `RIMEConfig`’s `0.1` |
| `k_code` | `60` (Meta-World would be `600`) | `train_RIME.py` 42 |
| `flipping_tau` | `0.001` | `train_RIME.py` 38 and 43 |
| `uncertainty cap` | `3.0` | `reward_model_RIME.py` 92 |
| `KL stat lr` | `0.1`, mode `fixed` | `reward_model_RIME.py` 35 |
| `log floor` | `1e-8` | `reward_model_RIME.py` 88 |
| `least_reward_update` | `15` | shell 103. Meta-World shell uses `5` |
| `reward_update` | `50` | shell 103 |
| early-stop accuracy | `0.98` | `train_RIME.py` 183 |
| warm-start inner steps | `5` | `train_RIME.py` 321 |
| `topK` | `5` | `config/RIME.py` 49 |
| `num_unsup_steps` | `9000` Walker and Quadruped; `2000` Cheetah | shell 15; Table 14 |
| `num_interact` | `20000` Walker and Cheetah; `30000` Quadruped | shell 25 and 37; Table 10 |
| `max_feedback` / `reward_batch` | Walker `ε ≥ 0.2`: `1000` / `100`. Quadruped `ε ≥ 0.2`: `4000` / `400` | shell 26–27 and 38–39; Table 1 |
| `feed_type` | `1` (disagreement) | shell 103; Section 5.1 |
| segment / ensemble / activation | `50` / `3` / `tanh` | `config/RIME.py` 61–62; Appendix D.2 |
| reward lr | `0.0003` | `config/RIME.py` 63 |
| SAC lr | `0.0005` Walker; shell Cheetah block also `0.0005`; Quadruped `0.0001` | shell 24, 31, 36 |
| actor/critic width | `1024`, depth `2`, batch `1024` | `config/RIME.py` 21–27; Table 9 |
| discount, temperatures | `γ = 0.99`, init temperature `0.1`, Adam `(0.9, 0.999)`, critic τ `0.005`, target update every `2` | `config/RIME.py` 38–46; Table 9 |

**Discrepancy D12.** Table 9 lists Cheetah’s learning rate as `0.001`. The commented Cheetah block in `run_parallel.sh` sets `sac_lr=0.0005`. We are not launching Cheetah. The Walker arm uses `0.0005`, where the table and the shell agree.

**Discrepancy D13.** The shell’s `steps=1000000`. This lab’s Walker budget, and the arm requested with this spec, is `500000` steps. That is a local protocol choice, not a paper-versus-code fight. Query interval, feedback cap, and segment length stay at the Walker `ε ≥ 0.2` row of Table 1.

**Discrepancy D14.** Section 5.1 and the shell use disagreement sampling (`feed_type=1`) for every PbRL method. This repo’s PEBBLE Walker jobs use `feed_type=0`. The `rime` flag does not overwrite `feed_type`, so `rime=false` stays on whatever the job already set. The comparison arm `carc/jobs/specs/rime_walker.yaml` sets `feed_type=0` on purpose, so the only change relative to those PEBBLE runs is the label filter. Disagreement sampling is the optional spec `rime_walker_disagreement.yaml`.

The shell’s illustrated Mistake rate is `0.3` (`run_parallel.sh` 5). The arm requested here is Mistake `ε = 0.2`, which is one of the paper’s Walker conditions (Table 1, `ε ≥ 0.2`, 1000/100) and the lab’s existing Walker comparison.

---

## 6. Logging (does not enter the update)

On every `train_reward` call when `rime=true`, append one row to `rime_update_metrics.csv` in the run directory:

- `n_kept`, `n_flipped`, `n_excluded`, `n_overlap`
- `tau_lower`, `tau_upper`, `beta`, `rho_max`, `kl_var`, `uncertainty`
- `precision` and `recall` against labels implied by `r_seg`, when those sums are finite

Oracle label from the preference buffer: `0` if `r_seg1 > r_seg2`, `1` if `r_seg2 > r_seg1`. Ties and non-finite sums are dropped from the precision/recall counts. A pair is a discriminator positive when it is not in the kept set (it is flipped, excluded, or both). A pair is a true positive when that decision meets a stored label that disagrees with the oracle. Precision and recall are NaN when the corresponding denominator is zero, including when `r_seg` was never stored.

Those two floats are written to the CSV and then discarded. They are not an index, a weight, a threshold, or a gradient.

---

## 7. Discrepancy index

| ID | Paper | Code we implement |
| --- | --- | --- |
| D1 | `D_KL` in Eq. (4)–(7) | cross-entropy, `reward_model_RIME.py` 84 |
| D2 | `β_t * s_KL` in Eq. (5), no cap | `β_t * var`, capped at 3, lines 91–92 |
| D3 | Appendix E ensemble disagreement, sample-wise | `'prob'` branch is one buffer-level std, line 90; locomotion uses `'kl'` |
| D4 | union in Eq. (8) with opposite labels | concatenate after the flip; overlap trained twice on the reversed label, lines 104–107 |
| D5 | Algorithm 1 filters once per query | filter on every `train_reward` call |
| D6 | Algorithm 1 `ρ = ∞`, then max on `D_t ∪ D_f` | EMA max, lr 0.1, trust set only, initial max 0, read before the step |
| D7 | `k = 1/30` in `β_max - k t` | `k_code = 60` in `get_threshold_beta`; equal on the Table 14 defaults only |
| D8 | Table 14 does not state the early stop | accuracy `> 0.98` and `epoch > 15`, not this repo’s `> 0.97` |
| D9 | — | `TorchRunningMeanStd` mean update adds `batch_count / total` (`utils.py` 258) |
| D10 | Eq. (9)–(10), one normalized intrinsic reward | critic: clip to `[-1, 1]` over `3σ`, no `δ`; reward model: max-abs standardization; loss is summed mean-square, not `(1/2)` MSE; kNN distance is not logged |
| D11 | keep Q (Section 4.2) | `train_RIME.py` never calls `reset_critic`; this repo’s PEBBLE does, and we skip it only under the flag |
| D12 | Table 9 Cheetah lr `0.001` | shell Cheetah block `0.0005`; Walker agrees at `0.0005` |
| D13 | shell `1e6` steps | lab arm `5e5` steps |
| D14 | disagreement queries | flag does not override `feed_type`; comparison arm sets `0` to isolate the label filter; `rime_walker_disagreement.yaml` keeps `1` |

`config/RIME.py` defaults that the shell replaces (`α = 1`, `β_init = 2`, `β_min = 0.1`, `least_reward_update = 5`) are not implemented as the locomotion defaults.

---

## 8. Flag contract

`rime: false` in `BPref/config/train_PEBBLE.yaml`.

When false, reward-model training, the unsupervised critic, critic reset, the early stop, and the CSV schema of `reward_update_metrics.csv` stay on the current PEBBLE path. The 6,000-step Walker smoke that produced `tests/fixtures/walker_smoke/nullspace_drift_smoke_delta2k.csv` must keep SHA-256 `cf3115da0b4397237e95e23432c8c01ca8fa6ec4d44b1e03a1ae53a743896d06`.

When true, Sections 1–6 run. A 6,000-step smoke must finish and write the new columns.

The SHA-256 above is the hash of the stored fixture. `test_golden_smoke_csv_hash` checks that the file was not edited. A CPU rerun of the fixture README at `4d5ba58` and at HEAD does not reproduce it (both probes hash to `b1d2e5e212655351b5160d9ea45fc664ec391756910cfc8cfdbdc3e4d35f37d7`; the stored row is aligned at step 4000 and these reruns at step 2000). The guard that `rime=false` matches PEBBLE is `tools/rime_false_differential.py`.
