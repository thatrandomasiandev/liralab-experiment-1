# FLAP specification (implementation lock)

**Status:** locked before the training flag. This commit does not change a run.  
**Method:** Flip-Aware Pessimism, as stated in `docs/prompts/FLAP_AGENT_PROMPTS_2026-10-11.md`.  
**Code read for the sign:** `BPref/reward_model.py` `train_reward` (cross-entropy on segment sums) and `get_label` (label `0` prefers segment 1, label `1` prefers segment 2).  
**Theory note:** `paper/theory/flap_theory.tex` is in the tree. Its remark on the implementation writing says this file's preferred-segment `Δ_i` and `s_i = -1` match that note's fixed-order product `s_i^{raw} Δ_i^{raw}`. The unsigned expression `d_i = gᵀ H⁻¹ Δ_i` in `results/review/lit/FLAP_NOVELTY_2026-10.md` is not the sign used here. Section 3's Bernstein width is Proposition R9 in that note: `B_max = max_{i: p_i ≥ 10^{-3}} ||Δ_i||_{H^{-1}}`, `B(x) = ||g(x)||_{H^{-1}} B_max`, `L = log(1/0.05)`, and `t(x) = (B(x)/3) L + √((B(x) L / 3)² + 2 σ²(x) L)`. Proposition R2 stays the tighter range `M_x = max_i max(p_i, 1-p_i) |d_i|`. `flap_bound=bernstein_cs` implements R9, not R2.  
**Rule:** `flap=false` does not call this math, does not advance the global NumPy or Torch generators, and does not change `train.csv` except the wall-clock column `duration`.

FLAP wraps the reward the policy reads. It does not change the Bradley–Terry update that fits the ensemble.

---

## 0. What is in scope

| Piece | Where it lives | Role |
| --- | --- | --- |
| Gradients, Gauss–Newton matrix, `v`, `M`, corrected rewards, K-fold flip posterior | `nsd/flap.py` | No BPref import |
| Flag, per-member precompute, `r_hat` / `r_hat_batch` wrapper, preference-buffer columns | `BPref/reward_model.py`, only if `flap=true` | SAC reward |
| When to recompute, CSV, replay-sample quantiles | `BPref/train_PEBBLE.py`, only if `flap=true` | Once per reward update, after its final epoch |
| Keys and defaults | `BPref/config/train_PEBBLE.yaml` | Default off |

Out of scope: phase-2 job files, phase-2 specs, CARC submission, and any use of `r_seg` inside the fit or the correction.

---

## 1. Reward, label, and last-layer gradient

### 1.1 What the ensemble already computes

`gen_net` ends in `nn.Linear` then the configured nonlinearity (`tanh` on the Walker arm). For one ensemble member, `r̂(x)` is that scalar output. A segment sum is the sum of `r̂` over the segment’s steps. `train_reward` builds logits `[s0, s1]`, with `s0` the segment-1 sum and `s1` the segment-2 sum, and applies `CrossEntropyLoss` to the stored integer label.

`get_label` sets the rational label to `1` when the teacher’s segment-1 return is strictly smaller than its segment-2 return, and to `0` otherwise. Class 0 is segment 1. Class 1 is segment 2. Mistake noise swaps those integers. Equal labels are stored as `-1` and are not hard classes.

### 1.2 Gradient through the output nonlinearity

`θ` is the last `nn.Linear` only: its weight in row-major order, then its bias if it has one. `g(x) = ∂r̂(x)/∂θ` is taken through every module after that linear layer. For `tanh`, the factor on the pre-activation is `1 − r̂(x)²`. If the linear layer has more than one output, the scalar whose gradient is taken is the sum of those outputs. BPref uses one output.

The parameter order is fixed: `weight.reshape(-1)` in C order, then `bias.reshape(-1)`.

### 1.3 Stored-label orientation

For a hard label, `σ¹` is the segment the stored label prefers and `σ⁰` is the other one.

```text
Δ_i = Σ_{x ∈ σ¹} g(x) − Σ_{x ∈ σ⁰} g(x)
```

Label `0` gives `Δ_i = Σ_{seg1} g − Σ_{seg2} g`. Label `1` gives the opposite. Labels outside `{0, 1}` are omitted from every sum in Sections 2–4.

`q_i` is the member’s probability of the stored label:

```text
P(class 0) = sigmoid(s0 − s1)
q_i = P(class 0)           if the stored label is 0
q_i = 1 − P(class 0)       if the stored label is 1
```

`sigmoid` is the logistic function. This `q_i` is the in-sample probability of the member whose `H` is being built. It is not the K-fold probability in Section 5.

### 1.4 Loss derivative that fixes the sign

`CrossEntropyLoss(..., reduction="sum")` on one pair equals `-log q_i`. With `m_i = s_preferred − s_other`,

```text
∂L_i / ∂θ = (q_i − 1) Δ_i
```

The sum of those terms matches a Torch autograd of the summed cross-entropy on a linear last layer (no extra curvature). The training loop uses the mean reduction. The mean multiplies the gradient and the Hessian by the same `1/n`, and that factor cancels in the Newton step below. `H` in this spec is the sum, as written in Section 2.

Flipping the stored label replaces `Δ_i` by `−Δ_i` and `q_i` by `1 − q_i`. The new term’s gradient is `q_i Δ_i`. The change in the total gradient, at the same `θ`, is

```text
∇L_after − ∇L_before = Δ_i
```

A ridge `(λ/2)‖θ‖²` does not depend on the label, so it does not change this difference.

At a minimizer of the summed cross-entropy plus that ridge, the gradient is zero, and the flipped-label objective has gradient `Δ_i`. One Newton step with Hessian `H` is

```text
Δθ = −H⁻¹ Δ_i
d_i(x) = g(x)ᵀ Δθ = −g(x)ᵀ H⁻¹ Δ_i
```

The sign carried in the precompute is the constant `s_i = −1`:

```text
d_i(x) = g(x)ᵀ H⁻¹ (s_i Δ_i)
```

`s_i` is not a stored label. Every hard label uses `−1`.

The same step has a second writing, used by a linear toy that never builds segments. Let `Δ^raw_i = Σ_{seg2} g − Σ_{seg1} g`, so `sigmoid(Δ^raw_i ᵀ θ)` is `P(class 1)` for an identity last layer, and let `s^raw_i = 1 − 2 y_i`. Then `s^raw_i Δ^raw_i = −Δ_i = s_i Δ_i`. Outer products agree because the sign squares. `q(1−q)` is the same number for `P(class 1)` and for `P(stored label)`. A precompute in either writing returns the same `v` and the same `M`. The implementation uses the label-oriented `Δ_i` and `s_i = −1`.

**Worked step.** Identity last layer, no bias, features of length 1, three pairs, summed cross-entropy plus `(λ/2) w²` with `λ = 10⁻²`:

```text
seg1 = [1.2, 0.2, −0.7]
seg2 = [−0.4, 1.1, 0.3]
labels = [0, 1, 0]
```

The minimizer is `w = 0.7353972125943649`. There `H = 0.8719907622169368` and the middle label has `Δ = 0.9`. One Newton step after flipping that label moves `w` by `-1.0321210258143709`. The formula `−Δ / H` differs from that step by less than `10⁻¹⁵`. At `x = 0.7` the reward change is `d_i = −0.7224847180700597`. The unsigned product `gᵀ H⁻¹ Δ` is the negation of that change.

Equal-length segments make the bias part of `Δ_i` identically zero when the output nonlinearity is the identity, because every step contributes the same bias derivative. `H` is then singular in the bias coordinate unless `λ > 0`. With `tanh`, the bias derivatives differ across steps, but `H` can still be ill-conditioned. The damping rule in Section 2 is what makes the solve defined.

---

## 2. Gauss–Newton matrix and damping

For one ensemble member, on the hard labels only,

```text
H_0 = Σ_j q_j (1 − q_j) Δ_j Δ_jᵀ
H   = H_0 + λ I
```

`H_0` is the Gauss–Newton Hessian of the summed logistic loss. On a linear last layer it equals the true Hessian of that loss. Through `tanh` it drops the second derivative of the nonlinearity.

`λ` is chosen by `flap_damping_rule` after `H_0` is formed. `d = dim(θ)`.

| Rule | `λ` |
| --- | --- |
| `trace_frac` (default) | `flap_damping_frac * trace(H_0) / d` if `trace(H_0) > 0`, else `flap_damping_floor` |
| `fixed` | `flap_damping_value` |
| `none` | `0` |

Defaults: `flap_damping_frac = 10⁻³`, `flap_damping_floor = 10⁻⁶`, `flap_damping_value = 10⁻³`.

Worked `trace_frac` value: `H_0 = diag(2, 0)`, `d = 2`, fraction `10⁻³` gives `λ = 10⁻³`. A zero matrix gives `λ = 10⁻⁶`.

The solve is a dense symmetric solve. `none` is legal only when `H_0` is positive definite; a singular solve is an error, not a silent pseudoinverse.

---

## 3. Precompute and the corrected reward

Flip indicators `F_i` are modeled as independent Bernoulli(`p_i`). Section 5 defines `p_i`. The first-order true-label reward is `r̂(x) + Σ_i F_i d_i(x)`. Its mean and variance are

```text
E = r̂(x) + Σ_i p_i d_i(x)
Var = Σ_i p_i (1 − p_i) d_i(x)²
```

Those two reductions are cached as

```text
v = H⁻¹ Σ_i p_i s_i Δ_i = −H⁻¹ Σ_i p_i Δ_i
A = Σ_i p_i (1 − p_i) Δ_i Δ_iᵀ
M = H⁻¹ A H⁻¹
```

`precompute` returns `(H, v, M)`. `B_max` is stored on the per-member bundle and is the fourth return of `precompute_bound`. `precompute` stays a 3-tuple.

`flap_bound` selects the width subtracted from `r̂ + gᵀ v`.

`normal_z` is

```text
r_FLAP(x) = r̂(x) + g(x)ᵀ v − z √(g(x)ᵀ M g(x))
```

with `z = flap_z = 1.64`. A negative argument of the square root, from roundoff only, is replaced by zero before the root. The penalty `z √(gᵀ M g)` is therefore nonnegative.

`bernstein_cs` uses `α = 0.05` and `L = log(1/α)`, the natural logarithm. For a vector `u`,

```text
||u||_{H^{-1}} = √(uᵀ H^{-1} u)
B_max = max_{i : p_i ≥ 10^{-3}} ||Δ_i||_{H^{-1}}
```

If no hard label has `p_i ≥ 10^{-3}`, then `B_max = 0`. With `B(x) = ||g(x)||_{H^{-1}} B_max` and `σ²(x) = g(x)ᵀ M g(x)`,

```text
t(x) = (B(x)/3) L + √( (B(x) L / 3)² + 2 σ²(x) L )
r_FLAP_B(x) = r̂(x) + g(x)ᵀ v − t(x)
```

A negative roundoff argument is replaced by zero before either square root, so `t(x) ≥ 0`. `Δ_i` in `B_max` is the same label-oriented difference as in `v` and `M`, and the constant inside `v` remains `s_i = -1`.

`nsd.flap.flap_reward` uses `normal_z` when `bound` is omitted, so existing callers keep today's formula. `BPref/config/train_PEBBLE.yaml` sets `flap_bound: bernstein_cs`, and the training wrapper passes that key. Those two defaults are different on purpose.

`gᵀ v` and `gᵀ M g` equal `Σ_i p_i d_i` and `Σ_i p_i(1−p_i) d_i²`. If every `p_i = 0`, then `v = 0` and `M = 0`, so both rewards equal `r̂`. `B_max` is then 0 as well, because no `p_i` clears `10^{-3}`.

`M` is positive semidefinite when `H` is positive definite, because `A` is a sum of positive semidefinite outer products.

---

## 4. Ensemble mean

The policy’s reward ensemble stays the PEBBLE ensemble. Each member keeps its own last-layer `g`, its own in-sample `q_j`, and its own `(H, v, M)`. The K-fold models of Section 5 are not members of this ensemble.

The shared input is one vector `p`. Member `m` contributes its Section 3 reward: `normal_z` or `r_FLAP_B`, using that member's `(H_m, v_m, M_m, B_max,m)`.

The SAC reward is the arithmetic mean of those scalars. It is not the FLAP formula applied to the averaged reward, and it is not a gradient with respect to a concatenated parameter.

`r_hat` on one transition returns that mean as a scalar, matching today’s `np.mean` of the member outputs. `r_hat_batch` keeps the batch axis and averages members, matching `np.mean(..., axis=0)`.

---

## 5. Out-of-sample flip probabilities

### 5.1 Folds

`K = flap_folds` (default 5). Assignment uses `numpy.random.Generator(PCG64(flap_seed))` on the buffer indices `0 .. n−1` and no other randomness. The generator shuffles the indices and deals them into contiguous folds whose sizes differ by at most one. Fold `0` receives the remainder. Index `i` belongs to exactly one fold. The same `(n, K, seed)` reproduces the same `fold_i`.

If `n < K`, only `n` folds are built, one index each. If a fold’s complement is empty, every index in that fold gets `q = 1/2` and is still assigned a fold id.

### 5.2 Two ways to fit the held-out model

**`full` (default).** Fold `k` is a new network of the same architecture as one reward member, initialized under Torch seed `flap_seed + 10007 * (update_index + 1) + k`, and trained on every hard label whose fold is not `k`. `update_index` is the zero-based index of the final completed epoch of the current `learn_reward`. The fold seed therefore matches the last epoch that a per-epoch refresh would have kept.

**`last_layer`.** The trunk is a copy of ensemble member 0, including the weights that member has just been trained with. Every parameter is frozen except the last `nn.Linear`. That linear layer is reinitialized under the same per-fold seed and then trained on the complement. The other ensemble members do not get their own folds. They still build their own `(H, v, M)` and they share this `p`. The feature extractor has seen every label; the held-out last layer has not. That leak is the reason `full` is the default.

Both modes train with Adam `(β1, β2) = (0.9, 0.999)`, learning rate `flap_fold_lr`, for `flap_fold_steps` steps. The loss is mean cross-entropy on `[s0, s1]`, the same logits as `train_reward`. At most 256 pairs are one batch; larger complements use batches of 128 whose permutation comes from `PCG64`, not from the global NumPy generator. The global Torch and NumPy generator states are saved before the fold fits and restored after them.

The held-out model scores only its own fold. `q_i` in this section is that model’s probability of the stored label, from Section 1.3. It is not the in-sample `q_i` inside `H`.

### 5.3 EM

`q_i` is clipped to `[10⁻⁶, 1 − 10⁻⁶]` before EM. Start at `ε = 0.1`. For at most 100 iterations,

```text
p_i = ε (1 − q_i) / (ε (1 − q_i) + (1 − ε) q_i)
ε ← clip(mean(p), 0, 0.49)
```

Stop when successive `ε` values differ by less than `10⁻¹²`. The returned `p` is recomputed from the final `ε`.

An optional Beta(`α`, `β`) prior replaces the M-step by

```text
ε ← clip( (α + Σ_i p_i) / (α + β + n) , 0, 0.49 )
```

The PEBBLE buffer has no annotator id, so the training path uses one global `ε` and no prior. If `kfold_flip_posterior` is given annotator ids, it runs the same EM separately inside each annotator, with that annotator’s prior if one was passed. `p_i` then uses the annotator’s `ε`.

On synthetic labels where the held-out probability is `1 − 10⁻⁶` on unflipped rows and `10⁻⁶` on flipped rows, the fixed point equals the empirical flip rate up to the clip.

---

## 6. Comparators

`flap_comparator` selects the scalar that `r_hat` and `r_hat_batch` return after a precompute exists. `none` is FLAP. The other three use the same per-member `g` and the same `H` and `z`. Their delivered reward is still the mean across the PEBBLE ensemble, except ENSLCB, which is defined on that ensemble directly.

| Name | Reward for one member, or for the ensemble where noted |
| --- | --- |
| `none` | `r_FLAP` from Section 3 |
| `zhu` | `r̂ − z √(gᵀ H⁻¹ g)`. No `v`. |
| `sandwich` | `r̂ − z √(gᵀ M_s g)` with `M_s = H⁻¹ (Σ_i (q̂_i − y_i)² Δ_i Δ_iᵀ) H⁻¹`. No `v`. |
| `enslcb` | Ensemble mean of the raw member rewards, minus `z` times their population standard deviation (`ddof = 0`). One member has standard deviation 0. |

`y_i` is the stored hard label in `{0, 1}` and `q̂_i` is the in-sample probability of class 1, `sigmoid(s1 − s0)`. Then `(q̂_i − y_i)² = (q_i − 1)²`. Residuals are in-sample. They are not `p_i`.

**R6, when ZHU and FLAP match.** All three must hold: `p_i = q_i` for every hard label, `λ = 0` with `H_0` positive definite, and `Σ_i p_i Δ_i = 0`. Then `v = 0` and `M = H⁻¹`, so the two expressions are the same number. Heterogeneous `p_i`, or a nonzero `Σ p_i Δ_i`, is a case where they differ. A one-dimensional check of the first case is `Δ = (1, −1)`, `p = q = (1/2, 1/2)`, `λ = 0`: `H = 1/2`, `v = 0`, `M = 2`, and `H⁻¹ = 2`.

---

## 7. Where the wrapper runs

`flap=false` leaves `r_hat`, `r_hat_batch`, `train_reward`, `relabel_with_predictor`, critic reset, and the `prefbuf_*.npz` key set on their current paths.

`flap=true` recomputes `p`, and per member `H`, `v`, `M`, and `B_max`, once per `learn_reward`, after that call's final completed epoch. The early-stop `break` ends the epoch loop and does not cause a second rebuild. An empty hard-label buffer leaves the previous state in place, or leaves the reward uncorrected if no state exists yet. The rebuild does not run inside the epoch loop.

Until the first successful precompute, `r_hat` and `r_hat_batch` are the uncorrected ensemble means. After that, both are the Section 4 or Section 6 reward. New transitions (`train_PEBBLE.py`, the `env.step` reward) and relabeling (`ReplayBuffer.relabel_with_predictor`) both go through those two methods. `evaluate` calls `r_hat`, so once a precompute exists the logged proxy return is the corrected reward.

When `total_feedback` has reached `max_feedback`, `learn_reward` is not called. The last `(p, H, v, M)` stays. Later transitions, including every transition after that freeze, use that final precompute.

`r_seg` is not read by the fold fit, by EM, by `H`, by `v`, or by `M`.

---

## 8. Logging

When `flap=true`, each reward update appends one row to `flap_update_metrics.csv` in the run directory, after the rebuild that follows the final epoch. The file is not created when the flag is false. There is not one row per epoch.

| Column | Definition |
| --- | --- |
| `step` | Environment step of the `learn_reward` call |
| `reward_epoch` | Zero-based index of the final completed epoch of that call |
| `eps_hat` | Final global `ε̂` |
| `p_q10`, `p_q50`, `p_q90` | Linear quantiles of `p` (`numpy.quantile`, method `linear`) |
| `H_trace` | Mean over ensemble members of `trace(H_m)` |
| `H_cond` | Mean over ensemble members of the 2-norm condition number of `H_m` |
| `penalty_q10`, `penalty_q50`, `penalty_q90` | Linear quantiles of the delivered penalty on the replay sample below |
| `frac_penalty_gt_abs_r` | Fraction of that sample with penalty `>` absolute uncorrected ensemble-mean reward |
| `diag_rseg_agree` | Diagnostic only. See below |
| `rebuild_s` | Wall-clock seconds of that update's rebuild: the K-fold fit plus per-member `(H, v, M, B_max)`. The replay-sample quantiles and `diag_rseg_agree` are outside this timer |

The replay sample is the current replay prefix (`idx` rows, or the whole buffer if full). If that prefix is longer than 1024, 1024 rows are drawn from `Generator(PCG64(flap_seed + 1000003 * (reward_epoch + 1)))`. Under `normal_z`, the penalty on a row is `z` times the mean over members of `√(g_mᵀ M_m g_m)`. Under `bernstein_cs`, it is the mean over members of `t_m(x)`. Either way the quantiles describe the FLAP width, including when the delivered reward is a comparator, and not the comparator’s own penalty. The fraction uses the uncorrected `|r̂|` in the denominator comparison, not the corrected reward.

`diag_rseg_agree` is the fraction of hard-label buffer pairs with finite `r_seg` and `r_seg1 ≠ r_seg2` on which the ensemble-mean segment sums prefer the same side as the larger `r_seg`. The denominator excludes ties and non-finite sums. An empty denominator is NaN. The value is written and then discarded. It is not a weight, a mask, or a target.

When `flap=true` and a precompute exists, `prefbuf_*.npz` gains two arrays aligned with the training buffer prefix: `p_i` and `fold_i` (`fold_i` is `int64`, and `-1` marks a row that was not a hard label). Those keys are absent when `flap=false`.

---

## 9. Config keys

| Key | Default |
| --- | --- |
| `flap` | `false` |
| `flap_z` | `1.64` |
| `flap_bound` | `bernstein_cs` |
| `flap_folds` | `5` |
| `flap_mode` | `full` |
| `flap_damping_rule` | `trace_frac` |
| `flap_damping_frac` | `0.001` |
| `flap_damping_floor` | `1.0e-6` |
| `flap_damping_value` | `0.001` |
| `flap_comparator` | `none` |
| `flap_seed` | `0` |
| `flap_fold_steps` | `200` |
| `flap_fold_lr` | `0.0003` |

`flap_comparator` is one of `none`, `zhu`, `sandwich`, `enslcb`. `flap_mode` is `full` or `last_layer`. `flap_damping_rule` is `trace_frac`, `fixed`, or `none`. `flap_bound` is `bernstein_cs` or `normal_z`. The driver passes `flap_fold_lr` from `reward_lr` when it builds the reward model, and the yaml value is the fallback for a caller that does not. Omitting `bound` on `flap_reward` is `normal_z` even though this table's default is `bernstein_cs`.

No phase-2 job gains a `flap` override. Omitted, the key stays false.

---

## 10. Invariants

1. `flap=false` does not import `nsd.flap`, does not allocate fold models, and does not draw from the global NumPy or Torch generators on the reward path.
2. Fold fitting saves and restores those two global generator states.
3. `p_i ∈ [0, 1]` and `ε̂ ∈ [0, 0.49]`.
4. The FLAP penalty is `≥ 0`. `M` is positive semidefinite whenever `H` is positive definite.
5. `p = 0` implies `r_FLAP = r̂` for every `x`.
6. Every buffer index is in exactly one fold, and the assignment is a function of `(n, K, flap_seed)` only.
7. The K-fold networks are discarded after `p` is computed. They are not the networks SAC reads.
8. `r_seg` and any other true-label field stay out of the fold fit, EM, `H`, `v`, `M`, and the optimizer.
9. After the feedback budget is exhausted, `(v, M)` remain the last precompute.
10. Under the three R6 conditions in Section 6, the FLAP reward and the ZHU reward are equal.

---

## 11. Flag-off check and tests

The flag-off check is the short CPU pair in `tools/rime_false_differential.py` (`SHORT_OVERRIDES`: Walker, 30 steps, the same overrides the oracle-filter check uses). `train.csv` column `duration` is excluded. The parent commit is the last commit that does not contain the `flap` key, pinned in `tools/flap_false_differential.py`.

Tests that lock this file:

- `d_i` against one Newton step of a flipped label on a tiny linear model, at the tolerance of the worked step in Section 1.4.
- `gᵀ v` and `gᵀ M g` against the explicit sums over labels.
- `p = 0` implies `r_FLAP = r̂`.
- The Section 3 Bernstein formula against a hand calculation, and `B_max` against a brute-force max of `||Δ_i||_{H^{-1}}` over `p_i ≥ 10^{-3}`.
- ZHU equals FLAP on the Section 6 one-dimensional R6 point, and they differ once `p` is heterogeneous.
- `refresh_flap` is called once in `learn_reward`, outside the reward-epoch loop.
- Fold assignment is stable across two calls and covers every index once.
- EM on a perfect clean/flipped `q` returns the empirical flip rate.
- Hypothesis: penalty `≥ 0`, and `M` is positive semidefinite.
- A CPU smoke with `flap=true` writes `flap_update_metrics.csv` and finishes.
- Flag-off byte identity on the short pair.
- `tools/check_unseeded_draws.py` and `tools/check_seeds.py` pass.
