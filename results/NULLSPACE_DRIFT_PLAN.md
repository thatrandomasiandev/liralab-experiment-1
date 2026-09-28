# Null-space drift: why preference-learned rewards fail under RL, and how to stop it

**Status:** research plan, 2026-09-25. Nothing below has been run yet. The novelty check was about 12 Google Scholar searches, reading abstracts only (see §8).

---

## 0. The pitch in one paragraph

In preference-based RL, the policy produces the very trajectories the reward model (RM) is later asked about. Each pairwise preference pins down the reward only along the *difference* between two segments the current policy already produces. Any part of the reward that those differences never touch stays unchecked by the teacher, and pairwise accuracy cannot see it. RL then pushes the policy along exactly those unchecked directions, because that is where r̂ can go up without any preference ever pushing back. The loop feeds on its own blind spot.

We call the policy's movement into unchecked directions **null-space drift**. We can measure it without labels or true reward, it should show up before collapse, and we can counter it by (a) steering queries toward the drift direction and (b) crediting the policy only for reward gains that preferences have actually checked.

---

## 1. Intuition first (no math)

Picture a teacher grading a student's essays by comparison: "is draft A better than draft B?" The student writes both drafts and keeps trying to write drafts the grader will like.

- Early on, the drafts differ in many ways, so each comparison teaches the grader something broad.
- Later, the student's drafts all share the same new habit, say a lot of bold text. Every comparison is now bold vs bold. The grader learns plenty about which bold essay is better, but **nothing about whether bold text itself is good**.
- If the grader happens to like bold text a little, perhaps by accident from initialization or an early fluke, the student adds more of it. The comparisons still never cover "bold vs not bold", so the accident is never corrected.
- The grader's accuracy on held-out comparisons (bold vs bold) stays high. The grader is still wrong about the one thing driving the student's behavior.

Map this onto our Walker runs. "Bold text" is whatever feature the failing seed's policy drifted along after about 123k. Held-out accuracy (0.597 vs 0.598) cannot tell the failing RM from the healthy one, because both are tested on the same kind of comparisons. What differs is how each RM scores the **direction the policy is moving**, which no query ever checked.

---

## 2. The setting, concretely (our PEBBLE)

From `BPref/reward_model.py` and our CARC jobs:

- **RM:** an ensemble of 3 MLPs. Each takes (s, a), has 3 hidden layers of 256 units with LeakyReLU, and a tanh output. Per-step reward is r̂(s, a); a segment's score is the sum over its 50 steps.
- **Queries:** built by `get_queries` from the **last `max_size = 100` episodes** of the current policy (`self.inputs`). Both segments come from the same recent window, i.e. the same stage of the policy.
- **Labels:** from the scripted teacher (ε-Mistake flips labels with probability ε). Training uses Bradley–Terry cross-entropy on segment sums.
- **Schedule:** the RM updates every `num_interact` steps; between updates it is frozen and SAC optimizes the relabeled buffer. After `max_feedback` labels, the RM freezes for good.

The key structural fact: **every query compares two behaviors from the policy's current neighborhood.** Nothing compares "how the policy behaves now" with "how it behaved 100k steps ago".

---

## 3. The mechanism, formally

### 3.1 The static fact: preferences only constrain differences

Write the RM's last layer as r̂(s, a) = tanh(wᵀφ(s, a) + b), where φ ∈ ℝ²⁵⁶ is the penultimate activation. Treat φ as fixed for the moment (see §3.4 for why that's an approximation). For a segment σ, the gradient of its score with respect to w is

  g(σ) = Σₜ tanh′(zₜ) φ(sₜ, aₜ).

The Bradley–Terry loss for a pair (σ₁, σ₂) depends on w only through r̂(σ₁) − r̂(σ₂). Its gradient with respect to w is a scalar times g(σ₁) − g(σ₂). So:

> **Lemma (last-layer null space).** Let D = span{ g(σ₁ᵢ) − g(σ₂ᵢ) } over all labeled pairs. The preference loss has zero gradient in every direction orthogonal to D. Whatever value w has in D⊥ is left exactly as initialization and earlier training set it. The teacher never checks it.

This is the local, per-layer version of the partial identifiability that Skalse et al. (ICML 2023) prove in general: preferences identify the reward only up to transformations that the data cannot distinguish. So far this is known in spirit.

### 3.2 The new part: the closed loop steers into D⊥

Let Ψ(π) be the policy's expected feature vector per episode. Between two checkpoints the policy moves by m = Ψ(π_t) − Ψ(π_{t−Δ}). To first order, the RM credits that move as

  Δr̂ ≈ wᵀm = wᵀP_D m  +  wᵀP_⊥ m
      (checked gain)   (unchecked gain)

SAC maximizes r̂, so it follows *both* terms. The checked term is anchored by teacher labels. The unchecked term is fixed by whatever w happens to hold in D⊥, and no label pushes back on it. Three consequences:

1. **Self-reinforcement.** The more the policy moves along P_⊥m, the more its recent episodes, and therefore its queries, share that component. Differences between segments *within* the window then cancel it out, so D keeps not covering it. The blind spot follows the policy.
2. **Blindness of held-out accuracy.** Held-out pairs are drawn from the same windows, so they have the same D. Held-out accuracy is fully determined by w restricted to D, so **two RMs that agree on D but differ on D⊥ have identical held-out accuracy and can induce opposite policies.** That is our 0.597 vs 0.598 finding, stated as a structural claim.
3. **Seed dependence.** Which way w points in D⊥ is set by initialization and early noisy labels (ε = 0.2). So whether the unchecked gain helps or hurts true return is effectively random per seed. That fits collapse being seed-dependent (1 of 3 at ε = 0.2).

### 3.3 What must be proven for the paper

- **(T1) The static lemma** above, extended from the last layer to the full network using gradient features (the neural-tangent view). Straightforward.
- **(T2) The dynamic claim:** under policy improvement on r̂ with window-based on-policy queries, the fraction of the policy's movement lying in D⊥ does not shrink (or grows) unless queries include pairs spanning m. Provable in a linear-feature model (linear reward in features, softmax policy, queries sampled within a sliding window). **This is the new theoretical result, and it is not proven yet.** A worked counterexample in a small linear MDP is the fallback if a general proof is out of reach.
- **(T3) The fix is sufficient:** if each update adds at least one labeled pair with non-negligible component along P_⊥m, the unchecked gain is bounded. Also doable in the linear model.

### 3.4 Honest caveats about the math

- **Features change as the RM trains.** The lower layers train too, so D is not fixed. The lemma is exact per update for the last layer and approximate for the whole network. In practice compute everything with the **current** RM at each checkpoint.
- **"Orthogonal to D" is too sharp numerically.** With about 1000 pairs in 256 dimensions, D is nearly full rank. Use a **soft version**: the empirical Fisher F = Σᵢ (Δgᵢ)(Δgᵢ)ᵀ. Directions with small eigenvalues are *weakly* checked. Replace P_⊥ with the "uncheckedness" operator U = τ(F + τI)⁻¹. This is exactly the posterior variance of w under a Gaussian prior (Laplace / Bayesian BT), which links to the Bıyık lab's PreferenceEKF / subspace-inference work.
- **The ensemble helps.** The three members share the same D but were initialized differently, so they should **disagree along P_⊥m** in particular. We found that *average* ensemble disagreement doesn't separate fail from ok. The prediction here is narrower: disagreement **along the policy's movement direction** should separate them. That is testable and differs from what was already measured.

---

## 4. The label-free diagnostic (Fork A)

At each RM update (or checkpoint) t, with lag Δ (e.g. 20k–40k steps):

1. Roll out (or take from logs) about 10 episodes from the policies at t and t−Δ. Compute m = mean Σₜ g(s, a) at t minus the same at t−Δ, using the **current** RM.
2. From the stored preference buffer, compute F = Σ Δg Δgᵀ (train pairs only).
3. Report two numbers:
   - **Drift fraction:** ρ_t = ‖U m‖ / ‖m‖, the share of the policy's movement that preferences haven't checked.
   - **Unchecked-gain share:** κ_t = (wᵀU m) / (wᵀm), the share of the proxy's *increase* that comes from unchecked directions. This is the sharper one: it is large when the RM rewards the policy for moves nobody checked.
   - Ensemble variant: the spread of (w_kᵀ m) across the 3 members.

**Predictions on our development seeds** (to be written down before computing):
- 12348 (fail): κ_t rises after about 100k, before the ~229k collapse, and ideally around the 123k point where log anti-alignment starts.
- 20011 and 20012 (ok): κ_t stays low, or the unchecked gain is positively correlated with true gain.
- κ_t separates 12348 from 20011 at freeze, where held-out accuracy (0.597 vs 0.598) does not.

**Cost:** a few matrix products with 256×256 matrices per checkpoint. It runs on a laptop.

---

## 5. The method (Fork B, what the lab asked for)

Two components that can be used alone or together, plus audits as a special case.

### 5.1 Query steering: cover the drift direction

At each RM update, replace some of the standard queries (e.g. 30%) with **drift-spanning pairs**:
- Candidate pairs (σ₁, σ₂) where σ₁ comes from the current window and σ₂ from an **older window** (a stored episode archive from t−Δ), plus current-window pairs if needed.
- Score each candidate by how much it covers the unchecked movement: s(σ₁, σ₂) = |⟨Δg, U m⟩| / ‖Δg‖. Take the top-k (combined with the usual disagreement score so they stay informative).
- These are exactly the "is the current behavior better than the old behavior?" comparisons. **Progress audits (the earlier idea) fall out as the special case** where the pairs are chosen by time alone, not by the U m direction.

Implementation: keep an archive of about 20 episodes per past RM update (cheap). Add one sampling function next to `disagreement_sampling` in `reward_model.py`.

### 5.2 Checked-reward relabeling: don't pay for unchecked gains

When PEBBLE relabels the replay buffer, use a reward that discounts unchecked directions:

  r̃(s, a) = r̂(s, a) − λ · |w̄ᵀ U φ(s, a)|   or, more simply, the member-wise lower bound along U.

This is a pessimism / lower-confidence-bound reward, but the penalty is **directional**: it targets only the directions where preferences give no information, not overall uncertainty.
- **Honest note:** plain uncertainty-penalized rewards exist (ensemble LCB, UWO-style, P3O-style pessimism). What is new here is the *null-space* structure and tying the penalty to the closed-loop mechanism. Component 5.2 alone is the least novel part. **5.1 plus the diagnostic is the core.**

### 5.3 Pseudo-code (one PEBBLE iteration)

```
every num_interact steps:
    m      = feature_drift(policy_now, archive[t - Δ], RM)      # §4 step 1
    F      = fisher(preference_buffer, RM)                        # §4 step 2
    kappa  = unchecked_gain_share(RM.w, F, m)                     # §4 step 3  (log it)
    queries = standard_queries(n * (1 - q)) + drift_queries(n * q, U m, archive)
    labels  = teacher(queries)                                    # same total budget
    RM.train(preference_buffer + labeled queries)
    relabel_replay_buffer(r_tilde if use_checked_reward else r_hat)
    archive.add(recent_episodes)
```

`q` (the share of queries used for steering) can be fixed (e.g. 0.3) or adaptive, e.g. q grows with κ, so the method spends budget on steering only when drift is detected.

---

## 6. How it explains what we already have

| Observation (existing Exp1 data) | Null-space account |
|---|---|
| Held-out accuracy ties at freeze (0.597 vs 0.598) with finals ~43 vs ~646 | Held-out pairs share D. The two RMs differ in D⊥. |
| Similar state visitation at freeze, cross-RM score correlation ~0 | Same place, different score along unchecked directions |
| Log proxy↔true anti-alignment from ~123k, collapse at ~229k | Unchecked gain dominates Δr̂ before true return falls |
| Fixed-reference accuracy decays only on the failing seed | Early reference pairs span directions the RM has since overwritten; drift into D⊥ can also rotate w away from them |
| Average ensemble std doesn't separate seeds | It averages over all directions; the prediction is about the m direction only |
| Collapse is seed-dependent | w in D⊥ is set by initialization and noise, so the sign is random per seed |

Where the account could be **wrong**: if κ_t on 12348 is not elevated before collapse, or 20011 shows equally high κ_t, the mechanism isn't what drove this failure. See §9.

---

## 7. What would actually happen, phase by phase

Times assume one person part-time plus CARC. Each phase ends at a decision point.

### Phase 0: Instrumentation (≈ 2–4 days, no GPU)
- Add a **preference-buffer dump** to `reward_model.py`: save `buffer_seg1/seg2/label` (plus `val_*`) and the three RM state dicts at every update. Our pair write-up notes the buffers were never saved, so this is the blocker.
- Add a small **episode archive** (about 20 episodes per update) so m can be computed later without rolling out old policies again.
- Write `results/probe_nullspace_drift.py`: load the RM, the buffer and the archive, then compute g, F, U, m, ρ, κ and the directional ensemble spread.
- **Unit test on a toy:** a linear-reward chain MDP, where we can place the null space deliberately and confirm the code finds it.

### Phase 1: Kill test on development seeds (≈ 1 week, 3 GPU runs)
- Re-run **12348, 20011 and 20012 at ε = 0.2** to about 250k with the dump hooks (past the ~229k collapse). Same config as the multiseed job.
- **Pre-register** in a committed markdown file, before looking: the κ_t definition, Δ, the τ in U, and the pass rule:
  - pass if κ_t on 12348 exceeds both survivors' maxima over [100k, 190k] **and** separates 12348 from 20011 at freeze;
  - fail otherwise.
- **If it fails:** stop the flagship and fall back to progress audits or the segment-length idea (§9). One week lost, not three months.

### Phase 2: Theory and a clean toy figure (≈ 2–3 weeks, CPU only; can overlap Phase 3)
- Prove T1. Prove T2 and T3 in the linear-feature model, or build the smallest counterexample.
- Build **Figure 1:** a 2-D linear toy where on-policy window queries leave one feature direction unchecked, the policy drifts along it, and κ rises before true return drops. Adding drift-spanning queries fixes it. This figure alone is what makes reviewers understand the paper.

### Phase 3: Predictive test on held-out seeds (≈ 1–2 weeks, uses the already locked Fork A plan)
- `HELD_OUT_FREEZE_RM_GRID_PLAN.md` already reserves ε = 0.2 seeds **21021–21030** for testing a metric M that was *not* developed on them. **κ at freeze becomes M.**
- The claim to test (already pre-registered in that plan): Spearman(M, final true return) > Spearman(held-out accuracy, final true return).
- If it passes, the paper has an **evaluation result** as well as a method. If it fails but Phase 1 passed, drop the prediction claim and keep the mechanism plus the method.

### Phase 4: Method pilot (≈ 2–3 weeks, about 20 GPU runs)
- ε = 0.2 Walker (or a **stress setting** where collapse is common; measure the base failure rate first). 5 seeds each:
  - PEBBLE (baseline)
  - PEBBLE + **random extra queries** at the same budget (rules out "it's just more feedback")
  - PEBBLE + **time-only progress audits** (tests whether the U m direction matters beyond "compare to old")
  - PEBBLE + **query steering (5.1)**
- **Pass:** steering beats random queries on worst-case return (lower quartile or CVaR-10%). **If it doesn't beat random, stop.**
- Use seeds from a fresh block (e.g. 2103x), not the Fork A held-out seeds.

### Phase 5: Full evaluation (≈ 6–10 weeks, the expensive part)
- **Arms:** PEBBLE, QPA, RIME, random-queries, audits-only, steering, steering + checked reward, RIME + steering. About 15 seeds each.
- **Generality:**
  - A second task: quadruped, or a Meta-World task.
  - B-Pref's other teacher types (Stoc, Skip, Equal, Myopic).
  - A second algorithm: **PrefPPO** (`BPref/train_PrefPPO.py` is already in the repo).
- **Detection-only baselines:** EvalStop-style "k consecutive drops" and Karwowski-style early stopping.
- **Compute:** roughly 200–300 runs. Our jobs request up to 48 GPU-hours each. To cut cost, stop runs at 300k and run the full ablation set on the main task only.

### Phase 6: Writing (≈ 3–4 weeks)
Paper structure:
1. The failure (our pair case, now across many seeds).
2. The mechanism: the lemma, the closed-loop drift theorem, and the toy figure.
3. The diagnostic (predictive on held-out seeds).
4. The method.
5. Experiments.
6. Limitations.

Target venues: NeurIPS / ICLR (learning track) or CoRL (if robot-heavy).

**Total:** about 4–5 months if Phases 1 and 4 pass. Phase 1 decides everything within the first ~2 weeks.

---

## 8. Relation to prior work (what's new, what isn't)

Read in full before submitting; so far only abstracts have been read.

| Work | What it covers | What we add |
|---|---|---|
| Skalse et al. 2023, *Invariance in policy optimisation and partial identifiability in reward learning* | Static partial identifiability | **Closed-loop** dynamics: the optimizer steers into the unchecked directions; a label-free measurement; query steering |
| Fluri et al. 2024, *Perils of optimizing learned reward functions* | Low error ≠ low regret, attributed mainly to distribution shift | A mechanism that works **without** big visitation shift (our freeze probe), plus a fix |
| Karwowski et al. 2023, *Goodhart's law in RL* | Optimal early stopping, given knowledge of the proxy–true gap | A way to *measure* the relevant gap from preferences alone, and a fix better than stopping |
| Hu et al. 2024, *QPA* | Near on-policy queries to learn the RM where the policy is | On-policy queries are exactly what creates the blind spot; we add *cross-time* pairs aimed at the drift direction |
| DAPPER 2025/26 | Policy-to-policy queries for query efficiency | Same query type, used here to cover the null space, with a principled selection score |
| Wolf, Kirk & Musolesi 2025, *RM overoptimisation in iterated RLHF* | Performative / iterated view in LLM RLHF | Must read in full: closest risk if it analyzes query coverage |
| PBRR (Hatgis-Kessell et al. 2025), EvalStop 2026 | Reward repair of hand-designed proxies; stopping on eval declines | Different settings; baselines or citations |
| Uncertainty-penalized rewards (ensemble LCB, P3O, adversarial RM training) | Pessimism against the RM | Our penalty (5.2) is related; **not** the main claim |
| Bıyık lab: PreferenceEKF / subspace inference (TMLR 2026), ReCouPLe (ICLR 2026) | Bayesian active preference learning; causal confusion | Our U operator is a posterior variance; PreferenceEKF could supply it directly |

**Novelty rating: high-moderate, and the best candidate so far.** The core claim (the closed-loop optimizer exploits the unchecked subspace of on-policy preference data, measured by κ and fixed by drift-spanning queries) did not turn up in about 12 targeted searches. The two papers most likely to overlap and still needing a full read are Skalse et al. 2023 and Wolf et al. 2025.

---

## 9. Risks and what failure would look like

| Risk | Early sign | Fallback |
|---|---|---|
| κ doesn't rise before collapse on 12348 (mechanism wrong) | Phase 1 fails | Progress audits (time-only), or the segment-length / correlated-error idea |
| Features change so much that the last-layer analysis says little | ρ and κ are noisy between updates | Use full-network gradient features (costlier), or average over a few updates |
| Failure too rare to show a method effect | Base failure rate at ε = 0.2 around 1/10 | Stress setting (higher ε, lower `max_feedback`) plus a CVaR metric |
| Steering doesn't beat random extra queries | Phase 4 fails | Keep the mechanism and diagnostic as an evaluation paper (Fork A) |
| Teacher noise swamps the drift-spanning labels | Steering helps at ε = 0.1, not 0.2 | Report the noise curve; combine with RIME's denoising (RIME + steering) |
| A paper we didn't find already does this | Full reads of Skalse 2023 and Wolf 2025 | Reposition around what remains distinct (diagnostic, PbRL robotics, query steering) |

---

## 10. What to tell the PI (short version)

> Our failing seed looks like a closed-loop blind spot. On-policy preference pairs only check reward *differences* among behaviors the policy already produces, so any part of the reward along the policy's direction of travel goes unchecked, and SAC climbs exactly that. It explains the held-out tie, the similar visitation, and the anti-alignment starting well before collapse. The proposal:
> 1. a label-free measurement: the share of the RM's reward gain coming from unchecked directions;
> 2. a method that spends part of the query budget on pairs spanning the drift direction (current vs earlier behavior), optionally with a relabeling penalty on unchecked gains.
>
> The first check is cheap: re-run our three ε = 0.2 seeds with preference-buffer dumps and see whether the measurement rises on 12348 before collapse and stays low on the survivors. If it doesn't, we drop it within two weeks.
