# Pre-registration: Stoc vs Mistake teacher at matched label accuracy (Walker)

**Status:** PRE-REGISTERED before any Stoc-teacher null-space job is created or submitted.  
**Date:** 2026-09-28  
**Repo:** LIRALab Experiment 1  
**Toy prior:** `results/theory/SUMMARY.md` H1 — BT / Stoc teachers produce null-space drift; Mistake does not (in the toy).  
**Calibration (committed before this file’s use):** `results/calib/stoc_beta_calibration.json` (commit `9e9aa9f`).

**Forbidden before lock:** peeking Phase 1 / base-rate / held-out GPU outputs to choose β or seeds.  
**This file must be committed before** `carc/jobs/nullspace_stoc_teacher_walker.job` is used for submit.

---

## Claim under test

At **matched overall scripted-teacher label accuracy** vs ground truth, a B-Pref **Stoc** teacher (`teacher_beta > 0`, BT soft labels) produces a **higher PEBBLE collapse rate** on Walker-walk than the **Mistake** teacher (`teacher_beta=-1`, `teacher_eps_mistake=0.2`).

**Falsifier:** collapse rate(Stoc β_match) ≤ rate(Mistake ε=0.2) (Fisher exact one-sided p ≥ 0.05, or point estimate not higher).

---

## Calibration lock (β)

From `results/calib/` (fresh rollouts of Exp1 multiseed actors + untrained policy; PEBBLE `get_queries` with `size_segment=50`; GT = rational segment-sum labels):

| Quantity | Value | Notes |
|----------|-------|-------|
| Mistake ε=0.2 acc @ mid_90k | **0.800** | MC on fixed pair set |
| **β_match** | **0.25** | Stoc expected acc @ mid_90k = **0.813** |
| **β_high** | **0.50** | Stoc expected acc @ mid_90k = **0.895** |

**Conservative rule (locked):** match on stage `mid_90k` (middle of the Exp1 labeling window). Among grid β with |acc_expected − Mistake_acc| ≤ 0.02 at that stage, take the **largest** β (hardest Stoc still matched). Harder Stoc makes “more collapses than Mistake” harder to obtain → conservative for H1. β_high: same rule targeting 0.90.

**Honesty:** Stoc accuracy depends on reward scale / policy stage (untrained ≪ early ≪ mid ≈ late). Secondary logs will report realized label accuracy over training. Matching is **not** bit-exact overall-training accuracy; it is mid-window expected BT accuracy ≈ Mistake ε=0.2.

B-Pref’s default “Noisy” teacher (`teacher_beta=1`) is **much** more accurate (~0.94 @ mid) than Mistake ε=0.2 — do **not** use β=1 for this matched comparison.

---

## Arms

All arms: Walker-walk PEBBLE, `max_feedback=1000`, `num_train_steps=500000`, `dump_nullspace=true`, `deterministic=true` (+ `CUBLAS_WORKSPACE_CONFIG=:4096:8`), same Hydra knobs as `nullspace_baserate_walker.job` S1 except teacher and seed.

| Arm | Teacher knobs | n seeds | Seed block |
|-----|---------------|---------|------------|
| **M** | Mistake: `teacher_beta=-1`, `teacher_eps_mistake=0.2` | 10 | **21051–21060** |
| **S_match** | Stoc: `teacher_beta=0.25`, `teacher_eps_mistake=0` | 10 | **21061–21070** |
| **S_high** | Stoc: `teacher_beta=0.50`, `teacher_eps_mistake=0` | 10 | **21071–21080** |

Shared: `teacher_gamma=1`, skip/equal = 0, `feed_type=0`, `num_interact=20000`, `num_unsup_steps=9000`, `reward_batch=100`, `reward_update=50`, `segment=50`, actor/critic lr `5e-4`, `activation=tanh`, causal metrics on as in baserate job.

**Dose check (S_high):** prediction `rate(S_match) ≥ rate(S_high)` (softer BT → more collapses). Not required for primary PASS; report only with CI.

---

## Seed collision check

**Reserved elsewhere (do not reuse):**

| Block | Source |
|-------|--------|
| 12345–12348, 20001–20002, 20011–20012 | Exp1 / multiseed / Phase 1 / oracle |
| 21021–21030 | Held-out Fork A |
| 21031–21050 | Base-rate S1/S2 (`BASE_RATE_PREREG.md`) |
| 21101–21103 | Optional Oracle held-out |
| 22021–22023 | Quadruped reserved |
| 30001–30003 | Planted mechanism |

**This experiment:** **21051–21080**. No collision with the table above or current `carc/jobs/*.job` seed lists.

**Mistake arm vs base-rate S1:** Arm M uses **different seeds** from base-rate S1 (21031–21040). Pooled comparison of Arm M with base-rate S1 Mistake runs is **secondary only** (protocol / determinism may differ in logging; do not use pooled n for primary Fisher).

---

## Primary endpoint

**Collapse / failure** (Phase 1 amendment / Exp1 roll20 rule — quote locked):

> Failure = first env step **≥ 150 000** where the rolling mean over the last **20 training episodes** of true episode return (`train.csv` `true_episode_reward`; fallback `causal_window.csv` `true_return`) is **&lt; 100**.

A seed is a failure if that event occurs within the 500k run; else success.

**Primary contrast:** collapse rate(S_match) vs rate(M), n=10 each.

**Stats (pre-specified):**

- Point estimates \(\hat p_S\), \(\hat p_M\) with **Wilson 95% CIs**.
- Difference \(\hat p_S - \hat p_M\) with Wilson or Newcombe CI (report both point and CI).
- **Fisher’s exact test** (one-sided alternative: Stoc > Mistake) on the 2×2 table; also two-sided for honesty.

**Primary PASS:** \(\hat p_S > \hat p_M\) and one-sided Fisher p < 0.05.  
**Primary FAIL:** \(\hat p_S \le \hat p_M\), or one-sided p ≥ 0.05.  
Underpowered null (small n): state underpowered; do not flip claim.

---

## Secondary (report only — no PASS/FAIL)

1. **κ trajectories** per arm (`dump_nullspace=true`): mean ± seed band of `kappa_mean` vs step; no claim that κ separates teachers.
2. **Realized label accuracy** over training (teacher vs GT on queried pairs, if logged; else from reward_update / preference buffer instrumentation already in causal metrics). Compare to calibration curve.
3. Dose: rate(S_match) vs rate(S_high).
4. Optional pooled M ∪ base-rate S1 Mistake — **secondary only**; primary remains Arm M alone.

---

## Non-claims

- Not a held-out Fork A claim; not Phase 1 κ kill-test.
- Not “any Stoc (e.g. β=1) collapses more than Mistake.”
- Not proof of the toy Fisher mechanism on Walker — only the directional rate prediction at matched accuracy.
- GT env reward is for eval / collapse definition / teacher GT only; learner trains on \(\hat r\).

---

## Job artifact

- Job: `carc/jobs/nullspace_stoc_teacher_walker.job` (array 0–29; written **after** this prereg is committed).
- Experiment tags: `PEBBLE_nullspace_stoc_mistake_m0.2_fb1000`, `PEBBLE_nullspace_stoc_beta{β}_fb1000`.

---

## Ready / Not evidence / To claim

1. **Ready:** β_match / β_high from committed calibration; seed block; collapse rule; primary Fisher/Wilson protocol.
2. **Not evidence yet:** any Walker collapse rates under Stoc (jobs not run).
3. **To claim H1 on Walker:** finish all 30 seeds; primary contrast only on Arm M vs S_match as specified above.
