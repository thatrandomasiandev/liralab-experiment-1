# Amendment to STOC_TEACHER_PREREG.md — accuracy-matched BT teacher

**Date:** 2026-09-28  
**Parent prereg:** `results/STOC_TEACHER_PREREG.md` (committed `835d62f`)  
**Calibration:** `results/calib/` (`9e9aa9f`)  
**Data seen before this amendment:** **none.** No Stoc-teacher job has been submitted; no Walker Stoc / bt_matched collapse data exists. CARC array not run. This amendment is motivated by a **design confound in the parent**, not by any outcome.

**Why amend (not edit):** parent prereg is committed. Repo rule: never edit a committed `*PREREG*.md`; add a dated amendment.

---

## Confound being fixed

Parent locked Stoc `teacher_beta=0.25` so expected BT accuracy ≈ Mistake ε=0.2 **only at the mid_90k policy stage**. Calibration shows the same β gives ~0.53 (untrained) and ~0.67 (30k). Integrated over the labeling window (~10k–190k), Stoc realized accuracy is likely **well below** Mistake’s ~0.80. That mixes **noise structure** (soft on small |ΔR|) with **noise amount** (more errors early).

**Fix:** primary Stoc arm becomes **`teacher_mode=bt_matched`** with `target_acc=0.80`: each query batch bisects β_t so **expected** BT accuracy on that batch equals 0.80, then samples labels. Accuracy is held at target every batch; the remaining difference from Mistake is structure only.

Also: parent assumed realized label accuracy would be logged; it was not. This amendment requires `log_teacher_acc=true` and prefbuf `r_seg1` / `r_seg2`.

---

## Status lock

- No job submitted under parent or this amendment at the time of writing.  
- No experimental results to report or invent.  
- Job file `carc/jobs/nullspace_stoc_teacher_walker.job` will be updated **after** this amendment is committed.

---

## Arms (revised)

All arms: Walker-walk PEBBLE, `max_feedback=1000`, `num_train_steps=500000`, `dump_nullspace=true`, `deterministic=true`, **`log_teacher_acc=true`**, same remaining Hydra knobs as parent / baserate S1.

| Role | Arm id | Teacher | Seeds | Notes |
|------|--------|---------|-------|-------|
| **PRIMARY** | **M** | Mistake: `teacher_mode=default`, `teacher_beta=-1`, `teacher_eps_mistake=0.2` | **21051–21060** | unchanged block |
| **PRIMARY** | **A80** | `teacher_mode=bt_matched`, `target_acc=0.80`, `teacher_eps_mistake=0` | **21061–21070** | **reassigned from parent S_match** |
| **SECONDARY** | **S_match** | Fixed Stoc: `teacher_mode=default`, `teacher_beta=0.25`, `teacher_eps_mistake=0` | **21071–21080** | **reassigned from parent S_high**; “standard B-Pref Stoc” |

**Dropped from this batch:** parent **S_high** (fixed β=0.5). Dose check moves to a **possible later** arm: `bt_matched` with `target_acc=0.90` (new seeds; not part of this array).

### Seed-to-arm reassignment (explicit)

| Seeds | Parent (`835d62f`) | This amendment |
|-------|--------------------|----------------|
| 21051–21060 | M (Mistake ε=0.2) | **M** (unchanged) |
| 21061–21070 | S_match (Stoc β=0.25) | **A80** (`bt_matched`, target_acc=0.80) |
| 21071–21080 | S_high (Stoc β=0.5) | **S_match** (fixed Stoc β=0.25, secondary) |

No new seed integers; no collision with held-out / base-rate / planted / oracle blocks listed in the parent.

---

## Primary endpoint (unchanged rule)

Collapse / failure = Phase 1 amendment roll20 rule:

> Failure = first env step **≥ 150 000** where the rolling mean over the last **20 training episodes** of true episode return (`train.csv` `true_episode_reward`; fallback `causal_window.csv` `true_return`) is **&lt; 100**.

**Primary contrast:** collapse rate(**A80**) vs rate(**M**), n=10 each.

**Stats:** Wilson 95% CIs on each rate; Fisher’s exact **one-sided** (alternative: A80 > M); two-sided reported for honesty.

**Prediction:** `rate(A80) > rate(M)`.

**PASS / FAIL:** as parent (point estimate A80 > M and one-sided Fisher p < 0.05 → PASS; else FAIL; underpowered null stated honestly).

---

## Pre-registered accuracy check (new)

After runs, report `teacher_acc_cum` (and batch series) per arm from `reward_update_metrics.csv`.

- If |`teacher_acc_cum`(M) − `teacher_acc_cum`(A80)| **> 0.02** at end of labeling (or final logged cum), the primary comparison is reported as **“accuracy not matched”** with the observed gap. Still report collapse rates and Fisher, but do **not** claim a clean structure-only contrast.
- If the gap is ≤ 0.02, treat accuracy as matched for the primary claim.

Secondary S_match: report its `teacher_acc_cum` vs calibration expectation (likely below 0.80 overall) — descriptive only.

---

## Secondary (report only)

1. κ trajectories per arm (`dump_nullspace=true`).  
2. Fixed Stoc β=0.25 collapse rate vs M / A80 (structure+amount confound; not primary).  
3. Logged `teacher_beta_t` series under A80.  
4. Optional pooled M ∪ base-rate S1 — secondary only (different seeds; parent note stands).  
5. Offline recomputation of teacher accuracy from prefbuf `r_seg1` / `r_seg2` + labels.

---

## Mechanism note (theory C4 Q7)

Learned features can make **Mistake** teachers drift too. This test measures what **soft / margin-dependent** labels **add** relative to Mistake at matched accuracy — **not** whether Mistake can fail on Walker.

---

## Instrumentation (required)

- `log_teacher_acc=true` → per RM update: `teacher_acc_batch`, `teacher_acc_cum`, `teacher_ties` (and β_t when bt_matched).  
- prefbuf dumps include `r_seg1`, `r_seg2` (true segment-sum returns).

---

## Non-claims (carry forward + update)

- Not held-out Fork A; not Phase 1 κ kill-test.  
- Primary is **A80 vs M**, not fixed β=0.25 vs M.  
- Fixed β=0.25 remains secondary (“standard B-Pref Stoc”), not accuracy-matched.  
- GT reward is eval / teacher / collapse only.

---

## Job

`carc/jobs/nullspace_stoc_teacher_walker.job` — array **0–29**; tasks 0–9 M, 10–19 A80, 20–29 S_match. Updated **after** this file is committed.

---

## Ready / Not evidence / To claim

1. **Ready:** confound named; arms/seeds reassigned; accuracy-check rule; primary stats unchanged in form.  
2. **Not evidence yet:** any Walker rates (no jobs run).  
3. **To claim structure-only H1 on Walker:** finish M vs A80 with accuracy gap ≤ 0.02 and primary PASS rule above.
