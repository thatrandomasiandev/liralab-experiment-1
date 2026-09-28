# Base-rate pre-registration (O10): PEBBLE failure rate for method-pilot setting

**Locked:** 2026-09-28, before any base-rate GPU job file exists or is submitted.  
**Objection:** O10 (`results/review/OBJECTIONS.md`) — failures rare at ε=0.2 (dev 1/3) → stress setting must not invent a fluke.  
**Plan:** `results/NULLSPACE_DRIFT_PLAN.md` §7 Phase 4 / §9; choose pilot setting after measuring base failure rate.  
**Purpose:** estimate the Walker Mistake PEBBLE collapse rate under two candidate settings so the **method pilot** can pick a setting with enough failures. **Report only** — no method arms, no κ PASS/FAIL, no held-out claim.

---

## Non-claims (hard)

1. These runs do **not** enter Phase 1 PASS/FAIL or any Phase 1 secondary verdict.
2. These runs are **not** held-out Fork A seeds; they do **not** support Spearman(M, return) or any H1/H2 claim.
3. **κ from these runs is not used for any Phase 1 or held-out claim.** After Phase 1 has a committed verdict, κ (and related dumps) from base-rate runs may be used only as **exploratory development** data for probe / method design.
4. No results are recorded in this file. Analysis happens only after jobs finish and this prereg stays unchanged.

---

## Settings (ordered)

| ID | ε (Mistake) | `max_feedback` | Role |
|----|-------------|----------------|------|
| **S1** | 0.2 | 1000 | Current Exp1 / multiseed protocol |
| **S2** | 0.3 | 500 | Stress (higher noise, lower budget) |

Pilot-setting rule (locked, applied **after** both rates are reported): choose the **first** setting in order S1 → S2 whose estimated failure rate is **≥ 30%**. If neither meets ≥ 30%, do not invent a third setting here; open a dated amendment.

---

## Seeds (collision check)

| Setting | Seeds (n=10 each) |
|---------|-------------------|
| S1 | **21031–21040** |
| S2 | **21041–21050** |

**Checked against:** `HELD_OUT_FREEZE_RM_GRID_PLAN.md` (held-out **21021–21030**; optional Oracle **21101–21103**; quadruped reserved **22021–22023**), development / multiseed (**12345–12348**, **20001–20002**, **20011–20012**), Phase 1 / oracle / planted jobs (**12348/20011/20012**, **12345/20001/20002**, **30001–30003**), and `carc/jobs/*.job` seed lists.

**Verdict:** **21031–21050 do not collide** with any reserved block above. No reassignment needed.

Note: plan §7 Phase 4 suggested “e.g. 2103x” for *method-pilot* arms. This base-rate block **consumes** 21031–21050 for O10 only; method-pilot treatment seeds must use a later free block (amendment when pilot is preregistered).

---

## Protocol (identical knobs except setting and seed)

Same Walker-walk PEBBLE Hydra family as `carc/jobs/nullspace_phase1_walker.job`, with:

| Knob | Value |
|------|-------|
| env | `walker_walk` |
| teacher | Mistake; `teacher_beta=-1`, `teacher_gamma=1`, skip/equal = 0 |
| `num_train_steps` | **500000** (final return matches Exp1 / multiseed) |
| `num_unsup_steps` | 9000 |
| `num_interact` | 20000 |
| `reward_batch` | 100 |
| `reward_update` | 50 |
| `feed_type` | 0 |
| actor/critic lr | 0.0005 |
| `activation` | tanh |
| causal / freeze instrumentation | `enable_causal_metrics=true`, `save_rm_every_update=true`, val/fixed-ref/on-policy as Phase 1 job |
| `dump_nullspace` | **true** |
| `deterministic` | **true** (+ `CUBLAS_WORKSPACE_CONFIG=:4096:8` in job) |
| experiment tag | `PEBBLE_nullspace_baserate_m{ε}_fb{max_feedback}` |

Job: `carc/jobs/nullspace_baserate_walker.job` (array **0–19**; tasks 0–9 → S1, 10–19 → S2).

---

## Failure definition

Matches Phase 1 amendment (`results/NULLSPACE_PHASE1_PREREG_AMENDMENT_2026-09-28.md`) / Exp1 collapse rule:

> Failure = first env step **≥ 150 000** where the rolling mean over the last **20 training episodes** of true episode return (`train.csv` column `true_episode_reward`; fallback `causal_window.csv` `true_return` if needed) is **&lt; 100**.

A seed is a **failure** if that event occurs at or after 150k within the 500k run; otherwise **success**. Final true return is still logged at 500k for descriptive tables (not the pilot-selection criterion).

---

## Primary report (after runs; not filled here)

For each setting \(i \in \{\mathrm{S1},\mathrm{S2}\}\) with \(n_i=10\), \(k_i\) failures:

- Point estimate: \(\hat p_i = k_i / n_i\)
- **Wilson 95% CI** for a binomial proportion (normal \(z_{0.975}\)):

\[
\tilde p = \frac{\hat p + \frac{z^2}{2n}}{1+\frac{z^2}{n}},\quad
\mathrm{half} = \frac{z}{1+\frac{z^2}{n}}\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}
\]

Report \(\hat p_i\) and \([\tilde p - \mathrm{half},\, \tilde p + \mathrm{half}]\) per setting. Apply the ≥30% pilot rule using \(\hat p_i\) (CI reported for honesty; rule uses the point estimate unless a later amendment says otherwise).

---

## Ready / Not evidence / To claim

1. **Ready:** Seed blocks; failure definition; ordered pilot rule; Hydra protocol + job path.
2. **Not evidence yet:** Any failure rate, CI, or pilot setting choice (jobs not submitted in this lock step).
3. **To claim a base rate for O10:** complete array 0–19 under this prereg; report \(\hat p\) + Wilson 95% CI for S1 and S2; name the pilot setting by the locked ≥30% rule.
