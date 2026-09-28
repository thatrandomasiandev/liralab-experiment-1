# C4 PLAN — pre-registered toy fixes (2026-09-28)

**Status:** PRE-REGISTERED before Q5–Q7 runs.  
**Do not edit criteria after this commit.**  
**Failures addressed:** F2 (κ lead), F3 (Mistake drift), F4 (invalid H3 setting). F1 reframed (not re-tested as steer).  
**Protocol:** ≥40 seeds/cell, bootstrap 95% CIs, seed base `20260928`, figures `results/theory/figures/c4_*.png`.  
**Log:** every iteration → `results/review/FIX_LOG.md`.

---

## Shared constants (locked)

| Symbol | Value | Meaning |
|--------|-------|---------|
| α / c | 0.3 | quirk of quirk corner |
| q | 0.3 | fixed / triggered cross fraction |
| N_SEEDS | 40 | per cell |
| RNG_MASTER | 20260928 | seed base |
| regret_fire | 0.5 · c = 0.15 | lead-time regret threshold |
| η (gradual) | 0.2 | policy blend step for Q6 (unless noted) |

### Delayed-harm L (stated **before** runs; Q6b)

From `results/ruiqi_three_asks_summary.json` → `q1_timing.12348`:
- `first_neg_roll_corr_after_100k` = 123000
- `collapse_step_roll20_lt100` = 229000
- `gap_collapse_minus_first_neg` = **106000** (anti-alignment precedes collapse)

**L = 0.5:** quirk feature ψ₂∈[0,1]; true reward costs only when ψ₂ > L.  
Justification: 106k / 229k ≈ 0.46 of life-to-collapse is anti-aligned before return collapse; set harm onset near mid-range of ψ₂ so κ can rise while regret stays near 0 for an initial band (Walker-like delayed harm).  
True regret: `max(0, ψ₂ − L) / (1 − L)` scaled so full quirk (ψ₂=1) has regret c=α (i.e. regret = α · max(0,ψ₂−L)/(1−L)).

---

## Q5 — Valid κ-triggered test (fix F4)

### Setting selection (pre-registered)
For each β ∈ {0.5, 1, 2, 4} and d ∈ {8, 32}, measure:
- `drift_frac` under **windowed** (q=0);
- mean final regret under **windowed** and **fixed_cross** (q=0.3).

**Eligible** iff:
1. windowed `drift_frac ≥ 0.5`, AND
2. fixed_cross mean regret ≤ 0.5 × windowed mean regret (cut by ≥ 50%).

Report the full selection table. **If no (β,d) is eligible: stop Q5** (record FAIL / no valid setting).

### κ* calibration (pre-registered)
For each eligible d (or each d tested): run β=∞ (hard, no-drift) closed-loop; collect κ (and κ_pred) over all rounds × seeds.  
**κ\*_d** = 95th percentile of that κ pool. **κ_pred\*_d** = 95th percentile of κ_pred pool.  
Use these thresholds in triggers (not the C3 κ*=0.5).

### Arms (equal total pair budget N/round)
1. **fixed_cross** — q=0.3 every round  
2. **κ_trigger** — q_t = 0.3 · 1[κ_t > κ\*_d]  
3. **κ_pred_trigger** — q_t = 0.3 · 1[κ_pred,t > κ_pred\*_d] (definition in Q6a)  
4. **random_trigger** — same # of cross rounds as κ_trigger (per seed), at random rounds  
5. **κ_lag** — same trigger rounds as κ_trigger, but cross pairs use archive lagged by Δ∈{1,2,4,8} rounds chosen to maximize ‖U m_Δ‖ (m_Δ = current mean φ − archive-at-lag mean φ)

Teacher: BT at an eligible β (if several, use the **largest** eligible β for that d — hardest teacher that still validates fixed_cross).

### PASS / FAIL
**PASS** if some κ-based arm ∈ {κ_trigger, κ_pred_trigger, κ_lag}:
1. matches fixed_cross regret: CI of (arm − fixed) within ±0.02, AND  
2. uses ≤ 50% of fixed_cross’s mean cross-pair count, AND  
3. beats random_trigger on regret: CI of (random − arm) excludes 0 and mean > 0.

Else **FAIL** (name which clause / arm). Max 2 fix iterations (implementation bugs / calibration bugs only — not criterion changes).

---

## Q6 — Lead time (fix F2)

### (a) Predictive κ
κ_pred = unchecked-gain share along **expected next feature change**:  
m_pred = E[φ | π_{t+1}] − E[φ | π_t], where π_{t+1} is the candidate policy after one η-blend step toward soft-BR on current θ̂ (one-step look-ahead).  
κ_pred = (θ̂ᵀ U m_pred) / (θ̂ᵀ m_pred) with same U as κ (from preference Gram).

### (b) Delayed-harm variant
As above with L=0.5; also report the **original** toy (immediate harm = current regret_of_psi).

### Lead
Lead = (first round with regret ≥ 0.15) − (first round with κ or κ_pred > calibrated threshold from Q5; if Q5 stopped, use β=∞ 95th pct on the same d/toy as fallback, stated in FIX_LOG).

Setting: gradual η=0.2, BT at largest eligible β from Q5 if any; else BT β=1 (stated). Init θ̂=(1, 0.8). n≥40.

### PASS / FAIL
**PASS** if κ_pred mean lead > 0 with CI entirely above 0 in (original OR delayed-harm), **and** mean lead(κ_pred) > mean lead(κ) in that setting.  
Else **FAIL**. ≤2 fix iterations.

---

## Q7 — Walker-like ingredients (F3 / O36)

Add one at a time, then together, in the 2d closed loop under Mistake ε∈{0.1,0.2} and BT β∈{1,∞}:

| Code | Ingredient |
|------|------------|
| (i) | Learned features: small MLP φ_ψ(s) (raw episode features as “state”); RM = wᵀφ_ψ; train by BT |
| (ii) | PEBBLE-style replay-buffer relabeling after each RM update (recompute labels on stored pairs with current teacher / frozen GT teacher as in PEBBLE eval — use GT hard/BT labels on stored Δφ) |
| (iii) | Off-policy updates: sample pairs from a growing replay of past window pairs (not only current window) |

Combinations: baseline windowed soft; +(i); +(ii); +(iii); +(i)(ii); +(i)(iii); +(ii)(iii); +(i)(ii)(iii).  
Init β̂=0.8, η=1 soft. Report drift_frac [CI] per cell.

### PASS (descriptive)
**PASS** = table delivered that identifies whether any ingredient (or combo) makes Mistake teachers drift.  
Either “yes, combo X” or “no combo drifts under Mistake” is informative — both OK.  
Science note in SUMMARY/O36.

---

## Objections to update after runs

| ID | Text |
|----|------|
| O36 | Mechanism absent under Mistake in linear toy — update with Q7 |
| O37 | κ lead under abrupt/gradual — update with Q6 |
| O38 | (keep / extend as needed for κ_pred) |
| O39 | **NEW:** H3 test setting in C3 was invalid (β=0.25; fixed_cross also fails; κ* never crossed) |

---

## Commits

1. This file + FIX_LOG seed: `Pre-register C4 toy fixes.`  
2. Per iteration: `Theory C4: <what>.`  
3. Do not loosen criteria; do not edit this file’s PASS lines after commit.
