# Theory package SUMMARY (C5 — 2026-09-28)

**Prereg:** `C5_PLAN.md` @ `be78bfc`. C4 “fixed cross-time → Walker” **not adopted**.  
**Artifacts:** `sim_c5.py`, `sim_c5_summary.json`, `figures/c5_*.png`, `FIX_LOG.md`.

---

## Q8–Q11 vs `C5_PLAN.md`

| Q | Verdict | One-line |
|---|---------|----------|
| **Q8** | **FAIL** | No arm cuts ≥50% in any of 4 cells at T=12 or T=48. Best: contrast_cross d32 β=1 T12 ratio=0.88 [0.82,0.95]. |
| **Q9** | **FAIL** | checked_reward / ensemble_LCB never cut ≥50% (all cuts ≈0.91–1.03); no-drift cost OK but useless. |
| **Q10** | **FAIL** | κ AUROC=0.26; κ_abs=0.75 [0.69,0.81] (<0.8); κ_gated=0.73 [0.65,0.76]. 2 iters. |
| **Q11** | **PASS (descriptive)** | MLP span stays aligned with raw drift dir (angle≈0 for drift and non-drift); feature map does **not** lose e₂. |

---

## Fix to take to Walker

**NONE.** No Q8/Q9/Q10 PASS. Do not take fixed cross-time, contrast/oldest cross, checked_reward, or κ_* triggers to Walker on this evidence.

### Mechanism-only paper claims that remain
1. **Linear / soft-BT closed loop:** windowed queries + soft labels → high pairwise accuracy with true regret (static Prop. + T2-dyn absorption/rate).  
2. **Teacher discrimination (H1):** softer BT ⇒ more drift; hard Mistake on known φ ⇒ little drift.  
3. **MLP + Mistake (Q7/Q11):** learned features restore Mistake drift; Jacobian still spans the drift direction (not a “lost feature” story).  
4. **κ as ratio is non-specific (O41):** no-drift p95≈1; AUROC≪0.8.  
5. **No toy closed-loop fix (O40):** cross-time / pessimism fail the ≥50% cut bar in the prereg drift cells.

---

## Q8 cut ratios (arm / windowed)

T=12 best cells still ≥0.88. T=48 no better (often ≈1.0). Horizon was not the bottleneck.

## Q9

All λ∈{0.5,1,2}, T∈{12,48}: n_cut_cells=0. Pessimism does not fix soft-BT high-d drift here.

## Q10

| score | AUROC [CI] |
|-------|------------|
| κ (ratio) | 0.26 [0.20,0.33] |
| κ_abs | 0.75 [0.69,0.81] |
| κ_gated | 0.73 [0.65,0.76] |

## Q11

drift_frac=0.18 (Mistake ε=0.2 MLP); final principal angle ≈0 for both drifting and non-drifting seeds.

---

## Ready / Not evidence / To claim

1. **Ready:** Honest FAIL on fixes; mechanism-only claim list; O40/O41.  
2. **Not evidence yet:** any Walker method that cuts collapse.  
3. **To claim a fix:** need a new prereg with a setting where *some* intervention halves regret — not found under C5_PLAN.
