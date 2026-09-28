# C5 PLAN — pre-registered toy fixes (2026-09-28)

**Status:** PRE-REGISTERED before Q8–Q11 runs.  
**Do not edit criteria after this commit.**  
**Failures:** F5 (cross-time cuts ≤11%), F6 (κ no-drift p95=1.0).  
**C4 “take fixed cross-time to Walker” is NOT adopted** — unsupported by Q5 table.  
**Protocol:** ≥40 seeds/cell, bootstrap 95% CIs, seed base `20260928`, figures `results/theory/figures/c5_*.png`.  
**Log:** every iteration → `results/review/FIX_LOG.md`. ≤2 iters/question; never loosen criteria.

---

## Shared settings (locked)

### Drift cells for Q8–Q9 (from C4 Q5, windowed drift ≥ 0.5)
| d | β |
|---|---|
| 8 | 0.5, 1.0 |
| 32 | 0.5, 1.0 |

### Protocol knobs
| Symbol | Value |
|--------|-------|
| η | 0.2 |
| N (pairs/round) | 100 |
| q | 0.3 |
| T | **{12, 48}** — report both; PASS criteria apply **per T separately** |
| N_SEEDS | 40 |
| RNG_MASTER | 20260928 |
| α / c / regret_fire | 0.3 / 0.3 / 0.15 |
| No-drift cell (Q9 cost) | β=4, same d∈{8,32}, η=0.2, N=100 |

Clean-frozen archive (as C4 iter1) unless an arm specifies otherwise.

---

## Q8 — Fix F5 via contrast + horizon

### Arms (equal total budget; q=0.3 for cross arms)
1. **windowed** — q=0  
2. **fixed_cross** — q=0.3 uniform current vs clean archive (C4)  
3. **oldest_cross** — q=0.3 current vs *oldest* archive slice (first clean batch only; same frozen pool ordered by age — use earliest samples)  
4. **contrast_cross** — q=0.3 pairs chosen from a 10× candidate pool maximizing |⟨Δφ, m̂⟩| where m̂ = unit vector of (current mean φ − archive mean φ)

### PASS / FAIL
**PASS** if some arm ∈ {fixed_cross, oldest_cross, contrast_cross} cuts regret ≥ 50% vs windowed  
(i.e. mean_arm / mean_windowed ≤ 0.5 **and** bootstrap CI of the **cut ratio** excludes 1 — equivalently: CI of (windowed − arm)/windowed is entirely above 0.5, **or** CI of arm/windowed entirely below 0.5)  
in **≥ 2 of the 4** drift cells, at **T=12 or T=48** (either horizon counts; report both).

Else **FAIL**. ≤2 fix iterations (implementation only).

---

## Q9 — Fix F5 via directional pessimism

### Arms
1. **windowed** (baseline)  
2. **windowed + checked_reward** — policy soft-BR on  
   \(r_{\mathrm{chk}}(\phi)=\hat\theta^\top\phi - \lambda\,|\hat\theta^\top U\phi|\),  
   λ ∈ {0.5, 1, 2} (report all; PASS may use any λ)  
3. **windowed + ensemble_LCB** — 5-member bootstrap BT-MLE ensemble; optimize mean − λ·std of \(\hat r\), same λ grid  
4. **fixed_cross + checked_reward** — fixed_cross queries + checked_reward policy (best λ from (2) if multiple PASS, else report all)

### No-drift cost
Same arms at β=4 (no-drift cell): report true regret.  
**Matched no-drift cost:** checked_reward no-drift regret ≤ windowed no-drift regret + 0.01 (mean).

### PASS / FAIL
**PASS** if for some λ:
1. checked_reward cuts regret ≥ 50% vs windowed in ≥ 2 drift cells (same cut rule as Q8; T∈{12,48} each counted), AND  
2. that λ beats ensemble_LCB at matched no-drift cost:  
   - checked no-drift regret ≤ windowed_nd + 0.01, AND  
   - checked drift-cell regret ≤ ensemble_LCB drift-cell regret (mean) in those ≥2 cells  
   (or: ensemble fails the no-drift cost while checked passes — then checked “beats” on the cost constraint).

Else **FAIL**. ≤2 iters.

---

## Q10 — Fix F6, κ specificity

### Definitions (pre-registered)
- **s** = std of \(\hat\theta^\top\phi\) over the current window’s on-policy samples (reward-scale normalizer). If s < 1e-8, set s=1e-8.  
- **κ_abs** = \((\hat\theta^\top U m) / s\) with m = current mean φ − archive mean (not ratio over \(\hat\theta^\top m\)).  
- **κ_gated** = κ (original ratio) if \(\hat\theta^\top m > 2\cdot\mathrm{SE}\), else undefined (excluded from AUROC as non-alert / score = −∞ for ranking).  
  SE = std of \(\hat\theta_b^\top m\) over the 5-member bootstrap ensemble (same as Q9).  
- **Original κ** = \((\hat\theta^\top U m)/(\hat\theta^\top m)\) when |θ̂ᵀm|>1e-8 else undefined.

### Specificity / AUROC
Per seed: score = max over rounds **before** first regret ≥ 0.15 (if never, max over all rounds).  
Positives: drift cells (d,β)∈{(8,0.5),(8,1),(32,0.5),(32,1)}, T=12.  
Negatives: β=∞ (or β=4) no-drift, same d, T=12.  
AUROC for separating drift vs no-drift seeds; bootstrap CI over seeds.

### PASS / FAIL
**PASS** if κ_abs **or** κ_gated reaches AUROC ≥ 0.8 with CI excluding 0.5.  
Report original κ AUROC for comparison.

### Lead re-run
If a variant PASSes: threshold = p95 of that variant under no-drift (β=∞).  
Re-run Q6-style lead (η=0.2, BT β=1, 2d or same hd cell; report which) with that threshold; report lead CI.  
Lead PASS not required for Q10 PASS (specificity is primary); report lead honestly.

≤2 iters.

---

## Q11 — Descriptive (extends Q7)

In the MLP-feature toy with Mistake ε=0.2:  
Report principal angle between the **raw drift direction** e₂ (or m in raw state) and the **column span of the learned feature Jacobian / feature map** over time, separately for drifting vs non-drifting seeds.

No binary PASS/FAIL — deliverable PASS if table/figure landed.

---

## Objections after runs

| ID | Action |
|----|--------|
| O36–O38 | Reopen or adjust with C5 evidence |
| O40 | **NEW:** no fix works in the toy closed loop (if Q8 and Q9 both FAIL) |
| O41 | **NEW:** κ ratio non-specific (F6; update with Q10) |

---

## Commits

1. This file + FIX_LOG F5/F6: `Pre-register C5 toy fixes.`  
2. Per iteration: `Theory C5: <what>.`
