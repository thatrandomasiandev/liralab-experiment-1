# C6 AUDIT — converged BT-MLE re-run of C2–C5 toy results

**Prereg:** `C6_AUDIT_PLAN.md`. **Solver:** `fit_bt_exact` (SUM NLL + ½π₀‖θ‖², π₀=1.0, Newton→L-BFGS, ‖∇‖<1e-8, ALL pairs, no MAX_FIT truncation).  
**Rule:** SURVIVES if converged verdict matches original; else REVERSED or CHANGED.  
**Wall:** 9829 s (~2.7 h). Artifacts: `sim_c6_audit_summary.json`, `figures/c6_h1_teacher_drift.png`.

---

## Reversed conclusions (lead)

1. **R7 / Q10 specificity — FAIL → PASS.** Under converged MLE (no truncation), κ_abs AUROC=0.999 [0.994, 1.000] and κ_gated=0.945 [0.926, 0.964] both clear the ≥0.8 / CI>0.5 bar. Ratio κ remains useless (0.104). **Lead-time re-run was not part of this audit** (C5 only ran lead after PASS); treat specificity as restored, lead as unchecked.
2. **Qualitative soft-BT 2d drift (R1/R2) — effectively dead.** Windowed BT β=0.8 drift_frac 0.75→**0.00**; H1 soft β=0.5 drift 0.85→**0.00** (vacuous mono PASS). Pre-C6 “soft teachers drift more” in the **2d linear** toy was a warm-start / mean-ridge artifact.

---

## Full table

| result | original | converged | tag |
|---|---|---|---|
| R1 C2 closed-loop BT β=0.8 | windowed drift=0.75; cross=0.10; steer=0.12 | windowed **0.00**; cross=0.03; steer=0.17 | **CHANGED** |
| R2 C3 H1 teacher sweep | PASS; soft BT β=0.5→0.85 | vacuous PASS; all BT/Mistake/Equal drift_frac=**0.00** | **CHANGED** |
| R3 C4 Q5 selection | FAIL; no eligible (β,d) | FAIL; n_eligible=0 (high-d windowed still drifts, e.g. d8 β=0.5 drift=0.97, cut=0.96) | **SURVIVES** |
| R4 C4 Q7 MLP+Mistake | PASS_DESCRIPTIVE; mlp≈0.25 | mlp=0.275 [0.15,0.43]; base=0.00; restores=True; loss plateau ≈16.5, ‖∇‖~0 | **SURVIVES** |
| R4 C5 Q11 MLP angles | PASS_DESCRIPTIVE; drift_frac=0.18; angle≈0 | drift_frac=0.225; ang≈0; loss plateau ≈16.5 | **SURVIVES** |
| R5 C5 Q8 contrast/oldest/fixed | FAIL | FAIL (best cuts still ~0.88–0.95) | **SURVIVES** |
| R6 C5 Q9 checked / ensemble_LCB | FAIL | FAIL (all n_cut=0) | **SURVIVES** |
| R7 C5 Q10 κ / κ_abs / κ_gated | FAIL (κ_abs=0.75) | **PASS** (κ_abs=0.999; κ_gated=0.945; κ=0.104) | **REVERSED** |

---

## Mechanism note

With a converged fit and a **zero-mean Gaussian prior**, \(\hat\theta_2\) under windowed-null data (\(\Delta\phi_2\equiv 0\)) reverts to the prior mean **0**, not the warm start (unit test c). Legacy SGD often left \(\hat\theta_2\) near the warm start.

**2d linear closed loop:** soft-BT windowed drift **disappears** under exact MLE at π₀∈{0.1,1,10}. Pre-C6 2d drift was **warm-start persistence** (under-converged mean-NLL + non-washing ridge), not soft-null information accumulation.

**What still produces drift after C6:**
1. **High-d soft BT** (R3): windowed drift_frac remains high (0.5–0.97 at soft β) — not solely a 2d warm-start artifact.
2. **Learned-feature (MLP) route** (Q7/Q11): Mistake + MLP still drifts with a **converged** head (SURVIVES).
3. Not tested here: prior centered on an initial reward; deliberately biased early windows.

---

## Prior sensitivity (R1 windowed)

| π₀ | drift_frac |
|----|------------|
| 0.1 | 0.000 |
| 1.0 | 0.000 |
| 10 | 0.000 |

---

## Which toy claims are safe to put in the paper

**Safe (use C6 numbers):**
- High-d soft-BT windowed still drifts; fixed/contrast/oldest cross and pessimism still fail the ≥50% cut bar (Q5/Q8/Q9 SURVIVES as FAIL).
- MLP restores Mistake drift; Jacobian still spans the raw drift direction (Q7/Q11).
- κ **ratio** is non-specific; under converged fit, **κ_abs / κ_gated** separate drift vs no-drift at AUROC≥0.8 (Q10 REVERSED — cite C6, not C5).

**Not safe / must rewrite:**
- “Soft BT drifts in the 2d linear closed loop / H1 soft>hard” — CHANGED to near-zero; was optimization artifact.
- Any pre-C6 numeric table for 2d soft-BT drift or Q10 AUROC.

**Do not claim a Walker fix** from Q8/Q9 (still FAIL). Q10 PASS is a **diagnostic** result, not a closed-loop fix.
