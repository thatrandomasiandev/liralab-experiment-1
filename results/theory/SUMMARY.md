# Theory package SUMMARY (C6 audit — 2026-09-28)

**Prereg:** `C6_AUDIT_PLAN.md`. Solver: `fit_bt_exact` (π₀=1.0, ‖∇‖<1e-8, all pairs).  
**Full table:** `C6_AUDIT.md`. Legacy SGD kept as `fit_bt_mle_truncated_legacy`.

---

## Audit tags (C2–C5 re-runs)

| ID | Tag | One-line |
|----|-----|----------|
| R1 C2 2d closed loop | **CHANGED** | Windowed BT β=0.8 drift 0.75→**0.00** (warm-start artifact). |
| R2 C3 H1 | **CHANGED** | Soft BT drift 0.85→**0.00**; vacuous mono PASS. |
| R3 C4 Q5 | **SURVIVES** | Still no eligible (β,d); high-d windowed still drifts. |
| R4 Q7 / Q11 | **SURVIVES** | MLP+Mistake drift ≈0.28; angles ≈0; head converged. |
| R5 Q8 | **SURVIVES** | FAIL — cuts still ≲12%. |
| R6 Q9 | **SURVIVES** | FAIL — no ≥50% cut. |
| R7 Q10 | **REVERSED** | κ_abs=0.999, κ_gated=0.945 **PASS**; ratio κ=0.10 FAIL. |

---

## Paper-safe toy claims (post-C6)

1. **High-d soft BT** still drifts under windowed queries; cross-time / pessimism do **not** cut regret ≥50% (Q5/Q8/Q9).
2. **MLP + Mistake** restores drift; features keep the raw drift direction (Q7/Q11).
3. **κ_abs / κ_gated** separate drift vs no-drift under converged MLE (Q10 C6); **κ ratio** does not.
4. **2d linear soft-BT drift** is **not** safe evidence — it was an under-converged MLE artifact.

**NONE** for Walker method from Q8/Q9. Q10 is diagnostic only; lead-time not re-run in C6.

---

## Ready / Not evidence / To claim

1. **Ready:** C6 audit table; `fit_bt_exact` as forward solver; O42.
2. **Not evidence yet:** κ lead under C6 (specificity PASS but lead not re-run); Walker GPU.
3. **To claim a fix:** still need an intervention that halves high-d soft-BT regret under exact MLE.
