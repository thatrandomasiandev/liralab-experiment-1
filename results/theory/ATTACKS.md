# ATTACKS — theory package (C5)

| # | Attack | Answer |
|---|--------|--------|
| A8 / F5 | Cross-time / contrast should fix drift | **Q8 FAIL.** Cuts ≤12% even at T=48. |
| A15 / F5 | Pessimism (checked / LCB) should fix drift | **Q9 FAIL.** No ≥50% cut. |
| F6 / O41 | κ is a useful detector | **Q10 FAIL.** Ratio AUROC 0.26; κ_abs 0.75 < 0.8 bar. |
| O36 | Mistake never drifts | Softened: MLP restores Mistake drift (Q7); features keep drift direction (Q11). |
| O40 | “We have a fix for Walker” | **Reject.** No fix PASSes in the toy closed loop. |

## Hostile reviewer should reject

- Any method claim (cross-time, steer, κ-trigger, checked_reward) as theory-backed for Walker from C3–C5.
- Treating C4’s “recommend fixed_cross” as adopted — **explicitly withdrawn**.
