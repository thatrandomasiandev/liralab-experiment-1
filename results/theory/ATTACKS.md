# ATTACKS — theory package (C6)

| # | Attack | Answer |
|---|--------|--------|
| A8 / F5 | Cross-time / contrast should fix drift | **Q8 FAIL (C6 SURVIVES).** Cuts ≤12% even at T=48 under exact MLE. |
| A15 / F5 | Pessimism (checked / LCB) should fix drift | **Q9 FAIL (C6 SURVIVES).** No ≥50% cut. |
| F6 / O41 | κ is a useful detector | **Split (C6).** Ratio κ AUROC≈0.10 FAIL. **κ_abs / κ_gated PASS** under converged MLE (REVERSED vs C5). Lead unchecked. |
| O36 | Mistake never drifts | Softened: MLP restores Mistake drift (Q7 SURVIVES); 2d linear soft-BT drift was artifact (C6). |
| O40 | “We have a fix for Walker” | **Reject.** Q8/Q9 still FAIL. Q10 PASS ≠ method fix. |
| O42 | Toy soft-BT drift / “no fix” are optimization artifacts | **Partly.** 2d soft-BT drift **was** under-converged/truncated MLE. High-d drift + Q8/Q9 FAIL **survive** exact MLE. Q10 FAIL did **not** survive. |

## Hostile reviewer should reject

- Pre-C6 2d soft-BT drift / H1 “soft drifts more” numbers (warm-start artifact; audited in C6).
- Any method claim (cross-time, steer, checked_reward) as theory-backed for Walker from C3–C5.
- Treating C4’s “recommend fixed_cross” as adopted — **explicitly withdrawn**.
- Citing C5 Q10 FAIL after C6 REVERSED without noting κ_abs/κ_gated PASS.
