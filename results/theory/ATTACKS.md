# ATTACKS — theory package (C8)

| # | Attack | Answer |
|---|--------|--------|
| A8 / F5 | Cross-time / contrast should fix drift | **Q8 FAIL** under corrected metric too (C8 unchanged). |
| A15 / F5 | Pessimism (checked / LCB / z·SD) should fix drift | **Q9 FAIL** (C8 unchanged). |
| F6 / O41 | κ_gated AUROC 0.945 is a real detector | **Reject.** C8 root cause: AUROC without midranks + nan→0 ties. Midrank ≈0.53. |
| O36 / O42 | Soft-BT “drifts” in high-d toy | **Legacy regret was scale-confounded (C8 reversed).** Corrected: windowed soft-BT regret_fire drift_frac=0 in C4 cells. |
| O40 / O43 | No toy fix / only sharp teacher | **Withdrawn for ceiling.** C8: nuisance-zeroing + θ★ cut ≥50% (nuisance_cause). Q8/Q9 still not a closed-loop fix. |
| Sanity | Metric must reward knowing θ★ | **Now enforced** (`test_oracle_env_sanity`). |

## Hostile reviewer should reject

- Any C4–C7 **legacy** HD regret / soft-teacher-bottleneck number as paper evidence.  
- C6 κ_gated AUROC 0.945.  
- Method claims from Q8/Q9 (still FAIL).  
- Pre-C6 2d soft-BT drift (optimization artifact).

## C9 (appended 2026-09-29)

| # | Attack | Answer |
|---|--------|--------|
| O45 | C8 drift_frac=0 shows drift is absent | **Reject as evidence of absence.** 0.15 is 0.96·R_max. Secondary r̃>0.5 fires (0.57 at temp 0.2, d=32, β=0.5). |
| Prediction | Drift rises with concentration and is ~0 when diffuse | **Not what the linear toy shows.** Primary greedy stays under a stable 0.5 bar (0 eligible cells). β=1 stays low. |
| O40 | A fix halves regret where drift occurs | **Still FAIL.** Q8 and Q9 do not pass in ≥2 cells with primary drift ≥ 0.5. |
| Ceiling | Nuisance-zeroing is the cause (C8) | **Not where primary drift occurs.** The one such ceiling cell reads generic estimation; price 10×. |
| O41 | Within-teacher κ_abs detects drift | **FAIL** with a valid pre-update window. AUROC ≈ 0.5. |

Also reject: “the linear toy exhibits self-reinforcing drift once the policy concentrates,” and the same sentence for this MLP+Mistake entropy sweep.
