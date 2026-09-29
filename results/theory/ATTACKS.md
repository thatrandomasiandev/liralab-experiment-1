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
