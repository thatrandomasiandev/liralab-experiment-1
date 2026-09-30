# Theory package SUMMARY

**Current:** C9 (`C9_RESULTS.md`). C8’s “drift_frac = 0” is a mis-scaled threshold (0.15 = 0.96·R_max at temp 0.2). Primary greedy drift does not clear 0.5 in a stable way. Q8/Q9/Q2 FAIL. The C8 section below is the scale-invariant metric result and stays.

## C9 (2026-09-29)

| Item | Status |
|------|--------|
| Threshold guards G1–G5 | **PASS** (absolute 0.15 misses r̃=0.82) |
| Linear toy, primary drift ≥ 0.5 | one boundary cell (CI [0.35, 0.65]); **0 eligible** |
| Q8 / Q9 where drift occurs | **FAIL** |
| Ceiling where primary drift ≥ 0.5 | one cell, `generic_soft_teacher_estimation`, price **10×** |
| Within-teacher κ_abs | **FAIL** (AUROC ≈ 0.5; window valid) |
| Replication | **OK** |

Paper-safe toy claims are the negative and methodological ones in `C9_RESULTS.md`. Walker was not run.

---

# C8 section (2026-09-29)

**Prereg:** `C8_PLAN.md` (`a98224f`). **Results:** `C8_RESULTS.md`.  
**Default HD metric:** unit-norm softmax + regret vs π★. Legacy: `hd_*_legacy_*`.

---

## Headline

| Item | Status |
|------|--------|
| Oracle sanity (θ★ ⇒ 0 regret) | **PASS** corrected / **FAIL** legacy (guarded) |
| C4 soft-cell regret drift | **reversed** → drift_frac 0 under corrected metric |
| C5 Q8 / Q9 | **unchanged FAIL** |
| C7 ceiling reading | **reversed** → `nuisance_cause_fix_possible` |
| C6 κ_gated 0.945 | **invalid** (AUROC without midranks + nan→0 ties) |
| Within-teacher κ_abs | still FAIL / underpowered |

---

## Paper-safe (post-C8)

1. Do **not** cite C4–C7 legacy HD regret / soft-teacher-bottleneck.  
2. Under scale-invariant evaluation, residual soft regret is cut by nuisance-oracle and θ★; cross-time/pessimism still miss the ≥50% cut bar.  
3. C6 κ_gated PASS is not Mann–Whitney-valid.

---

## Ready / Not evidence / To claim

1. **Ready:** C8 metric + guards + re-derivation + gated root cause.  
2. **Not evidence yet:** κ lead within-teacher; Walker GPU.  
3. **To claim a method:** Walker evidence under a metric that passes S1.
