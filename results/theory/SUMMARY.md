# Theory package SUMMARY (C8 — 2026-09-29)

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
