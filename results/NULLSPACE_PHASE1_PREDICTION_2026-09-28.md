# Pre-data prediction for Phase 1 (2026-09-28)

This note is written before any Phase 1, oracle, planted-drift, held-out, or Stoc-teacher run output exists on this machine. A local search under `BPref/exp` and `results/` found no directories or files named with `nullspace_phase1`, `nullspace_oracle`, `nullspace_planted`, `nullspace_heldout`, or `nullspace_stoc`. Only smoke-run material (and unrelated preregistration markdown) is present. Nothing below changes a rule, a metric, or a threshold; it only records an expectation before the data exist.

The converged-fit toy audit C6 (commit `a72943e`) found that the **ratio** form of κ — the Phase 1 primary metric locked in `results/NULLSPACE_PHASE1_PREREG.md` and its amendment — was anti-specific in the toy, with AUROC 0.104. Under the same audit, κ_abs and gated κ reached AUROCs of 0.999 and 0.945. The 0.999 figure is under a pending circularity check and should not be treated as settled evidence.

On that basis, the Phase 1 primary rule (ratio κ / M) is likely to fail or to be uninformative on Walker. The exploratory M_abs and M_gated analyses registered in commit `3899cc9` may still separate seed 12348 from the survivors. That is a prediction only: the preregistered primary analysis remains binding when the data arrive.
