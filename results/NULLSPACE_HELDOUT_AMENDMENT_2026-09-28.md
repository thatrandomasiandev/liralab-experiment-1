# Amendment: held-out H1 metric \(M\) := freeze κ (null-space)

**Date:** 2026-09-28  
**Parent plan (locked, not edited):** `results/HELD_OUT_FREEZE_RM_GRID_PLAN.md`  
**κ definition source:** `results/NULLSPACE_PHASE1_PREREG.md` + `results/NULLSPACE_PHASE1_PREREG_AMENDMENT_2026-09-28.md`  
**Why an amendment (not an edit):** the grid plan is committed; repo rule forbids editing locked `*PREREG*` / `*AMENDMENT*` / `HELD_OUT_FREEZE_RM_GRID_PLAN.md`. This file only names \(M\).

---

## Data / peeking declarations (hard)

- **No held-out seed data exists or has been seen** for 21021–21030 (or 2110x / 2202x). Default inventory assumption in the grid plan stands: train H1 from scratch.
- **Phase 1 results are not yet known.** Phase 1 / oracle / planted jobs may be queued; this amendment does **not** inspect any Phase 1 output.
- **H1 analysis will not be run until Phase 1 has a committed verdict.**  
  - If Phase 1 **PASS** → proceed to H1 scoring under the grid plan’s claim (Spearman / directional check of \(M\) vs held-out acc).  
  - If Phase 1 **FAIL** → still train/score H1 runs if submitted, but **\(M\) is reported descriptively only, with no prediction claim** (no “\(M\) beats held-out acc”).

---

## Only change to the locked claim object

The grid plan leaves candidate \(M\) as “a freeze-time RM usefulness score … pre-registered on development only.” This amendment **defines** that score:

> **\(M\)** := **member-mean κ** (`kappa_mean`) at the **last archive step with \(t \le\) freeze** (freeze = **190 000** env steps / last RM update before feedback budget exhausts), using the Phase 1 amendment’s **per-member** definitions:
>
> - \(F_k\) from member \(k\)’s \(g\) on train preference pairs  
> - \(\tau_k = 0.05 \times\) mean positive eigenvalue of \(F_k\)  
> - \(U_k = \tau_k (F_k + \tau_k I)^{-1}\)  
> - \(m_k =\) mean_ep \(g_k(\mathrm{archive}_t) -\) mean_ep \(g_k(\mathrm{archive}_{t-\Delta})\) with **\(\Delta = 40\,000\)** (nearest-archive lag rule as in the Phase 1 amendment)  
> - \(\kappa_k = (w_k^\top U_k m_k) / (w_k^\top m_k)\)  
> - \(M = \mathrm{mean}_k \kappa_k\)

Baselines for comparison remain those named in the grid plan (e.g. `acc_heldout` at freeze). Collapse / final-return labels unchanged (grid plan §3; same roll20 &lt; 100 at/after 150k rule as Phase 1 amendment).

---

## Run protocol (H1)

Follow `HELD_OUT_FREEZE_RM_GRID_PLAN.md` §2 **exactly** (env, ε=0.2, `max_feedback=1000`, 500k steps, interact/unsup/reward knobs, freeze 190k, seeds **21021, 21022, 21023**), **plus**:

- `dump_nullspace=true` (prefbuf + archive dumps required to compute κ)  
- `deterministic=true` (and job `CUBLAS_WORKSPACE_CONFIG=:4096:8` as in Phase 1 null-space jobs)

Job: `carc/jobs/nullspace_heldout_h1_walker.job`. Experiment tag remains in the held-out family (`PEBBLE_causal_heldout_m0.2` or a `_nullspace` suffix if needed to avoid clobbering a future non-dump re-run — job file states the exact string).

Everything else in the grid plan (seed partitions, H2/H3 gates, n floors, non-pooling of development) is **unchanged**.

---

## Ready / Not evidence / To claim

1. **Ready:** \(M\) named before held-out training/scoring; H1 seeds and protocol locked; analysis gated on Phase 1 verdict.
2. **Not evidence yet:** Any held-out κ, Spearman, or directional H1 result (no held-out data; analysis deferred).
3. **To claim** “\(M\) predicts better than held-out acc”: Phase 1 committed PASS + H1+H2 (n≥8) under the grid plan, development excluded, mean±variability / Spearman as planned.
