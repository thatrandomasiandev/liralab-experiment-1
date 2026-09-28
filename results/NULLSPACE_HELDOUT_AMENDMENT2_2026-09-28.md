# Amendment 2: disclose prior held-out runs; reassign H1 seeds

**Date:** 2026-09-28  
**Parent plan (locked, not edited):** `results/HELD_OUT_FREEZE_RM_GRID_PLAN.md`  
**Prior amendment (locked, not edited):** `results/NULLSPACE_HELDOUT_AMENDMENT_2026-09-28.md` (`30d8fb0`)  
**Seed inventory:** `results/SEED_REGISTRY.md`  
**Why an amendment (not an edit):** committed prereg / amendment / grid-plan files must not be edited; this file corrects a false inventory claim and moves held-out seeds.

---

## Facts disclosed (verbatim from Josh’s CARC check, 2026-09-28)

- CARC job 12258788 (pebble_heldout, from the uncommitted
  `carc/jobs/causal_pebble_walker_heldout.job`) ran seeds 21021, 21022, 21023 to
  COMPLETED (started 2026-09-22T19:24, 2026-09-22T19:46, 2026-09-24T21:55).
  Output dirs are under `.../PEBBLE_causal_heldout_m0.2_..._seed2102{1,2,3}` on CARC.
- These runs predate the `dump_nullspace` hooks, so κ cannot be computed from them.
- Josh's statement on whether any of their outputs were viewed: <JOSH FILLS IN:
  "not viewed" OR "viewed: <what>">
- `results/NULLSPACE_HELDOUT_AMENDMENT_2026-09-28.md` (`30d8fb0`) states that no held-out
  seed data exists. That statement is incorrect.
- `carc/jobs/nullspace_heldout_h1_walker.job` (`4cdb210`) uses
  `experiment="PEBBLE_causal_heldout_m${EPS}"` with seeds 21021–21023, so it would write
  into the existing run directories.

---

## Correction to the prior amendment

The prior amendment (`30d8fb0`) asserted:

> **No held-out seed data exists or has been seen** for 21021–21030 (or 2110x / 2202x).

That inventory claim is **false** for 21021–21023: those seeds already completed under job **12258788**. The prior amendment was written **without CARC visibility** (no live listing of Discovery `BPref/exp` / `sacct` at lock time). This amendment supersedes that sentence for seed status; it does **not** edit `30d8fb0`.

---

## Retirement of 21021–21023 from the held-out role

- Seeds **21021, 21022, 21023** are **retired as held-out**.
- They remain ordinary non-κ Exp1-style Walker Mistake runs (no `dump_nullspace`; no κ).
- Their outputs are **not** used for any held-out claim (no Spearman / directional H1 scoring; no “\(M\) vs held-out acc” on these seeds).
- Registry status: `retired as held-out: previously run (job 12258788)`.

---

## New held-out seed assignment

Per `results/SEED_REGISTRY.md`, the next free block after Stoc (21051–21080) is **21081+**.

| Role | Seeds | Status |
|------|-------|--------|
| **H1 diagnostic (n=3)** | **21081, 21082, 21083** | reserved for held-out H1 with null-space dumps |
| **H2 paper-scale (+5 → n=8)** | **21084, 21085, 21086, 21087, 21088** | reserved; **check CARC before use** |

**No data exists for the NEW seeds** (21081–21083; likewise 21084–21088 unless CARC shows otherwise). Josh must verify emptiness with the `sacct` / `ls` command in the ops note below **before** submitting.

Former grid-plan H2/H3 block **21024–21030** remains `unknown on CARC; check before use` and is **not** the active held-out assignment after this amendment.

---

## \(M\) definition (unchanged from `30d8fb0`)

\(M\) is **exactly** as locked in `NULLSPACE_HELDOUT_AMENDMENT_2026-09-28.md`:

> **\(M\)** := **member-mean κ** (`kappa_mean`) at the **last archive step with \(t \le\) freeze** (freeze = **190 000** env steps / last RM update before feedback budget exhausts), using the Phase 1 amendment’s **per-member** definitions:
>
> - \(F_k\) from member \(k\)’s \(g\) on train preference pairs  
> - \(\tau_k = 0.05 \times\) mean positive eigenvalue of \(F_k\)  
> - \(U_k = \tau_k (F_k + \tau_k I)^{-1}\)  
> - \(m_k =\) mean_ep \(g_k(\mathrm{archive}_t) -\) mean_ep \(g_k(\mathrm{archive}_{t-\Delta})\) with **\(\Delta = 40\,000\)** (nearest-archive lag rule as in the Phase 1 amendment)  
> - \(\kappa_k = (w_k^\top U_k m_k) / (w_k^\top m_k)\)  
> - \(M = \mathrm{mean}_k \kappa_k\)

τ scale **0.05**, Δ **40k**, per-member, member-mean at last archive ≤ freeze — unchanged.

---

## Run protocol (H1) under this amendment

Same protocol as the grid plan §2 and prior amendment (Walker-walk, ε=0.2, `max_feedback=1000`, 500k, freeze 190k, `dump_nullspace=true`, `deterministic=true`), **except**:

- Seeds: **21081, 21082, 21083**
- Experiment tag: `PEBBLE_nullspace_heldout_h1_m${EPS}` (must not collide with `PEBBLE_causal_heldout_m0.2` dirs from job 12258788)
- Job: `carc/jobs/nullspace_heldout_h1_walker.job` (updated after this amendment is committed)
- Analysis still gated on Phase 1 committed verdict (same rule as `30d8fb0`)

---

## Ops note — verify empty before submit

```bash
ssh discovery 'ls -d /project2/biyik_1165/jjt_373/LIRALab-Experiment-1/BPref/exp/*/*/*/*/*/*seed21081* /project2/biyik_1165/jjt_373/LIRALab-Experiment-1/BPref/exp/*/*/*/*/*/*seed21082* /project2/biyik_1165/jjt_373/LIRALab-Experiment-1/BPref/exp/*/*/*/*/*/*seed21083* 2>/dev/null'
```

Must print **nothing**. Then sync the job and `sbatch` (commands issued separately after the job-file commit).

---

## Ready / Not evidence / To claim

1. **Ready:** prior held-out runs disclosed; 21021–21023 retired from held-out; new H1 seeds named; \(M\) unchanged; collision avoided via new experiment tag.
2. **Not evidence yet:** any κ / Spearman / directional result on new or old seeds; Josh’s viewing FILL-IN must be completed for a sealed disclosure record.
3. **To claim** held-out prediction: Phase 1 PASS + H1+H2 on **21081–21088** under this amendment, development and retired 21021–21023 excluded.
