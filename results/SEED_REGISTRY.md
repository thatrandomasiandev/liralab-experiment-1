# Seed registry — LIRALab Experiment 1

**Purpose:** single inventory of every seed / seed block used or reserved in this repo for Exp1 / null-space work.  
**Rule:** do not reuse a block for a new held-out or primary claim without checking this table and CARC.  
**Last updated:** 2026-09-28 (AMENDMENT2 held-out reassignment).

Statuses: `used-completed` | `queued` | `reserved` | `retired` | `unknown on CARC; check before use`

| Block | Purpose | Source file / commit | Status | CARC job id (if known) |
|-------|---------|----------------------|--------|------------------------|
| 12345 | Exp1 multiseed ε=0.0; null-space oracle arm; smoke / baseline Walker oracle | `carc/jobs/causal_pebble_walker_multiseed.job`; `nullspace_oracle_walker.job`; `HELD_OUT_FREEZE_RM_GRID_PLAN.md` (`79eef38`) | used-completed (multiseed); oracle job reserved / not confirmed submitted | — |
| 12346 | Mistake sweep ε=0.05 (prior sweep; not Fork A held-out) | `carc/jobs/causal_pebble_walker_mistake_sweep.job` (`SEED=12345+task`); grid plan note | used-completed (sweep) | — |
| 12347 | Mistake sweep ε=0.1 (prior sweep; not Fork A held-out) | same sweep job; grid plan note | used-completed (sweep) | — |
| 12348 | Exp1 multiseed ε=0.2 fail; Phase 1 development fail seed | multiseed job; `NULLSPACE_PHASE1_PREREG.md` (`4c851ca`) | used-completed (multiseed); Phase 1 re-run reserved / not confirmed submitted | — |
| 20001 | Exp1 multiseed ε=0.0; null-space oracle | multiseed + `nullspace_oracle_walker.job` | used-completed (multiseed) | — |
| 20002 | Exp1 multiseed ε=0.0; null-space oracle | multiseed + `nullspace_oracle_walker.job` | used-completed (multiseed) | — |
| 20011 | Exp1 multiseed ε=0.2 ok; Phase 1 development ok | multiseed; Phase 1 prereg | used-completed (multiseed) | — |
| 20012 | Exp1 multiseed ε=0.2 ok; Phase 1 development ok | multiseed; Phase 1 prereg | used-completed (multiseed) | — |
| 21021–21023 | **Former** held-out H1 (grid plan + `NULLSPACE_HELDOUT_AMENDMENT_2026-09-28.md` `30d8fb0`; job `nullspace_heldout_h1_walker.job` `4cdb210`). Also run under uncommitted `carc/jobs/causal_pebble_walker_heldout.job` as `PEBBLE_causal_heldout_m0.2` **without** `dump_nullspace` | grid plan `79eef38`; amendment `30d8fb0`; heldout job `4cdb210` | **retired as held-out: previously run (job 12258788)** — ordinary non-κ runs only; **not** used for any held-out claim | **12258788** (pebble_heldout; COMPLETED 2026-09-22…2026-09-24) |
| 21024–21030 | Former grid-plan H2 (21024–21028) + H3 (21029–21030) held-out ε=0.2 | `HELD_OUT_FREEZE_RM_GRID_PLAN.md` | **unknown on CARC; check before use** | — |
| 21031–21040 | Base-rate S1 (ε=0.2, max_feedback=1000) | `BASE_RATE_PREREG.md` (`f7b5965`); `nullspace_baserate_walker.job` (`4cdb210`) | reserved / queued (job file exists; submit status not recorded here) | — |
| 21041–21050 | Base-rate S2 (ε=0.3, max_feedback=500) | same | reserved / queued | — |
| 21051–21060 | Stoc teacher prereg Arm M (Mistake ε=0.2); amendment keeps as PRIMARY M | `STOC_TEACHER_PREREG.md` (`835d62f`); `STOC_TEACHER_AMENDMENT_2026-09-28.md` (`d539557`); `nullspace_stoc_teacher_walker.job` | reserved / queued | — |
| 21061–21070 | Stoc amendment PRIMARY A80 (`bt_matched`, target_acc=0.80); was parent S_match | same | reserved / queued | — |
| 21071–21080 | Stoc amendment SECONDARY S_match (fixed Stoc β=0.25); was parent S_high | same | reserved / queued | — |
| **21081–21083** | **New held-out H1** (null-space dumps; fresh seeds) | `NULLSPACE_HELDOUT_AMENDMENT2_2026-09-28.md`; `NULLSPACE_HELDOUT_AMENDMENT3_2026-09-28.md`; `nullspace_heldout_h1_walker.job` | reserved; **CARC empty verified 2026-09-28** (Josh: ls → No such file or directory for 2108x) | — |
| **21084–21088** | **New held-out H2** (+5 → n=8) | AMENDMENT2; AMENDMENT3 covers 2108x empty-check | reserved; 2108x empty on CARC as of 2026-09-28; re-check before use | — |
| 21101–21103 | Optional Oracle held-out control C1 | `HELD_OUT_FREEZE_RM_GRID_PLAN.md` | reserved | — |
| 22021–22023 | Quadruped held-out reserved (Fork C narrow) | grid plan §; `STOC_TEACHER_PREREG.md` collision table | reserved | — |
| 30001–30003 | Null-space planted-drift mechanism test | `nullspace_planted_walker.job` (`c30a0b7` / secondary prereg) | reserved / queued | — |

## Notes

- Upstream B-Pref `BPref/scripts/**` default loops (`12345 23451 34512 …`) are stock script seeds, not Exp1 claim blocks; listed only so they are not mistaken for free held-out inventory.
- Theory sims (`results/theory/sim_*.py`) use ephemeral RNG offsets (e.g. `s+20000`); not CARC training seeds.
- Mistake sweep maps `SEED = 12345 + SLURM_ARRAY_TASK_ID` with EPS schedule — yields 12345–12348 for the four-ε Walker sweep (ε∈{0, 0.05, 0.1, 0.2}).
- After AMENDMENT2, do **not** point any held-out H1 job at `experiment="PEBBLE_causal_heldout_m${EPS}"` with seeds 21021–21023 (collision with job 12258788 dirs).
