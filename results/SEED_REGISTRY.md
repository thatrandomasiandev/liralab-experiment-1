# Seed registry — LIRALab Experiment 1

**Generated from** `results/seed_registry.yaml`. Do not edit by hand.
**Updated:** 2026-10-10

| Block | Purpose | Status | Job IDs |
|-------|---------|--------|---------|
| 12345 | Exp1 multiseed ε=0.0; null-space oracle; smoke/baseline | used-completed | 12454998 |
| 20001-20002 | Null-space oracle control seeds (with 12345) | used-completed | 12454998 |
| 12348 | Exp1 multiseed ε=0.2 fail; Phase 1 development fail | used-completed | 12454997, 12476328 |
| 20011-20012 | Exp1 multiseed ε=0.2 ok; Phase 1 development ok | used-completed | 12454997, 12476328 |
| 21021-21023 | Former held-out H1 — RETIRED (job 12258788) | retired | 12258788 |
| 21031-21040 | Base-rate S1 | used-completed | 12560025, 12730801, 12730802 |
| 21041-21050 | Base-rate S2 | used-completed | 12560025 |
| 21051-21060 | Stoc teacher Arm M (Mistake) | used-completed | 12455001 |
| 21061-21070 | Stoc PRIMARY A80 bt_matched | used-completed | 12455001 |
| 21071-21080 | Stoc SECONDARY fixed β=0.25 | used-completed | 12455001 |
| 21081-21083 | Held-out H1 fresh seeds | used-completed | 12455000 |
| 21084-21088 | Held-out H2 paper-scale (+5 -> n=8); excluded from Plan B H_H; possibly seen (see erratum) | used-completed | 12616246 |
| 21104-21153 | Plan B arm A: PEBBLE rime=false, Walker Mistake ε=0.2 | queued | 12747852 |
| 21154-21203 | Plan B arm B: PEBBLE + RIME, Walker Mistake ε=0.2 | queued | 12747853 |
| 21204-21221 | Phase 2 arm A wave 1: PEBBLE rime=false, Walker Mistake ε=0.2 | used-completed | 12862510 |
| 21222-21239 | Phase 2 arm A wave 2: PEBBLE rime=false, Walker Mistake ε=0.2 | queued | 12924335 |
| 21240-21257 | Phase 2 arm B wave 1: PEBBLE + RIME, Walker Mistake ε=0.2 | used-completed | 12862511 |
| 21258-21275 | Phase 2 arm B wave 2: PEBBLE + RIME, Walker Mistake ε=0.2 | queued | 12924336 |
| 21276-21293 | Phase 2 arm C wave 1: oracle filter discards Mistake-flipped labels, ε=0.2 | used-completed | 12862512 |
| 21294-21311 | Phase 2 arm C wave 2: oracle filter discards Mistake-flipped labels, ε=0.2 | queued | 12924337 |
| 21312-21329 | Phase 2 arm C-prime wave 1: corrected labels via teacher_eps_mistake=0 | used-completed | 12862552 |
| 21330-21347 | Phase 2 arm C-prime wave 2: corrected labels via teacher_eps_mistake=0 | queued | 12924338 |
| 21348-21365 | Phase 2 arm E wave 1: accuracy-matched Bradley-Terry, target_acc=0.8 | used-completed | 12862553 |
| 21366-21383 | Phase 2 arm E wave 2: accuracy-matched Bradley-Terry, target_acc=0.8 | queued | 12924339 |
| 30001-30003 | Planted-drift mechanism | used-completed | 12454999 |
| 88881 | Null-space smoke (delta2k secondary path) | used-completed | — |
| 99999 | Null-space smoke golden primary CSV | used-completed | — |

## Submissions

Originally queued null-space jobs were cancelled and resubmitted on P100 with a 10h limit via CLI overrides. Phase 1 tasks 0–1 timed out on e21-16 (empty logs); Josh resubmitted those tasks with --exclude=e21-16, 5h limit, P100.

### Wave P100 / 10:00:00 (P100)

| Arm | Job ID | Final state |
|-----|--------|-------------|
| nullspace_phase1 | 12454997 | PARTIAL — task 2 COMPLETED; tasks 0–1 TIMEOUT |
| nullspace_oracle | 12454998 | COMPLETED |
| nullspace_planted | 12454999 | COMPLETED |
| nullspace_heldout_h1 | 12455000 | COMPLETED |
| nullspace_stoc_teacher | 12455001 | COMPLETED |

### Phase 1 retry (exclude e21-16)

- Job ID: `12476328` (parent `12454997`)
- GPU / time: P100 / 05:00:00; exclude `e21-16`; state `COMPLETED`

| Task | Seed | State | Node | Walltime |
|------|------|-------|------|----------|
| 0 | 12348 | COMPLETED | e22-02 | 01:47:33 |
| 1 | 20011 | COMPLETED | e22-03 | 01:48:35 |

Ops narrative: `results/runs/RUNLOG.md`.

### Same-day CARC submission record — 2026-10-06

Source for every fact in this section: Josh's sacct/sbatch/tail output on 2026-10-06.

| Scope | Seeds | Job / array | State | Output status |
|-------|-------|-------------|-------|---------------|
| Base-rate S1/S2 | 21031-21050 | 12560025 / 0-19 | COMPLETED | S1 and S2 outcomes unopened; S1 is in the Plan B H_H pool |
| Plan B arm A | 21104-21153 | 12747852 / 0-49 | running/partly completed | outputs not opened |
| Plan B arm B | 21154-21203 | 12747853 / 0-49 | running | outputs not opened except the runtime tail deviation recorded in `results/review/PLANB_BLINDING_LOG.md` |
| S1 χ Stage A | 21031-21040 | 12730801 / 10 tasks | submitted | χ only; no outcomes |
| S1 χ replica | 21031-21040 | 12730802 / 10 tasks | submitted | χ only; no outcomes |
| Test 1P Stage A | locked Test 1P population | 12647610 | submitted 2026-10-04; found COMPLETED 84/84 0:0 by sacct on 2026-10-06; exact completion time not recorded | copied back and sealed in `a3ee87e` |
| Test 1P replica | locked Test 1P population | 12647611 | submitted 2026-10-04; found COMPLETED 84/84 0:0 by sacct on 2026-10-06; exact completion time not recorded | copied back and sealed in `a3ee87e` |

### Same-day CARC submission record — 2026-10-08

Source for every fact in this section: Josh's sbatch output on 2026-10-08. Shipped commit `bfb194d`. Josh reported that `SHIPPED_COMMIT` was written on CARC, that the local and CARC code+job hash matched at prefix `0a68438b`, and that the empty-check was clean. Wave 2 is not submitted. No phase-2 outcome file or log was opened for this record.

| Scope | Formula | Wave 1 seeds | Job / array | Wave 2 |
|-------|---------|--------------|-------------|--------|
| Arm A | `SEED=$((21204 + SLURM_ARRAY_TASK_ID))` in `carc/jobs/phase2_control_walker.job` | 21204–21221 | 12862510 / 0–17 | 21222–21239 reserved, pending |
| Arm B | `SEED=$((21240 + SLURM_ARRAY_TASK_ID))` in `carc/jobs/phase2_rime_walker.job` | 21240–21257 | 12862511 / 0–17 | 21258–21275 reserved, pending |
| Arm C | `SEED=$((21276 + SLURM_ARRAY_TASK_ID))` in `carc/jobs/phase2_oracle_discard_walker.job` | 21276–21293 | 12862512 / 0–17 | 21294–21311 reserved, pending |
| Arm C' | `SEED=$((21312 + SLURM_ARRAY_TASK_ID))` in `carc/jobs/phase2_oracle_correct_walker.job` | 21312–21329 | 12862552 / 0–17 | 21330–21347 reserved, pending |
| Arm E | `SEED=$((21348 + SLURM_ARRAY_TASK_ID))` in `carc/jobs/phase2_btmatched_walker.job` | 21348–21365 | 12862553 / 0–17 | 21366–21383 reserved, pending |
| Determinism, historical environment | `SEEDS=(21053 21055 21051 21052)` and `SEED=${SEEDS[SLURM_ARRAY_TASK_ID]}` in `carc/jobs/phase2_determinism_histenv_walker.job` | 21053, 21055, 21051, 21052 | 12862554 / 0–3 | none |
| Determinism, `PYTHONHASHSEED=0` | same `SEEDS` list in `carc/jobs/phase2_determinism_walker.job` | 21053, 21055, 21051, 21052 | 12862555 / 0–3 | none |

Outputs not opened. Submitted 2026-10-08.

### Same-day CARC submission record — 2026-10-10

Source for every fact in this section: Josh's sbatch output and Josh's sacct on 2026-10-10. Shipped commit `bfb194d`, the same ship as wave 1; no new ship. No phase-2 outcome file or log was opened for this record.

Wave 2 is tasks 18–35 of each arm. Josh's sbatch output: `phase2_control_walker.job --array=18-35` is job 12924335; `phase2_rime_walker.job` is job 12924336; `phase2_oracle_discard_walker.job` is job 12924337; `phase2_oracle_correct_walker.job` is job 12924338; `phase2_btmatched_walker.job` is job 12924339. The seeds below are tasks 18–35 of each job file's seed formula.

| Scope | Formula | Tasks 18–35 seeds | Job / array | Output status |
|-------|---------|-------------------|-------------|---------------|
| Arm A | `SEED=$((21204 + SLURM_ARRAY_TASK_ID))` in `carc/jobs/phase2_control_walker.job` | 21222–21239 | 12924335 / 18–35 | outputs not opened; submitted 2026-10-10 |
| Arm B | `SEED=$((21240 + SLURM_ARRAY_TASK_ID))` in `carc/jobs/phase2_rime_walker.job` | 21258–21275 | 12924336 / 18–35 | outputs not opened; submitted 2026-10-10 |
| Arm C | `SEED=$((21276 + SLURM_ARRAY_TASK_ID))` in `carc/jobs/phase2_oracle_discard_walker.job` | 21294–21311 | 12924337 / 18–35 | outputs not opened; submitted 2026-10-10 |
| Arm C' | `SEED=$((21312 + SLURM_ARRAY_TASK_ID))` in `carc/jobs/phase2_oracle_correct_walker.job` | 21330–21347 | 12924338 / 18–35 | outputs not opened; submitted 2026-10-10 |
| Arm E | `SEED=$((21348 + SLURM_ARRAY_TASK_ID))` in `carc/jobs/phase2_btmatched_walker.job` | 21366–21383 | 12924339 / 18–35 | outputs not opened; submitted 2026-10-10 |

Josh's sacct on 2026-10-10: wave 1 jobs 12862510, 12862511, 12862512, 12862552, and 12862553 are 18/18 COMPLETED 0:0 each. Determinism jobs 12862554 (`phase2_determinism_histenv_walker.job`, seeds 21053, 21055, 21051, 21052) and 12862555 (`phase2_determinism_walker.job`, same seeds, `PYTHONHASHSEED=0`) are 4/4 COMPLETED 0:0 each. Outputs not opened. Wave 1 is marked completed. There is no wave 2 for either determinism job.
