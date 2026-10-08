# Seed registry — LIRALab Experiment 1

**Generated from** `results/seed_registry.yaml`. Do not edit by hand.
**Updated:** 2026-10-07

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
| 21204-21239 | Phase 2 arm A: PEBBLE rime=false, Walker Mistake ε=0.2 | reserved | — |
| 21240-21275 | Phase 2 arm B: PEBBLE + RIME, Walker Mistake ε=0.2 | reserved | — |
| 21276-21311 | Phase 2 arm C: oracle filter discards Mistake-flipped labels, ε=0.2 | reserved | — |
| 21312-21347 | Phase 2 arm C-prime: corrected labels via teacher_eps_mistake=0 | reserved | — |
| 21348-21383 | Phase 2 arm E: accuracy-matched Bradley-Terry, target_acc=0.8 | reserved | — |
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
