# Gauge Test 1P Stage A run log

**Date assembled:** 2026-10-03  
**Outcome blinding:** No outcome file was opened or used.

## Array jobs

- Stage A: array job `12559492`, tasks 0–41. The 42 copied stdout files are
  `carc/logs/gauge-test1p-stage-a-12559492_*.out`; the corresponding 42 stderr
  files are empty.
- Independent replica: array job `12559493`, tasks 0–41. The 42 copied stdout
  files are `carc/logs/gauge-test1p-replica-12559493_*.out`; the corresponding
  42 stderr files are empty.
- Every one of the 84 array-task stdout files records the pinned environment:
  torch 2.14.0+cpu, numpy 1.26.4, and scipy 1.17.1.
- Every task has a JSON record. All 84 records name CPU and contain six input
  hashes that match the 252-entry manifest
  `results/review/GAUGE_TEST1P_MANIFEST.sha256`. All 252 files on disk were
  re-hashed during assembly and matched that manifest.
- No copied stdout or stderr log contains exit 93 or exit 94. Every stdout log
  records an output JSON path, and no stderr log is nonempty.

SLURM assigns an element job ID to each array task. Accordingly, the heartbeat
inside a copied file can differ from the array job ID in its filename. For
example, `gauge-test1p-stage-a-12559492_35.out` records element job ID
`12559533`, array task 35. This is the expected parent-array versus element-job
distinction, not another execution.

## Duplicate Stage A task 35

Task 35 is `PEBBLE_nullspace_oracle_m0.0`, seed 20002.

1. Array job `12559492`, task 35 (element job ID `12559533`) started at
   03:37:23 PDT on 2026-10-02 and finished at 01:45 PDT on
   2026-10-03. Its stdout is
   `carc/logs/gauge-test1p-stage-a-12559492_35.out`.
2. Duplicate job `12616190`, task 35, started at 01:26:45 PDT and finished at
   09:26 PDT on 2026-10-03. Its stdout is
   `carc/logs/gauge-test1p-stage-a-12616190_35.out`.
3. Both jobs wrote the same destination:
   `results/runs/gauge_test1p/PEBBLE_nullspace_oracle_m0.0_seed20002.json`.
   The duplicate therefore overwrote the array task's record.
4. The record now on disk is from `12616190`. Its stored mean primary and
   secondary restart times exactly equal the two means printed by
   `12616190_35` and differ from those printed by the first execution. This
   identifies the overwrite without consulting an outcome.

## Assembly result

The per-task records remain under `results/runs/gauge_test1p/` and
`results/runs/gauge_test1p_replica/`. They are aggregated in locked population
order into `results/gauge/test1p_stage_a.json` and
`results/gauge/test1p_stage_a_replica.json`. Each aggregate records the
manifest digest and each source JSON's SHA-256 digest.

Every run in both implementations is marked INCOMPLETE. Stage A gives the
reason `primary mag at 1×ε has no feasible selected χ`; the replica gives
`chi_mag_undefined`. These are computation-status facts from the blind records,
not outcome-based findings.

## Replacement Stage A — 2026-10-06

Array job `12647610` is Stage A and array job `12647611` is the replica. Both
are 42 tasks at 48:00:00. sacct reported 84/84 COMPLETED, 0 failed and 0
cancelled. The copied archive contained 42 JSON records and 42 stdout/stderr
pairs for each job, and no outcome file.

Every record has `incomplete` false, device `cpu`, and versions torch
`2.14.0+cpu`, numpy `1.26.4`, scipy `1.17.1`. All 252 input hashes in the
Stage A records match `results/review/GAUGE_TEST1P_MANIFEST.sha256`, and the
replica's six filename hashes match the same manifest on every task. No
stdout or stderr contains exit 93 or exit 94. All 84 stderr files are empty.
Each Stage A stdout prints `incomplete False`. The replica stdout prints the
pin and the output path; `incomplete` is false in the JSON. Heartbeat job IDs
inside a log can differ from `12647610` or `12647611` because SLURM assigns an
element job ID to each array task.

The per-task records are aggregated in population order into
`results/gauge/test1p_stage_a.json` and
`results/gauge/test1p_stage_a_replica.json`. Counts are Primary 10/10,
Secondary 3/3, Report-only 20/20, and Control 9/9 complete in both files.
The earlier aggregates from `90da4e7` recorded the pre-repair procedure and
are not used for a verdict.

Clause comparison uses the locked controls that do not read an outcome. The
co-primary AUROC clauses and the oracle control are not scored: both read E2
from `train.csv`.

Random-member χ_τ < 0.10 holds on all 42 runs in both implementations. The
implementations agree on all 42. Random-member χ_mag < 0.10 · σ(v(r̂)) holds
on all 42 Stage A runs. The replica JSON does not store σ(v(r̂)), so that
half of the clause is not scored for the replica.

Planted agreement, strict χ(bias 1) > χ(bias 0) on seeds 30001, 30002, and
30003: both implementations give the same booleans. χ_mag holds on all three
seeds. χ_τ holds on 30001 and 30003 and does not hold on 30002. The planted
control therefore does not hold, and the two implementations agree on that.
