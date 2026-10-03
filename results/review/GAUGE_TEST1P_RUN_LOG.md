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
