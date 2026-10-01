# Amendment 6: VOID is treated as FAIL for held-out \(M\)

**Date:** 2026-09-30  
**Parents (locked, not edited):**  
`results/NULLSPACE_HELDOUT_AMENDMENT_2026-09-28.md`;  
`results/NULLSPACE_HELDOUT_AMENDMENT5_2026-09-28.md`  
**Why an amendment:** the 2026-09-28 amendment says that if Phase 1 FAILs, \(M\) on the held-out seeds is reported descriptively with no prediction claim. It does not mention VOID. Phase 1 is VOID (`results/NULLSPACE_PHASE1_RESULTS.md`). Gauge Test 1 is VOID (`results/GAUGE_TEST1_RESULTS.md`) because seed 12348 does not collapse on the re-run. This file adopts the less favorable reading.

---

## Reading

VOID is treated like FAIL.

On H1 (seeds 21081–21083) and H2 (seeds 21084–21088), \(M\), \(M_{\mathrm{abs}}\), and \(M_{\mathrm{gated}}\) are descriptive only. There is no prediction claim. There is no claim that any of the three beats held-out preference accuracy. The Holm rule in amendment 5 is not applied as a gate. The grid plan’s “\(M\) predicts better than held-out acc” claim is not opened by a VOID.

The definitions of \(M\), \(M_{\mathrm{abs}}\), and \(M_{\mathrm{gated}}\) are unchanged.

---

## What was not opened

No held-out run has been opened for this amendment. Directory names for `PEBBLE_nullspace_heldout_h1_m0.2` seeds 21081, 21082, and 21083 are present under `BPref/exp`. Their `train.csv`, `eval.csv`, `causal_window.csv`, `reward_update_metrics.csv`, preference buffers, and archives were not read. No H2 directory was read. `results/STOC_TEACHER_RESULTS.md` does not exist in this checkout and was not written.

---

## Data-present declaration

The data existed. Held-out H1 run directories for seeds 21081–21083 were already on this Mac when this amendment was written. Who could have seen what: anyone with this checkout could have seen those directories. The author of this amendment did not open them. This amendment does not certify that nobody else opened them.

The analysis is forbidden to read, for the purpose of turning these metrics into a prediction, prefbuf `r_seg` arrays, archive `r_flat` and `targets`, held-out `train.csv`, `eval.csv`, `causal_window.csv`, and `reward_update_metrics.csv`, and any F-STOC output. This amendment itself reads no run file.

The lock manifest is `results/review/HELDOUT_AMENDMENT6_PRESENCE.sha256`. It lists no input files.

---

## Ready / Not evidence / To claim

1. **Ready:** the claim status. VOID does not license a held-out prediction.
2. **Not evidence yet:** any held-out value of \(M\), \(M_{\mathrm{abs}}\), or \(M_{\mathrm{gated}}\). No held-out run was opened.
3. **To claim** that one of those scores predicts better than held-out accuracy: a later pre-registration written for that claim. This amendment does not provide one.
