# Data-present declaration for phase-2 Amendment 2 and its addendum

**Date:** 2026-10-13
**Parents, locked and not edited:** `results/PHASE2_PREREG_AMENDMENT2_FLIP_AUDIT_2026-10-10.md` (first commit `7f68de6`, 2026-10-11 00:25:41 -0700) and `results/PHASE2_PREREG_AMENDMENT2_ADDENDUM_2026-10-11.md` (first commit `96b531e`, 2026-10-11 23:43:29 -0700)
**Scope:** repository integrity only. This file changes no hypothesis, arm, seed, endpoint, threshold, GO rule, bar, `W`, `k`, embedding, tolerance, `n`, or Stage B order.

The linter clock on those two parents is the preserved `versions.json` modification time of the local arm A and arm B directories. This file is the data-present declaration those parents point at. It does not replace either parent.

## Data-present declaration

The data existed on CARC when each parent was locked, on the facts in `results/seed_registry.yaml` and the preserved file times.

Wave 1 was submitted 2026-10-08 and Josh's sacct on 2026-10-10 records 18/18 COMPLETED 0:0 for each of these jobs, before both parents: arm A job 12862510 (seeds 21204–21221), arm B job 12862511 (seeds 21240–21257), arm C job 12862512 (seeds 21276–21293), arm C' job 12862552 (seeds 21312–21329), and arm E job 12862553 (seeds 21348–21365). Wave 2 was submitted 2026-10-10, also before both parents: arm A job 12924335 (seeds 21222–21239), arm B job 12924336 (seeds 21258–21275), arm C job 12924337 (seeds 21294–21311), arm C' job 12924338 (seeds 21330–21347), and arm E job 12924339 (seeds 21366–21383). The registry records that submission and does not record a sacct completion line for wave 2.

The name-and-size listing of the arm A and arm B Stage A inputs is in the parents, recorded by commit `cddca97` (2026-10-12 15:35:30 -0700). The addendum states the transfer size as 9610541868 bytes. `results/review/PHASE2_BLINDING_LOG.md` opens with the record that no phase-2 CARC log or outcome file had been opened. Its 2026-10-13 note is the determinism copy only. That note says no arm `train.csv` was opened for the determinism score.

Who could have seen what: Josh had access to the CARC run directories. Anyone with that project directory could have seen the runs. The Stage A inputs are now in this checkout. The author of this declaration hashed those inputs as raw bytes and did not read the arrays inside them. This declaration does not certify that nobody else opened them.

The forbidden files remain `train.csv`, `eval.csv`, `causal_window.csv`, and `reward_update_metrics.csv` of every phase-2 arm. Reading `r_flat`, `r_seg`, or a true-reward array is forbidden. None of those four outcome files is in the local arm A or arm B trees, and none is in the manifest.

Local arrival, names only. Arms C (`PEBBLE_phase2_oracle_discard_m0.2_fb1000`), C' (`PEBBLE_phase2_oracle_correct_m0.0_fb1000`), and E (`PEBBLE_phase2_btmatched_acc0.8_fb1000`) have no local files. Arm A (`PEBBLE_phase2_control_m0.2_fb1000`, seeds 21204–21239, 36 runs) has 36 `versions.json`, 360 `prefbuf_*.npz`, 864 `archive_*.npz`, and 1080 `reward_model_*.pt`. Arm B (`PEBBLE_phase2_rime_m0.2_fb1000`, seeds 21240–21275, 36 runs) has 36 `versions.json`, 36 `rime_update_metrics.csv`, 360 `prefbuf_*.npz`, 864 `archive_*.npz`, and 1080 `reward_model_*.pt`. That is 4716 files. Birth times equal the preserved modification times. Local inode-change times span 2026-10-12T16:04:12-07:00 through 2026-10-12T16:04:49-07:00, after `cddca97`.

Preserved `versions.json` modification times are 2026-10-08T23:35:03-07:00 through 2026-10-10T23:22:21-07:00 on arm A, and 2026-10-09T02:30:42-07:00 through 2026-10-11T01:45:30-07:00 on arm B. All 72 of those stamps are before the addendum commit. Four arm B stamps are after the Amendment 2 commit: seeds 21272 (2026-10-11T01:12:39-07:00), 21273 (2026-10-11T01:37:40-07:00), 21274 (2026-10-11T01:43:56-07:00), and 21275 (2026-10-11T01:45:30-07:00).

The lock manifest is `results/review/PHASE2_AMENDMENT2_DATA_PRESENT.sha256`. It lists the SHA-256 of every local Stage A input named above.

## Ready / Not evidence yet / To claim

**Ready:** the presence and blinding state of the copied arm A and arm B Stage A inputs, tied to the manifest.

**Not evidence yet:** any phase-2 outcome, Stage A fraction, or Stage B verdict.

**To claim a finding:** score Stage A from the permitted inputs, then Stage B, under the locked parents.
