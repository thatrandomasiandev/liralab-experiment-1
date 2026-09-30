# Amendment to results/NULLSPACE_PHASE1_PREDICTION_2026-09-28.md (2026-09-30)

This file does not change the prediction in `results/NULLSPACE_PHASE1_PREDICTION_2026-09-28.md`. The prediction says a search on the evening of 2026-09-28 found no Phase 1, oracle, planted, held-out, or Stoc directories on this machine. That sentence stays. The pre-registration clock does not use that sentence.

## Data-present declaration

The data existed on the clock this linter uses. `results/NULLSPACE_PHASE1_PREDICTION_2026-09-28.md` was first committed at 2026-09-28T21:26:51-07:00. The document governs Phase 1, oracle, planted, held-out, and Stoc runs. None of their `versions.json` files contains a `start` field, so the clock is the modification time of `train.csv`. The earliest of those times is 2026-09-28T19:06:23-07:00 (Phase 1), which is before the prediction commit. Held-out and Stoc `train.csv` times are later than the prediction commit. Those modification times can be the time the file was written on the machine that produced the run, preserved by the copy onto this Mac on 2026-09-29. They are not a proof that the file was openable on this Mac at 19:06.

Who could have seen what: anyone with access to the machine that wrote those files could have read them before the prediction was committed. The prediction's author reported a local search that found nothing on this Mac. This amendment does not re-investigate that search and does not certify it. The author of this amendment hashed each in-scope `train.csv` as raw bytes and did not read its contents. Anyone with the checkout now can open the files.

Any analysis that treats the prediction as written before those runs is forbidden to have read `train.csv` contents, preference `r_seg` arrays, archive `r_flat` and `targets`, and F1 / F-STOC outputs.

The lock manifest is `results/review/PHASE1_PREDICTION_PRESENCE.sha256`. It lists the SHA-256 of `train.csv` for every in-scope run. That file is the input the clock uses.
