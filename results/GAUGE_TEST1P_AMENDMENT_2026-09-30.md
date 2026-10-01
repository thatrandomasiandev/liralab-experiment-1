# Amendment to results/GAUGE_TEST1P_PREREG.md (2026-09-30)

This file does not change the procedure in `results/GAUGE_TEST1P_PREREG.md` or in `results/GAUGE_TEST1_PREREG.md`. It records that Test 1P was locked after the runs it governs were already on disk.

## Data-present declaration

The data existed. `results/GAUGE_TEST1P_PREREG.md` is locked after its runs were copied here. The Stoc runs have been on this Mac since 2026-09-29, unopened: no Stoc `train.csv`, `eval.csv`, `causal_window.csv`, or `reward_update_metrics.csv` was read, and `results/STOC_TEACHER_RESULTS.md` was not opened because it is not in this checkout. None of the in-scope `versions.json` files contains a `start` field, so the clock is the modification time of `train.csv`, whose contents were not read. The earliest Stoc time is 2026-09-28T21:36:24-07:00, which is 2026-09-29T04:36:24Z. The earliest in-scope time, on the Phase 1 copy, is 2026-09-28T19:06:23-07:00.

Who could have seen what: the checkpoint files were in this checkout when the prereg was written. Anyone with the checkout could have seen them. The author of this amendment hashed the Stage A inputs as raw bytes and did not read the arrays inside them. This amendment does not certify that nobody else opened them. No H1 held-out run was opened.

The analysis is forbidden to read `train.csv`, `eval.csv`, `causal_window.csv`, and `reward_update_metrics.csv` until Stage B; prefbuf `r_seg` arrays (`r_seg1`, `r_seg2`, `val_r_seg*`); archive `r_flat` and `targets`; any H1 held-out run; and `results/STOC_TEACHER_RESULTS.md` or any other F-STOC output. Likelihood uses `buffer_seg1`, `buffer_seg2`, and `buffer_label` only. Archives use `sa_flat`, `episode_starts`, `episode_lengths`, and `n_episodes` only.

The lock manifest is `results/review/GAUGE_TEST1P_MANIFEST.sha256`. It lists the SHA-256 of `checkpoints/reward_model_190000_*`, `checkpoints/prefbuf_190000.npz`, `checkpoints/archive_170000.npz`, and `checkpoints/archive_190000.npz` for every run in every pool (primary Mistake 21051–21060, secondary Phase 1, report-only BT-matched 21061–21070, report-only fixed-β 21071–21080) and for the oracle and planted control runs, which Stage A also scores before any outcome file is opened.
