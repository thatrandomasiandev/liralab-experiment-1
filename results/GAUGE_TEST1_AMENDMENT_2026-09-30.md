# Amendment to results/GAUGE_TEST1_PREREG.md (2026-09-30)

This file does not change the procedure in `results/GAUGE_TEST1_PREREG.md`. It records that the prereg was committed after the runs it governs were already represented on disk.

## Data-present declaration

The data existed. `results/GAUGE_TEST1_PREREG.md` was first committed at 2026-09-30T10:57:17-07:00. Its twelve in-scope runs (Phase 1 `PEBBLE_nullspace_phase1_m0.2`, oracle `PEBBLE_nullspace_oracle_m0.0`, planted `PEBBLE_nullspace_planted_m0.2_bias0` and `_bias1`) are under `BPref/exp`. None of their `versions.json` files contains a `start` field, so the clock is the modification time of `train.csv`. The earliest of those times is 2026-09-28T19:06:23-07:00, before the prereg commit.

Who could have seen what: the checkpoint files were in this checkout when the prereg was written. Anyone with the checkout could have opened them. The prereg states it was locked before any read of preference-label truth (`r_seg`), archive `r_flat` / `targets`, `train.csv`, or F1 / F-STOC outputs. This amendment does not certify that nobody opened them. The author of this amendment hashed the listed files as raw bytes and did not read those arrays.

The analysis is forbidden to read `train.csv` contents, prefbuf `r_seg1`, `r_seg2`, and `val_r_seg*`, archive `r_flat` and `targets`, and F1 / F-STOC outputs. Likelihood uses `buffer_seg1`, `buffer_seg2`, and `buffer_label` only. Archives use `sa_flat`, `episode_starts`, `episode_lengths`, and `n_episodes` only.

The lock manifest is `results/review/GAUGE_TEST1_MANIFEST.sha256`. It lists the SHA-256 of `checkpoints/reward_model_190000_*`, `checkpoints/prefbuf_190000.npz`, `checkpoints/archive_170000.npz`, and `checkpoints/archive_190000.npz` for every in-scope run.
