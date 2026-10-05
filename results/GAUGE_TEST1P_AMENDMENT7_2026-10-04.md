# Amendment 7 to results/GAUGE_TEST1P_PREREG.md (2026-10-04)

`results/GAUGE_TEST1P_AMENDMENT5_2026-10-02.md` cites the Stage A procedure as amended by Amendments 3 and 4. That sentence predates Amendment 6. S1 Stage A uses exactly the same procedure as the primary pool, including the Amendment 6 feasible-ray repair, so the twenty-run pool is computed by one procedure.

No S1 χ has been computed. No S1 outcome file has been opened.

## Separate ten-task population

The primary 42-task population is unchanged. Task indices 0 through 41, their seeds, their run paths, and the default output directory `results/runs/gauge_test1p` stay as locked. The replica's default directory for those 42 tasks stays `results/runs/gauge_test1p_replica`.

S1 is a separate 10-task population. It is not appended to the 42 task ids. Its task ids are 0 through 9, in seed order 21031, 21032, 21033, 21034, 21035, 21036, 21037, 21038, 21039, 21040. The experiment prefix is `PEBBLE_nullspace_baserate_m0.2_fb1000`. The pool label is `s1`.

The Stage A command is `python -m nsd.stage_a --task-id N --population s1 --device cpu --manifest PATH --repo PATH`. With `--population s1` absent, task ids 0 through 41 are the primary table and the default output directory is unchanged. With `--population s1`, the default output is `results/runs/gauge_test1p_s1/PEBBLE_nullspace_baserate_m0.2_fb1000_seed<seed>.json` and the default manifest is `results/review/GAUGE_TEST1P_S1_MANIFEST.sha256`.

The replica command is `python -m replica_test1p.run --task-id N --population s1 --device cpu --manifest PATH --repo PATH`. With `--population s1` absent, task ids 0 through 41 and the default output directory are unchanged. With `--population s1`, the default output is `results/runs/gauge_test1p_s1_replica/PEBBLE_nullspace_baserate_m0.2_fb1000_seed<seed>.json`.

A hash mismatch against the S1 manifest exits 93 before any χ is written. The permitted files are `reward_model_190000_0.pt`, `reward_model_190000_1.pt`, `reward_model_190000_2.pt`, `prefbuf_190000.npz`, `archive_170000.npz`, and `archive_190000.npz`.

S1 Stage A is CPU only, with the same pin as the primary arrays: torch 2.14.0, numpy 1.26.4, scipy 1.17.1, and deterministic algorithms.

## Unchanged rules

Selection, both co-primaries, the margins, the controls, Holm, and the replication rule are the primary procedure, including Amendment 6. This amendment does not open Stage B, does not score the expansion trigger, and does not read an outcome.

## Data-present declaration

The data existed before this amendment. The ten S1 runs completed on CARC before this lock and are unopened. The author could have seen the checkpoint files. Anyone with this checkout could have seen them. No S1 χ has been computed and no S1 outcome file has been opened.

The analysis is forbidden to read `train.csv`, `eval.csv`, `causal_window.csv`, and `reward_update_metrics.csv`; preference-buffer `r_seg1`, `r_seg2`, and `val_r_seg*`; archive `r_flat` and `targets`; every H1 held-out run; and `results/STOC_TEACHER_RESULTS.md` or any F-STOC output.

The lock manifest is `results/review/GAUGE_TEST1P_S1_MANIFEST.sha256`.
