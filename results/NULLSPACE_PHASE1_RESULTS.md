PARTIAL: gate only

# Phase 1 null-space drift results

## Sanity gate

The collapse definition used here is the one in `results/NULLSPACE_PHASE1_PREREG_AMENDMENT_2026-09-28.md` §2, which replaces the archive roll-20 in the parent pre-registration. The amendment states it as:

> Collapse = first env step **≥ 150 000** where the rolling mean over the last **20 training episodes** of true episode return **< 100**.

The series is `train.csv` column `true_episode_reward`. `causal_window.csv` column `true_return` is the fallback only when `train.csv` is empty, and it is reported beside the train.csv step. Both calls go through `add_roll20_true` and `collapse_step_from_train` in `results/probe_nullspace_drift.py`.

That function was run on synthetic series before any Phase 1 true-return column was read. A constant series of 260 episodes at true return 400 (steps 1 000 through 260 000) does not collapse. A series that is 400 through step 150 000 and 0 from step 151 000 on collapses at step 166 000. A series that is 0 only on steps 100 000–140 000 and 400 otherwise does not collapse, which is the “at or after 150 000” clause. The must-fire series fired and the must-not series did not.

On the Phase 1 logs the same function returns the following. The late minimum is the smallest roll-20 true return on episodes whose step is at least 150 000.

Seed 12348 does not collapse. The train.csv collapse step is none, and the causal_window.csv collapse step is none. The late roll-20 minimum is 309.6448218254098, and no episode at or after 150 000 has roll-20 below 100.

Seed 20011 does collapse. The train.csv collapse step is 194000, where the roll-20 true return is 93.74665077480009 (the previous episode, step 193000, is still 108.08255792373419). The causal_window.csv collapse step is 193000.

Seed 20012 does not collapse. The train.csv collapse step is none, and the causal_window.csv collapse step is none. The late roll-20 minimum is 159.4416144835385.

The one-thousand-step gap on 20011 is the extra causal_window episode at step 1000. `train.csv` starts at step 2000 because the logger saves only when `step > num_seed_steps`. The amendment uses train.csv unless that file is empty. It is not empty. The gate uses 194000.

The gate **FAILS**. The amendment’s sanity expectation is that 12348 meets this definition and that 20011 and 20012 do not. 12348 does not meet it. 20011 does. 20012 does not.

These runs were executed with deterministic mode. A 12348 that does not collapse under that mode voids Phase 1 rather than producing a primary FAIL. The verdict line is written when this file is completed. This section is not edited after the commit that adds it.
