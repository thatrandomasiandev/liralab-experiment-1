# Phase-2 determinism results

Scored on 2026-10-13 under `results/PHASE2_PREREG.md` §3 and `results/PHASE2_PREREG_AMENDMENT1_HISTENV_2026-10-08.md`. The historical-environment job is the primary comparison. The `PYTHONHASHSEED=0` job is secondary. This is a pre-specified comparison. It has no p-value.

Josh ran `tools/phase2_determinism_copy.sh` at `c00c4c6` on 2026-10-13. The script printed that it copied and verified 16 phase-2 determinism files. Primary job 12862554 is tag `PEBBLE_phase2_determinism_histenv_m0.2_fb1000` and does not export `PYTHONHASHSEED`. Secondary job 12862555 is tag `PEBBLE_phase2_determinism_m0.2_fb1000` and exports `PYTHONHASHSEED=0`. Seeds, in array order, are 21053, 21055, 21051, and 21052. The originals are the already-opened Stoc Mistake runs `PEBBLE_nullspace_stoc_mistake_m0.2_fb1000` for those seeds. The five phase-2 arms stayed closed.

Every number below is written by `tools/score_phase2_determinism.py` from the `train.csv` comparison and from each rerun `versions.json`. The machine-readable record is `results/phase2/phase2_determinism_scores.json`.

## Criterion

For each seed, sort the original `train.csv` and the rerun `train.csv` by `step`. The comparison set is every row with `step` <= 500000. The step sets must be identical. At each step, the parsed float64 values of `true_episode_reward` must be equal. The absolute tolerance is 0. The first diverging step is the smallest step that is present on only one side, or whose absolute difference is greater than 0. A rerun whose maximum `step` is below 490000, or which has fewer than 20 episodes, is incomplete. Incomplete is not reproduced and is not a diverging step.

## Per seed

### historical-environment (primary, job 12862554)

Job status: reproduced. Tag `PEBBLE_phase2_determinism_histenv_m0.2_fb1000`.

Seed 21053 reproduced. The comparison sets each have 498 rows and the parsed float64 rewards are equal at every shared step. SHIPPED_COMMIT `bfb194de0d2236c4c91af1b261d3905215fb0b43`. The `git_hash` field is 40 hexadecimal characters.

Seed 21055 reproduced. The comparison sets each have 498 rows and the parsed float64 rewards are equal at every shared step. SHIPPED_COMMIT `bfb194de0d2236c4c91af1b261d3905215fb0b43`. The `git_hash` field is 40 hexadecimal characters.

Seed 21051 reproduced. The comparison sets each have 498 rows and the parsed float64 rewards are equal at every shared step. SHIPPED_COMMIT `bfb194de0d2236c4c91af1b261d3905215fb0b43`. The `git_hash` field is 40 hexadecimal characters.

Seed 21052 reproduced. The comparison sets each have 498 rows and the parsed float64 rewards are equal at every shared step. SHIPPED_COMMIT `bfb194de0d2236c4c91af1b261d3905215fb0b43`. The `git_hash` field is 40 hexadecimal characters.

### PYTHONHASHSEED=0 (secondary, job 12862555)

Job status: reproduced. Tag `PEBBLE_phase2_determinism_m0.2_fb1000`.

Seed 21053 reproduced. The comparison sets each have 498 rows and the parsed float64 rewards are equal at every shared step. SHIPPED_COMMIT `bfb194de0d2236c4c91af1b261d3905215fb0b43`. The `git_hash` field is 40 hexadecimal characters.

Seed 21055 reproduced. The comparison sets each have 498 rows and the parsed float64 rewards are equal at every shared step. SHIPPED_COMMIT `bfb194de0d2236c4c91af1b261d3905215fb0b43`. The `git_hash` field is 40 hexadecimal characters.

Seed 21051 reproduced. The comparison sets each have 498 rows and the parsed float64 rewards are equal at every shared step. SHIPPED_COMMIT `bfb194de0d2236c4c91af1b261d3905215fb0b43`. The `git_hash` field is 40 hexadecimal characters.

Seed 21052 reproduced. The comparison sets each have 498 rows and the parsed float64 rewards are equal at every shared step. SHIPPED_COMMIT `bfb194de0d2236c4c91af1b261d3905215fb0b43`. The `git_hash` field is 40 hexadecimal characters.

## Amendment 1 report

Table rows applied: 1.

The code is equivalent to the Stoc path at this tolerance. The opened 2/10 versus 0/50 E2 gap is then attributable to the seeds.

## E2, descriptive

E2 is the mean of `true_episode_reward` over the last twenty training episodes after sorting by `step`, and that mean is below 100. Each rerun is reported against its original only. This section does not change the determinism verdict and it is not a rate test.

Seed 21053. Original: final return 92.72793031150107, E2. historical-environment: final return 92.72793031150107, E2. The E2 label matches the original. PYTHONHASHSEED=0: final return 92.72793031150107, E2. The E2 label matches the original.

Seed 21055. Original: final return 62.94848114355911, E2. historical-environment: final return 62.94848114355911, E2. The E2 label matches the original. PYTHONHASHSEED=0: final return 62.94848114355911, E2. The E2 label matches the original.

Seed 21051. Original: final return 573.6909222713606, not E2. historical-environment: final return 573.6909222713606, not E2. The E2 label matches the original. PYTHONHASHSEED=0: final return 573.6909222713606, not E2. The E2 label matches the original.

Seed 21052. Original: final return 442.2004595642631, not E2. historical-environment: final return 442.2004595642631, not E2. The E2 label matches the original. PYTHONHASHSEED=0: final return 442.2004595642631, not E2. The E2 label matches the original.

On every complete series scored here, the last-twenty mean in file order equals the last-twenty mean after sorting by step.

Each original comparison set is 498 rows at steps 2000, 3000, ..., 499000, the grid stated in §3.

After sorting each pair on step, `duration` is the only column whose parsed values differ. The locked comparison does not use `duration`.

## Ready / Not evidence yet / To claim

**Ready:** the locked comparison of these four seeds on both determinism jobs, the SHIPPED_COMMIT of each rerun, and the Amendment 1 report sentence selected by that comparison.

**Not evidence yet:** a collapse-rate difference. The audit's Fisher figures stay post-hoc. The five phase-2 arms are still closed, and this file does not score them.

**To claim a finding:** a rate claim still needs the pre-specified, independently seeded replication in item 4 of `results/review/PROTOCOL_AUDIT_STOC_VS_PLANB.md`. The determinism report above is the resolution of item 3 only.
