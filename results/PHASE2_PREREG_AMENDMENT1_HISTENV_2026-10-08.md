# Amendment 1 to the phase-2 pre-registration: historical hash environment

**Date:** 2026-10-08
**Parent, locked and not edited:** `results/PHASE2_PREREG.md`
**Scope:** the determinism comparison in §3, the empty-check, and the wave plan in §7. Hypotheses, arm definitions, endpoints, sample size, pass rules, and the `rime=false` difference are unchanged.
**Lock:** This amendment is committed before any phase-2 job is shipped or submitted. No phase-2 outcome file exists.

---

## What changes

`carc/jobs/nullspace_stoc_teacher_walker.job` at commit `054b37e` does not export `PYTHONHASHSEED`. It does export `CUBLAS_WORKSPACE_CONFIG=:4096:8`. `carc/jobs/phase2_determinism_walker.job` exports `PYTHONHASHSEED=0`, because `tools/make_job.py` writes that line into every job it renders. A divergence of that job against the Stoc `train.csv` files could come from hash randomization.

This amendment adds a second determinism job, `carc/jobs/phase2_determinism_histenv_walker.job`, generated from `carc/jobs/specs/phase2_determinism_histenv_walker.yaml` with `omit_pythonhashseed: true`. The rendered script is the `PYTHONHASHSEED=0` job with four differences: it does not export `PYTHONHASHSEED`, it does not unset `PYTHONHASHSEED`, its experiment tag is `PEBBLE_phase2_determinism_histenv_m0.2_fb1000`, and its SLURM logs use stem `phase2-determinism-histenv`. The Hydra directory follows the tag, so the two reruns do not share an output directory. Seeds, array order, and training overrides are the ones in §3: 21053, 21055, 21051, 21052. Those four Stoc outcomes are already known.

The historical-environment job is the primary determinism comparison. The `PYTHONHASHSEED=0` job is secondary. The criterion in §3 is applied separately to each job: identical step sets for every `train.csv` row with `step` ≤ 500000, and parsed float64 `true_episode_reward` equal at absolute tolerance 0. Incomplete remains a maximum `step` below 490000 or fewer than 20 episodes. Incomplete is not reproduced and is not a diverging step.

## Report

Apply this table after both reruns are complete or incomplete. It replaces the single-job report sentence in §3. It is not a rate test, and it does not replace the audit's post-hoc Fisher figures.

| Historical-environment job | `PYTHONHASHSEED=0` job | Report |
|---|---|---|
| All four seeds reproduced | Either reproduced or diverged | The code is equivalent to the Stoc path at this tolerance. The opened 2/10 versus 0/50 E2 gap is then attributable to the seeds. |
| All four seeds reproduced | Any seed diverged | Attribute that divergence to hash seeding. Report the first diverging step of each diverging seed on the `PYTHONHASHSEED=0` job. |
| Any seed diverged | All four seeds reproduced | The primary comparison diverged. Report the first diverging step of each diverging historical seed. Code equivalence is not established. This is not a rate difference. |
| Any seed diverged | Any seed diverged | Report the first diverging step of each diverging seed on each job. Conclude code or hardware nondeterminism. This is not a rate difference. |

A job with any incomplete seed is reported as incomplete for that job. It is not entered in the table as reproduced or diverged.

The secondary job does not establish code equivalence on its own. The declared `rime=false` override remains the one in §3. This amendment does not remove it.

Stage B still opens determinism `train.csv` files in the last slot, after every earlier clause. Inside that slot the historical-environment files are opened first and the `PYTHONHASHSEED=0` files second. Neither file moves an earlier clause.

## Empty-check

Before the first `sbatch`, the listing must be empty for:

- Hydra directories for seeds 21204–21383;
- the four determinism seeds under tag `PEBBLE_phase2_determinism_m0.2_fb1000`;
- the same four seeds under tag `PEBBLE_phase2_determinism_histenv_m0.2_fb1000`.

A hit is a collision. Submission stops. A hit does not authorize a renumber.

## Waves

The five arms are unchanged at n = 36. The determinism block is now eight runs, four per job. The amended design is `5 × 36 + 8` = 188 runs.

Wave 1 submits array tasks 0–17 of A, B, C, C', and E, in that order, then `phase2_determinism_histenv_walker.job` (array 0–3), then `phase2_determinism_walker.job` (array 0–3). That is `5 × 18 + 4 + 4` = 98 jobs. Wave 2 submits array tasks 18–35 of the same five arms, in the same order, and only when the gpu queue has room for 90 more jobs of this user. Wave 2 does not contain either determinism job. It is not held until wave 1 has finished running, and it is not submitted one arm at a time. Both waves contain every confirmatory arm.

## Budget addition

The measured per-run wall clock stays `results/planb/planb_rime_power.json` key `wallclock.median_s` = 11637.8397564888 s. The job limit stays 29100 s (`08:05:00`). The SU rate stays 20 SU per minute. These four added runs are projected from that same median. No separate wall clock was measured for a job that omits `PYTHONHASHSEED`.

- Four runs, median GPU-hours: `4 × 11637.8397564888 / 3600` = 12.930933062765334.
- Four runs, limit GPU-hours: `4 × 29100 / 3600` = 32.333333333333336.
- Four runs, elapsed SU: `4 × 20 × (11637.8397564888 / 60)` = 15517.1196753184.
- Four runs, limit SU: `4 × 20 × 485` = 38800.
- Amended design, median GPU-hours: `188 × 11637.8397564888 / 3600` = 607.7538539499707.
- Amended design, limit GPU-hours: `188 × 29100 / 3600` = 1519.6666666666667.
- Amended design, elapsed SU: `188 × 20 × (11637.8397564888 / 60)` = 729304.6247399647.
- Amended design, limit SU: `188 × 20 × 485` = 1823600.

The 184-run figures in the parent remain the record of the design before this amendment.
