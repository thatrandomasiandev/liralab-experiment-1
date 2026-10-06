# Plan B pre-registration: RIME against a concurrent PEBBLE control

**Locked:** 2026-10-06, before any Plan B job file, seed assignment, or run directory exists.  
**Power record:** `tools/planb_rime_power.py` and `results/planb/planb_rime_power.json`, commit `923c05b13092c0362eea6c781fb237f6402ca703`. Every power and wall-clock number below is a key in that JSON, or an arithmetic consequence of those keys with the formula written next to it.  
**Not a result.** This file does not contain a Plan B outcome.

The pilot is the opened Stoc Mistake pool only: `PEBBLE_nullspace_stoc_mistake_m0.2_fb1000`, seeds 21051–21060, scored in commit `c25f5d3111551c610da686ef94d0860a2109938e` (`results/GAUGE_TEST1P_RESULTS.md`). Final returns are `results/gauge/test1p_stage_b_scores.json`, key `events[].e2_detail.last20_mean`. Episode wall clock is the sum of `train.csv` column `duration` on those ten runs only. Those files are pilot data. They are used for power and variance. They are not evidence for H_B or H_H. S1, S2, H1, H2, and the seeds named below were not opened for this document.

Standing rule: any ambiguity is resolved in the way less favorable to the hypothesis under test.

---

## 1. Hypotheses

**H_B (method).** Adding RIME, as locked in `docs/RIME_SPEC.md` and implemented in this repository, to PEBBLE under the Walker Mistake teacher (ε = 0.2, `max_feedback` 1000, 500,000 steps) reduces persistent collapse and raises final true return. The mechanism claim is that it does so by reducing reproduction of flipped labels.

Measured reproduction, from `results/GAUGE_MEMORIZATION_RESULTS.md`. On the phase-1 triple the fractions are 0.9736842105 (seed 12348), 0.962962963 (seed 20011), and 0.9473684211 (seed 20012). Across the nine ε = 0.2 runs in that table the committed span is 0.9027777778 to 0.9880239521. Seven of the nine printed fractions lie between 0.95 and 0.99. Two do not: 0.9473684211 and 0.9027777778. The mechanism sentence uses those measured fractions. A rounded “95–99%” band is not the claim.

The fraction is `nsd.memorization.flipped_label_reproduction`. The module states it: “fraction of flipped pairs whose predicted label equals the stored label,” undefined when the flipped count is below `MIN_PAIRS` (10). A flipped pair is a non-tied pair (`r_seg1 ≠ r_seg2`) whose `buffer_label` differs from the clean label. The predicted label is the argmax of the two ensemble-mean segment sums. Equal sums match neither label.

**H_H (diagnostic).** Held-out preference error at the freeze predicts E2. The score is `1 − acc_heldout`, computed exactly as `heldout_one_minus` in `results/gauge/score_test1p_stage_b.py`: the last row of `reward_update_metrics.csv` with `step` ≤ 190000, then one minus `acc_heldout` when that value is finite.

```python
metrics = pd.read_csv(metrics_path)
eligible = metrics.loc[metrics["step"] <= 190000]
if eligible.empty or "acc_heldout" not in metrics.columns or "acc_onpolicy" not in metrics.columns:
    missing["heldout"].append(seed)
    missing["onpolicy"].append(seed)
    held.append(None)
    onpol.append(None)
else:
    last = eligible.iloc[-1]
    h = float(last["acc_heldout"])
    o = float(last["acc_onpolicy"])
    if not math.isfinite(h):
        missing["heldout"].append(seed)
        held.append(None)
    else:
        held.append(1.0 - h)
```

`held` is the value stored as `heldout_one_minus`. On the opened primary ten, that score had AUROC 0.9375 and exact one-sided permutation p = 0.044444444444444446 (2/45), with 2 E2 events (`results/GAUGE_TEST1P_RESULTS.md`). That is a lead. It is not evidence. This document tests it on unopened runs only. The opened Stoc Mistake pool is not in the H_H sample.

---

## 2. Arms

Both arms are fresh seeds, registered after this file, and submitted from one commit so they share the binary.

| Arm | What it is | Seeds | Experiment tag | Job |
|---|---|---|---|---|
| A | PEBBLE, `rime=false` | 21104–21153 (n = 50) | `PEBBLE_planb_control_m0.2_fb1000` | `carc/jobs/planb_control_walker.job` |
| B | PEBBLE + RIME | 21154–21203 (n = 50) | `PEBBLE_rime_walker_m0.2_fb1000` | `carc/jobs/planb_rime_walker.job` |

`rime=false` is the control because commit `27d7f088c1df9d7d4e53c36478faadfa3723d14e` shows that flag matches PEBBLE. Arm B uses the settings in `carc/jobs/rime_walker.job`: `feed_type=0`, and the RIME parameters in `docs/RIME_SPEC.md` section 5. `feed_type=0` is discrepancy D14. The RIME paper and the official shell sample by disagreement (`feed_type=1`). This comparison keeps uniform queries so the training difference is the RIME update, not the query rule. The unseeded file `carc/jobs/rime_walker.job` is not a Plan B submission.

Shared protocol, both arms: Walker-walk, Mistake, `teacher_beta=-1`, `teacher_gamma=1`, `teacher_eps_mistake=0.2`, skip and equal margins 0, `num_train_steps=500000`, `num_unsup_steps=9000`, `num_interact=20000`, `max_feedback=1000`, `reward_batch=100`, `reward_update=50`, actor and critic learning rate 0.0005, `activation=tanh`, `deterministic=true`, `dump_nullspace=true`, `log_teacher_acc=true`, `enable_causal_metrics=true`, `val_fraction=0.2`, `fixed_ref_size=256`, `onpolicy_acc_pairs=64`, `onpolicy_acc_episodes=3`, `save_rm_every_update=true`, `eval_frequency=20000`. Arm B adds `rime=true` and `rime_threshold_variance=kl`, `rime_threshold_alpha=0.5`, `rime_threshold_beta_init=3.0`, `rime_threshold_beta_min=1.0`, `rime_k=60`, `rime_flipping_tau=0.001`, `rime_least_reward_update=15`. Arm A passes `rime=false` and does not pass those RIME keys.

Seeds 21104–21203 were free in `results/seed_registry.yaml` when this file was written. They avoid 21101–21103 (optional oracle block in `results/HELD_OUT_FREEZE_RM_GRID_PLAN.md`) and 22021–22023 (quadruped). The registry commit after this file must use exactly these two blocks. A collision found by the empty-check below stops submission. It does not authorize a silent renumber.

**Why the concurrent control is the comparison that counts.** Arm A is the same commit, the same script family, and the same submission as arm B, with `rime=false` as the training difference. Historical Mistake runs are a secondary description only. The Stoc pool was already opened, so it cannot be a blinded control. Phase 1 seeds 12348, 20011, and 20012 were trained for 260,000 steps, and E2 is defined only on 500,000-step runs. Putting B next to those histories confounds the method with the revision, the length, and the fact that the histories have been read. After both arms are scored, the write-up may place B’s mean and E2 count beside the published Stoc numbers. That placement is not a p-value.

---

## 3. Endpoints

Final true return of a run is the mean of `train.csv` column `true_episode_reward` over the last twenty training episodes after sorting by `step`. That is `e2_last20` in `results/gauge/score_test1p_stage_b.py`. E2 is that mean below 100. A run whose maximum `step` is below 490000, or which has fewer than 20 episodes, is INCOMPLETE and is dropped. Dropped runs are not imputed. If either arm finishes with fewer than 50 complete runs, every verdict below is reported and additionally labeled UNDERPOWERED. Seeds are not added after any outcome file of either arm has been opened.

### 3.1 Planning effect

The design effect is a halving of the collapse rate, not elimination.

The pilot E2 count is 2/10, so the planning rate for arm A is `p_A = 0.2`. Halving means `p_B = 0.1`. On the return scale the same alternative is a mixture: with probability 0.1 draw from the two pilot E2 means, otherwise from the eight non-E2 means. Arm A is a uniform resample of all ten pilot means. Elimination (`p_B = 0`, arm B drawn only from the eight non-E2 means) is reported because a first-pass calculation used it. It is not the effect this study is sized to. H_B says RIME reduces collapse. It does not say RIME removes it. Sizing to elimination would make a smaller study look powered. This document does not do that.

From the pilot keys `pilot.success_mean` = 532.5081398606325 and `pilot.collapse_mean` = 77.8382057275301, the halving mixture shifts the expected final return by `0.1 × (success_mean − collapse_mean)` = 45.46699341331024. The pilot sample variance (`pilot.variance_sample`, ddof = 1) is 56153.07981725771, so the sample standard deviation is its square root, 236.96641073632716. The shift is small relative to that spread. That is why the mean test is weak. It is not a reason to write down a larger effect.

### 3.2 Tests whose power was computed

Alpha is 0.05, one-sided, throughout.

**(i) Mean.** Statistic `mean(B) − mean(A)` on the per-run final returns. Permutation test: pool the complete runs, reassign the arm labels, and count assignments with statistic at least as large as observed. The power study used 1999 random assignments plus the observed one, `p = (1 + count) / 2000`, generator `numpy.random.Generator(PCG64(20261006))` inside `tools/planb_rime_power.py`. The analysis uses a new generator `PCG64(20261007)`, same count, and does not resume the power-study stream. `C(100, 50)` is not enumerated.

**(ii) E2 rate.** One-sided Fisher exact test. Rows are (B, A), columns are (E2, not E2), `scipy.stats.fisher_exact(..., alternative="less")`. Power is the exact product-binomial probability of `p ≤ 0.05` when `K_A ~ Binomial(n, 0.2)` and `K_B ~ Binomial(n, p_B)` are independent. This reproduces the first-pass figures. At `p_B = 0`, power is 0.3703517360973315 at n = 20 and 0.924085504550108 at n = 40. At `p_B = 0.1` and n = 40, power is 0.24454457854046785. Keys: `fisher.headline`.

**(iii) CVaR20.** For a sample of size n, `k = max(1, floor(0.2 n))`, and CVaR20 is the mean of the k smallest final returns. At the registered n = 50, k = 10. Statistic `CVaR20(B) − CVaR20(A)`. The test is a pooled bootstrap: each of 999 replicates draws n returns with replacement from the pooled sample for A* and, independently, n for B*. `p = (1 + count of replicates with statistic ≥ observed) / 1000`. The analysis generator is a new `PCG64(20261006)`. Higher CVaR20 is the direction of H_B.

Monte Carlo powers used 2000 simulations. The standard error is `sqrt(power × (1 − power) / 2000)`, key `mc_standard_error`.

### 3.3 Power

Fisher scan, key `fisher.scan`. Elimination is `p_B = 0`. Halving is `p_B = 0.1`. The entries at n = 250 and n = 300 for elimination exceed 1 by a few units in the last place because the binomial probabilities were summed in float64. They are not used.

| n per arm | Fisher, elimination | Fisher, halving |
|---:|---:|---:|
| 10 | 0.12087388160000005 | 0.04478570046254487 |
| 15 | 0.3518378954260483 | 0.09462764512613885 |
| 20 | 0.3703517360973315 | 0.10922389538162477 |
| 25 | 0.5793256907478694 | 0.15851444459701222 |
| 30 | 0.7447667452596822 | 0.1616464338480275 |
| 35 | 0.8565082903071674 | 0.2031957927654826 |
| 40 | 0.924085504550108 | 0.24454457854046785 |
| 45 | 0.9617640016997474 | 0.27218214417458364 |
| 50 | 0.9815039849397935 | 0.30541130715771264 |
| 55 | 0.9913491708521661 | 0.3384312333219298 |
| 60 | 0.9960674069212669 | 0.37113637248476333 |
| 65 | 0.9982552481871445 | 0.38831781745087907 |
| 70 | 0.9992420195372563 | 0.41618884582593846 |
| 75 | 0.9996766900008343 | 0.4450736057272604 |
| 80 | 0.9998643009001023 | 0.4720110028975465 |
| 85 | 0.9999438525742432 | 0.4917210153122205 |
| 90 | 0.9999770623763661 | 0.5183888690745494 |
| 95 | 0.9999907359438638 | 0.5427931937100705 |
| 100 | 0.9999962968269479 | 0.5672979505019508 |
| 105 | 0.9999985334889828 | 0.5909530493185102 |
| 110 | 0.9999994241651565 | 0.6049738535433699 |
| 115 | 0.9999997756488067 | 0.6252221606778295 |
| 120 | 0.9999999132130467 | 0.6419892520307502 |
| 150 | 0.9999999997427289 | 0.7436449533740553 |
| 200 | 0.9999999999999996 | 0.8541454406807667 |
| 250 | 1.000000000000014 | 0.9192531477315742 |
| 300 | 1.000000000000017 | 0.9567666018394041 |

The smallest integer n with Fisher power at least 0.8 is 33 under elimination (power 0.8178742614203363; n = 32 is 0.7956160995139854) and 173 under halving (power 0.8002559946774451; n = 172 is 0.7977256198479664). Keys: `fisher.smallest_n_elimination_power_0_8` and `fisher.smallest_n_halving_power_0_8`.

Return endpoints, key `continuous.arms`. Each cell is Monte Carlo power, then its standard error.

| n | Effect | Mean permutation | CVaR20 bootstrap |
|---:|---|---:|---:|
| 10 | elimination | 0.249 (0.009669513948487793) | 0.2535 (0.009727223396221554) |
| 10 | halving | 0.1195 (0.007253266505513223) | 0.093 (0.0064942667022536114) |
| 20 | elimination | 0.429 (0.011067045676240792) | 0.7675 (0.009445733163709422) |
| 20 | halving | 0.164 (0.0082796135175502) | 0.202 (0.008977638887814545) |
| 30 | elimination | 0.5715 (0.011065436051055557) | 0.9375 (0.005412658773652742) |
| 30 | halving | 0.205 (0.009027042705116665) | 0.2725 (0.00995599693652022) |
| 40 | elimination | 0.6845 (0.010391336535787877) | 0.9835 (0.002848486440199423) |
| 40 | halving | 0.235 (0.009480901855836289) | 0.3435 (0.010618562755853544) |
| 50 | elimination | 0.77 (0.009410100955887773) | 0.9965 (0.0013205585939290896) |
| 50 | halving | 0.2765 (0.010001193678756551) | 0.383 (0.010869935602385139) |

Arm sizes considered for the return endpoints: 10, 20, 30, 40, 50. Arm sizes considered for Fisher: every row of the scan above, plus the exact integers 32, 33, 172, and 173.

### 3.4 What is registered

**Primary endpoint.** CVaR20 of final true return, arm B greater than arm A, the bootstrap in §3.2 (iii). At every considered n ≥ 20, under the halving mixture, its Monte Carlo power is higher than the mean permutation’s. At n = 10 the mean is higher (0.1195 against 0.093). The registered comparison is the one at the arm size we run.

**n per arm.** 50. It is the largest return-endpoint size that was simulated, and it is the largest equal split that still fits in one submission under the gpu partition’s cap of 100 queued jobs (50 + 50).

**This primary is UNDERPOWERED.** Under the halving mixture its power at n = 50 is 0.383, standard error 0.010869935602385139. The mean at the same place is 0.2765. Fisher’s halving power at n = 50 is 0.30541130715771264. None of these reach 0.8. The Fisher test of halving first reaches 0.8 at n = 173 per arm, which is 346 jobs. That cannot be one concurrent submission under a queue cap of 100. CVaR power at n = 173 was not computed. The study is not resized to elimination in order to clear 0.8. Under elimination, CVaR at n = 30 has power 0.9375 and Fisher at n = 33 has power 0.8178742614203363. Those figures stay in the table. They are not the design.

**Secondary endpoint.** E2 rate, the Fisher test in §3.2 (ii), arm B lower than arm A. It does not gate H_B. A secondary rejection with a primary non-rejection is reported and is not a pass of H_B.

**Report only.** The flipped-label reproduction fraction of each complete run, and the AUROC of that fraction against E2 on the pooled complete runs of A and B. The AUROC uses `nsd.stats.auroc` and the exact one-sided permutation p when `C(n, k) ≤ 2_000_000`. Above that bound the p-value is a Monte Carlo permutation with 19999 draws plus the observed assignment, generator `PCG64(20261009)`, runs ordered by `(experiment, seed)`. There is no pass bar.

The mean permutation test of §3.2 (i) is reported in the same way. It is not a second primary. One primary means one gate.

---

## 4. H_H

**Pool.** Arm A, plus the unopened PEBBLE Mistake ε = 0.2 runs below. Arm B is not in this pool. The opened Stoc pool is not in this pool.

| Block | Seeds | Eligibility | When it enters |
|---|---|---|---|
| Arm A | 21104–21153 | This control. Same protocol as §2. | Every complete run. |
| H1 | 21081–21083 | `carc/jobs/specs/nullspace_heldout_h1_walker.yaml`: Walker, Mistake ε = 0.2, `max_feedback` 1000, 500,000 steps, `feed_type=0`, `deterministic=true`, same batch, update, interact, and unsupervised length as arm A. The job predates the `rime` flag. Commit `27d7f08` is the claim that `rime=false` matches that PEBBLE path. `log_teacher_acc` is absent on the H1 job. Amendment 5 calls that flag logging-only. | Included. Outcomes stay closed until Stage B of this document. |
| S1 | 21031–21040 | `results/BASE_RATE_PREREG.md` setting S1: the same training knobs, `log_teacher_acc=true`. Amendment 5 excludes S2 (`max_feedback` 500) because the freeze is not at step 190000. S2 is not eligible here either. | Included only if both Amendment 5 S1 Stage A χ records are already committed before any S1 outcome file is opened. If they are not committed when the first outcome file of this pool is opened, S1 is absent and is not added later. |
| H2 | 21084–21088 | `carc/jobs/specs/nullspace_heldout_h2_walker.yaml`, same protocol as H1, tag `PEBBLE_nullspace_heldout_h2_m0.2`. The block is reserved and was not submitted when this file was written. | Included only if those runs are already complete, and their outcome files are still unopened, when the first outcome file of this pool is opened. Otherwise absent, and not added later. |

A run with a missing or non-finite `acc_heldout`, or a missing ensemble standard deviation, is INCOMPLETE and is dropped from both the primary score and the negative control. Dropping a run cannot be undone after the first outcome file is opened.

**Primary statistic.** AUROC of `1 − acc_heldout` against E2, `nsd.stats.auroc`, exact one-sided permutation p over every assignment with the observed number of positives, the observed assignment included. If `C(n, k) > 2_000_000`, the p-value is the Monte Carlo permutation with 19999 draws, generator `PCG64(20261008)`, runs ordered by experiment (arm A, H1, S1, H2) then seed.

**Pass bar.** AUROC ≥ 0.75 and p ≤ 0.05, and the negative control below holds. Both numbers are the Test 1P co-primary bar, applied here to a single score with no Holm adjustment. Loosening either number would make the lead easier to “confirm.”

**Minimum events.** At least 4 E2 runs and 4 non-E2 runs in the scored pool. Below either count the verdict is UNDERPOWERED. The lead had 2 events. Confirmation at 2 events would repeat the lead’s sample size in the only place the p-value can move. Four is twice that count. It is not a number fit to the expected event total.

**Negative control.** Ensemble standard deviation at the freeze, the Stage A comparator from `results/GAUGE_TEST1P_PREREG.md`: for each row of `sa_flat` in `archive_190000.npz`, the population standard deviation (divide by 3) of the three frozen members’ per-step outputs, then the mean over rows. Same AUROC machinery, same direction (larger score predicts E2). H_H passes only if the held-out AUROC is strictly greater than the ensemble-SD AUROC. On the opened lead the ensemble-SD AUROC was 0.5. That number is not reused as data. It is why this score is the control: it was the pre-specified comparator that did not separate E2.

**S1 gate.** If S1 is in the pool, its `train.csv`, `eval.csv`, `causal_window.csv`, and `reward_update_metrics.csv` stay closed until the S1 χ commit required by `results/GAUGE_TEST1P_AMENDMENT5_2026-10-02.md` exists. This document does not change the Test 1P verdict. Amendment 5 already fixed that verdict as FAIL on the ten-run pool, and the expansion cannot reopen it.

---

## 5. Kill rules and ship controls

Reproduction is compared on the runs where the fraction is defined. The arm mean is the mean of those defined fractions.

- If the mean fraction on B is not strictly less than the mean fraction on A, or if either arm has fewer than 10 runs with a defined fraction, H_B’s mechanism comparison is uninformative. The primary return test is still reported. It is not interpreted as evidence that RIME worked by editing flipped labels.
- If the mean fraction on B is strictly less than on A, and the primary bootstrap does not reject, and the secondary Fisher test does not reject, H_B’s mechanism is refuted. Reproduction moved. Collapse and final return, as gated here, did not.
- If the mean final return on B is strictly less than on A, report harm. The same sentence is reported if CVaR20(B) is strictly less than CVaR20(A). Harm does not require a significant test in the harmful direction. A point estimate on the wrong side is the report.

**Ship control.** `rime=false` stays byte-identical to PEBBLE. On 2026-10-06, `python3 tools/rime_false_differential.py --short` printed `identical` and exited 0. That command is the tool’s short CPU pair (`SHORT_OVERRIDES`, 30 train steps), the same pair `tests/test_rime_false_inert.py` runs. The 6,000-step comparison is `--compare` of two existing directories and was not rerun for this lock. Commit `27d7f08` remains the earlier proof. `make check` reruns the short test. A failure of that test after this file is committed voids arm A as a PEBBLE control until a dated amendment says otherwise.

**Sanity arm, not submitted.** If budget remains after this study, add arm C: PEBBLE + RIME with an oracle teacher (`teacher_eps_mistake=0`, every other B setting unchanged), and a concurrent PEBBLE oracle arm with `rime=false`. Seeds would be the next free block after 21203, of the same length, in a later pre-registration. The existing oracle seeds 12345, 20001, and 20002 are 260,000-step runs, so they are the wrong length for this check. The sanity claim is that RIME must not hurt: the oracle RIME arm’s mean final return is not strictly below the concurrent oracle PEBBLE arm’s. A strict deficit means the RIME machinery costs return when there are no flipped labels to edit, and a Mistake-arm gain cannot be read as pure robustness. This arm is not part of the present submission, and it is not a reason to shrink A or B.

---

## 6. Budget

**Measured wall clock.** On each opened Stoc Mistake run, `train.csv` column `duration` is the episode time logged at `BPref/train_PEBBLE.py` (`time.time() - start_time` when an episode completes). The sum over the 498 episodes is the training-loop wall clock. It excludes time before the first dump and after the last dump. It is not an `sacct` elapsed time. Those sums are `wallclock.rows` in the power JSON. The minimum is 10757.238293170929 s (seed 21054), the median of the ten sums is 11637.8397564888 s, and the maximum is 11883.923555374146 s (seed 21056). The median is the average of the 5th and 6th order statistics because the count is even.

The Phase 1 retry wall times in `results/seed_registry.yaml` (01:47:33 and 01:48:35, and 1h37m for seed 20012) are 260,000-step runs. They are not the 500,000-step measurement.

**Job limit.** The gpu jobs in this repository use measured median × 2.5, rounded up. `carc/jobs/GAUGE_TEST1P_CPU.md` rounds that product up to the next minute. `ceil(11637.8397564888 × 2.5 / 60) × 60 = 29100` s, which is `08:05:00`. Key `wallclock.slurm_limit_s`. Both Plan B jobs request `08:05:00`. A 48:00:00 request is the partition maximum cited below, not the limit these jobs use, because a 500,000-step wall clock was measured.

RIME’s extra cost relative to PEBBLE was not measured. The projection below uses the PEBBLE median for both arms. If RIME is slower, arm B’s true cost is higher, and a run that hits `08:05:00` without reaching step 490000 is INCOMPLETE under §3.

**Projected cost at n = 50 per arm (100 runs).** GPU-hours at the measured median: `100 × 11637.8397564888 / 3600` = 323.27332656913336. GPU-hours if every job runs to the limit: `100 × 29100 / 3600` = 808.3333333333334.

**CARC limits**, from the Discovery “Running Jobs” page (https://www.carc.usc.edu/user-guides/hpc-systems/using-our-hpc-systems/running-jobs), gpu partition: maximum run time 48 hours, maximum concurrent GPUs 36, maximum concurrent jobs running 36, maximum concurrent jobs queued 100. The same page charges 4 SU per P100-minute, 1 SU per CPU-minute, and 1 SU per 4 GB-minute. This job requests 1 P100, 8 CPUs, and 32 GB. The projection assumes those three rows add, which is 20 SU per minute, and that the charge follows elapsed time rather than the full reservation. Under that assumption the measured-duration charge is `100 × 20 × (11637.8397564888 / 60)` = 387927.99188295996 SU, and the charge if every job hits the limit is `100 × 20 × 485` = 970000 SU. The account’s remaining allocation was not read. Reading it would mean logging into CARC, which this lock does not do.

A powered Fisher test of the halving alternative, n = 173 per arm, is 346 jobs. That is `346 × 11637.8397564888 / 3600` = 1118.5257099292014 GPU-hours at the measured median, and it does not fit in one queue of 100. It is not the registered design.

**Empty-check.** Before `sbatch`, reuse the H2 pattern in `results/NULLSPACE_HELDOUT_AMENDMENT2_2026-09-28.md`: list the Hydra directories for seeds 21104–21203 on CARC. The listing must be empty. A hit is a collision. Submission stops.

---

## 7. Blinding and analysis

Stage A and Stage B are different commits. The results file is `results/PLANB_RIME_RESULTS.md`. The Stage A record is `results/planb/planb_stage_a.json`.

**Stage A**, before any `train.csv`, `eval.csv`, `causal_window.csv`, or `reward_update_metrics.csv` of arm A, arm B, or an H_H run is opened for this study:

- Ensemble standard deviation at `archive_190000.npz`, definition in §4, for every run that will be scored.
- Reproduction fraction from the preference buffer and the frozen reward model at step 190000, via `nsd.memorization.flipped_label_reproduction`, for arms A and B. The four outcome files are not read. A fraction that is undefined under `MIN_PAIRS` is stored as null.

The Stage B commit’s parent must contain that record, with one object per run whose outcome files Stage B opens. The test that enforces the parent check is added in the Stage B commit, on the pattern of `tests/test_gauge_test1p_blinding.py`. Until `results/PLANB_RIME_RESULTS.md` exists, that test passes.

**Stage B** opens the outcome files once, for both arms together, and scores. It does not recompute ensemble standard deviation or the reproduction fraction. It does not open one arm, look at the primary statistic, and then decide whether to open the other.

Order inside Stage B, fixed so a later reader cannot pick the flattering sequence: incompleteness, harm (the two point-estimate comparisons in §5), primary bootstrap, secondary Fisher, reported mean permutation, reported reproduction summary, then H_H. H_H uses only arm A and the eligible sealed runs. It does not use arm B.

**Who.** The author of the Stage A commit is the person who has not opened those outcome files. The Stage B commit may be the same person only if that is still true at Stage A and the files are opened after the Stage A commit is on `HEAD`. A file opened before Stage A is committed makes that run INCOMPLETE for every endpoint, which is the less favorable reading.

---

## 8. What a pass is

H_B passes only if the primary bootstrap rejects in the favorable direction, the ship control still holds, and the study is not labeled UNDERPOWERED under §3. A pass with an uninformative mechanism comparison is reported as a return result whose mechanism was not shown. A pass with a refuted mechanism is reported as a return result that did not travel through flipped-label reproduction. Harm is reported whenever §5 says so, including on a primary pass if one of the two point estimates is on the wrong side of the other.

H_H passes only if the pool meets the event minimum, the AUROC bar and the p-value bar both hold, and the held-out AUROC is strictly above the ensemble-SD AUROC. Otherwise, when the event minimum holds, H_H fails. When the event minimum does not hold, H_H is UNDERPOWERED.

Neither pass is a claim about a human teacher, another environment, or `feed_type=1`.

---

## Ready / Not evidence / To claim

1. **Ready:** the hypotheses, the concurrent arms and the seed blocks, the primary (CVaR20) and its underpowered declaration, the secondary and report-only endpoints, the H_H pool and bars, the kill rules, and the measured wall-clock limit.
2. **Not evidence yet:** any Plan B return, E2 label, reproduction fraction, or held-out accuracy. The pilot powers are design calculations. The Test 1P held-out AUROC remains a lead.
3. **To claim a finding:** submit both arrays from the commit that contains the jobs, after the empty-check, then Stage A, then Stage B, and apply the pass rules above without relaxing the halving effect or the 0.8 shortfall.
