# Phase 2 pre-registration: oracle-filter decomposition and matched-accuracy flip type

**Locked:** 2026-10-07, before any phase-2 job file, seed-registry block, or run directory exists.  
**Power record:** `tools/phase2_power.py` and `results/phase2/phase2_power.json`. Every power number below is a key in that JSON, or an arithmetic consequence of those keys with the formula written next to it. Wall-clock inputs are keys in `results/planb/planb_rime_power.json`.  
**Not a result.** This file does not contain a phase-2 outcome.

The pilot is already-opened data only. Sizing uses Plan B arms A and B: `results/planb/planb_stage_b_scores.json`, key `runs[].final_return`, populations `arm_a` (seeds 21104–21153) and `arm_b` (seeds 21154–21203). The secondary H_E power uses the opened Stoc Mistake and A80 pools: `results/stoc_teacher_measured.json`, key `runs[].e2.last20_mean`. Those files are pilot data. They are used for power and variance. They are not evidence for H_C, H_D, or H_E. H1 and S1 stay closed for this calculation: Plan B arm A is the larger opened Mistake control, and its sample variance is the one the design uses. S2 and H2 were not opened. No phase-2 outcome file exists.

Standing rule: any ambiguity is resolved in the way less favorable to the hypothesis under test.

Plan B’s pass rule is not reused. `results/PLANB_RIME_RESULTS.md` records that Section 3.4 labeled the halving design underpowered and Section 8 then barred a pass, so the Stage B scorer returned UNDERPOWERED after the primary bootstrap had rejected. A power shortfall in this document changes only the reading of a non-rejection. It never converts a favorable rejection into a non-pass.

---

## 1. Hypotheses

**H_C (primary, C3).** Removing exactly the flipped labels raises final return relative to the Mistake control. The scripted teacher knows which labels it flipped: in `BPref/reward_model.py` `get_label`, the Mistake draw is `noise_index = rand_num <= teacher_eps_mistake`, and those entries are the flipped labels. Arm C discards those pairs before they are stored. Arm A stores them.

The opened Plan B contrast is the reason to ask this, and it is not this test. On arms A and B, mean final return moved from 525.6036708134816 to 646.4732911518512 and CVaR20 from 297.1315281755607 to 465.73158493825974 (`results/planb/planb_stage_b_scores.json` and `results/phase2/phase2_power.json` keys `pilot_planb.arm_a.mean`, `arm_b.mean`, `cvar20_a`, `cvar20_b`). The CVaR20 bootstrap p-value is 0.001 (`results/planb/planb_stage_b_scores.json`, the primary-bootstrap `p`). Mean flipped-label reproduction moved from 0.9697318094108823 to 0.4414874423027226 (same file, `reported_reproduction_summary.mean_a` and `mean_b`). E2 was 0/50 in both arms (`results/PLANB_RIME_RESULTS.md`). RIME also changes warm start, critic reset, and which pairs receive gradients (`results/review/NOVELTY_VERDICT_FLIPS.md`, C1). H_C isolates removal of the known flips.

**H_D (decomposition, secondary).** RIME recovers a positive share of the discard-arm gain,

`share = (mean(B) − mean(A)) / (mean(C) − mean(A))`,

with a bootstrap interval. C is an oracle reference, not a ceiling. Patel et al. (COLM Insights 2024), Table 4, report a DPO setting in which 25% synthetic flips outperformed clean-label training (`results/review/lit/patel2024_paradox_preference.md`). The interval is not truncated to [0, 1]. A share above 1 is reported as a share above 1.

The same ratio with C' in the denominator is reported and does not gate H_D. Deletion and correction are different references (`results/review/NOVELTY_VERDICT_FLIPS.md`, C3).

**H_E (C2, secondary).** At matched realized teacher accuracy, the uniform-flip Mistake teacher yields lower final return than the accuracy-matched Bradley–Terry teacher.

This is not the R³M comparison. Bukharin et al. (NeurIPS 2024), §5.1 and Figure 1, compare stochastic Bradley–Terry noise concentrated where true reward differences are unclear with irrational flips assigned to the largest true-return gaps. They do not match realized preference accuracy (`results/review/lit/bukharin2024_r3m.md`). Lee, Smith, and Abbeel (NeurIPS Datasets and Benchmarks 2021) compare Mistake and stochastic teachers at fixed parameters, not at realized accuracy (`results/review/lit/lee2021_bpref.md`). Li, Kethireddy, and Das (arXiv:2601.01904) compare uniform and margin-targeted preference noise at matched nominal corruption rates; the margin rule is not Bradley–Terry, and the rates are not realized accuracies (`results/review/lit/li2026_feature_noise_pbrl.md`). H_E passes only when the realized cumulative teacher accuracies of arms A and E match within the rule in §4.3. The opened Stoc contrast (Mistake 3/10 roll-20 collapses versus A80 0/10, one-sided Fisher p = 1) is a lead that failed its own collapse prediction (`results/STOC_TEACHER_RESULTS.md`). It is not evidence for H_E. Collapse is not the endpoint.

Liu et al. (NeurIPS 2020), Figure 1, already count corrupted examples predicted as the wrong stored label (`results/review/lit/liu2020_elr.md`). That measurement is why flipped-label reproduction is reported. It is not an endpoint of this study.

---

## 2. Arms

All confirmatory arms use fresh seeds, registered in the commit that follows this file, and are submitted from one later commit so they share the binary. The determinism rerun uses four already-scored Stoc seeds. Those outcomes are already known. The rerun is specified in §3 and is not one of these arms.

| Arm | What it is | Seeds | n | Experiment tag | Job |
|---|---|---|---|---:|---|
| A | PEBBLE, Mistake ε = 0.2, `rime=false`, `oracle_filter=false` | 21204–21239 | 36 | `PEBBLE_phase2_control_m0.2_fb1000` | `carc/jobs/phase2_control_walker.job` |
| B | PEBBLE + RIME, the Plan B arm B settings | 21240–21275 | 36 | `PEBBLE_phase2_rime_m0.2_fb1000` | `carc/jobs/phase2_rime_walker.job` |
| C | Oracle discard. Mistake ε = 0.2, each flipped label dropped before storage | 21276–21311 | 36 | `PEBBLE_phase2_oracle_discard_m0.2_fb1000` | `carc/jobs/phase2_oracle_discard_walker.job` |
| C' | Oracle correction. `teacher_eps_mistake=0`, `oracle_filter=false` | 21312–21347 | 36 | `PEBBLE_phase2_oracle_correct_m0.0_fb1000` | `carc/jobs/phase2_oracle_correct_walker.job` |
| E | Accuracy-matched Bradley–Terry, `teacher_mode=bt_matched`, `target_acc=0.8`, ε = 0 | 21348–21383 | 36 | `PEBBLE_phase2_btmatched_acc0.8_fb1000` | `carc/jobs/phase2_btmatched_walker.job` |

Seeds 21204–21383 were free in `results/seed_registry.yaml` when this file was written. They avoid 21101–21103 and 22021–22023. The registry commit after this file must use exactly these five blocks, plus the determinism note in §3. A collision found by the empty-check stops submission. It does not authorize a silent renumber.

**Why C is primary and why the intervention is discard.** H_C says the flipped labels are removed. Discard drops the pair whose `noise_index` is true and stores the other pairs with the labels the teacher would have stored. Correction, arm C', stores the rational label on every pair, including the pairs the Mistake draw would have flipped, so the stored count stays at the query count. Those are different interventions. Discard changes the number of stored labels. That confound is named here and is why C' is submitted at the same n: the correction share can be reported beside the discard share. C' does not gate H_C or H_D. Patel et al. are the reason neither arm is called a ceiling.

In the current `get_label`, the Mistake uniform draw runs for the default teacher and the flip is the comparison of that draw with ε. At ε = 0 the comparison keeps the rational label. Arm C' is that setting. It is not a second filter flag.

**Why the budget includes C'.** Section 7. At n = 36 the five arms plus the four-seed determinism rerun fit in two waves under the gpu queue cap of 100. C' is in this submission because that is true. It is not a sixth hypothesis.

**Flag.** `oracle_filter` is added to `BPref/config/train_PEBBLE.yaml`, default `false`. Arm C passes `oracle_filter=true`. Every other arm passes `oracle_filter=false` or omits it. When the flag is false, the label path is the current path. When it is true, `get_label` still draws the queries and the Mistake noise, still logs teacher accuracy on the pre-discard labels, and then drops every `noise_index` pair before `put_queries`. Dropped pairs do not enter the training preference buffer or the held-out preference buffer. The same query rule runs (`feed_type=0`). Fewer labels are stored.

Two tests are part of the flag commit, on the pattern of `tools/rime_false_differential.py`:

- Flag off is byte-identical to the parent commit of the flag (this pre-registration’s commit) on the short CPU pair. `train.csv` column `duration` is the only excluded field, as in that tool.
- Flag on: every stored training-buffer label and every stored held-out label equals the rational label. With `teacher_gamma=1`, the rational label is `1` when the stored segment-reward sum for segment 2 is strictly greater than the sum for segment 1, and `0` otherwise. The test must drop at least one pair, so a run that never flips cannot pass it.

`rime=false` remains the PEBBLE control. `tools/rime_false_differential.py --short` is still the ship control for that flag.

**Shared protocol.** Walker-walk, `teacher_beta=-1`, `teacher_gamma=1`, skip and equal margins 0, `num_train_steps=500000`, `num_unsup_steps=9000`, `num_interact=20000`, `max_feedback=1000`, `reward_batch=100`, `reward_update=50`, actor and critic learning rate 0.0005, `activation=tanh`, `deterministic=true`, `dump_nullspace=true`, `log_teacher_acc=true`, `enable_causal_metrics=true`, `val_fraction=0.2`, `fixed_ref_size=256`, `onpolicy_acc_pairs=64`, `onpolicy_acc_episodes=3`, `save_rm_every_update=true`, `eval_frequency=20000`, `feed_type=0`. `feed_type=0` is discrepancy D14 in `docs/RIME_SPEC.md`: the RIME paper samples by disagreement. Arms A and B keep uniform queries so the training difference between them is the RIME update.

Arm A passes `rime=false`, `oracle_filter=false`, `teacher_eps_mistake=0.2`, `teacher_mode=default`. Arm B passes `rime=true` and the Plan B RIME keys: `rime_threshold_variance=kl`, `rime_threshold_alpha=0.5`, `rime_threshold_beta_init=3.0`, `rime_threshold_beta_min=1.0`, `rime_k=60`, `rime_flipping_tau=0.001`, `rime_least_reward_update=15`, with `teacher_eps_mistake=0.2` and `oracle_filter=false`. Arm C is arm A plus `oracle_filter=true`. Arm C' is arm A with `teacher_eps_mistake=0`. Arm E is arm A with `teacher_eps_mistake=0`, `teacher_mode=bt_matched`, and `target_acc=0.8`.

Arm B is the same settings as `carc/jobs/specs/planb_rime_walker.yaml`. The unseeded file `carc/jobs/rime_walker.job` is not a phase-2 submission.

---

## 3. Determinism check

This is a pre-specified comparison. It is not a hypothesis test and it has no p-value. It does not change H_C, H_D, or H_E.

Rerun Stoc Mistake seeds 21053 and 21055 (collapsed under E2) and 21051 and 21052 (not collapsed) with `rime=false` and `oracle_filter=false` on the phase-2 commit. The training overrides are the Stoc Mistake branch in `carc/jobs/specs/nullspace_stoc_teacher_walker.yaml`: Walker, Mistake ε = 0.2, `teacher_mode=default`, `target_acc=0.8`, `max_feedback=1000`, 500,000 steps, `feed_type=0`, `deterministic=true`. Job: `carc/jobs/phase2_determinism_walker.job`. Tag: `PEBBLE_phase2_determinism_m0.2_fb1000`. Array order: 21053, 21055, 21051, 21052.

These four outcomes are already known. They are in `results/STOC_TEACHER_RESULTS.md` and `results/stoc_teacher_measured.json`. The rerun is a code-and-hardware comparison against those files, not a new sample.

The historical Stoc job did not export `PYTHONHASHSEED`. `tools/make_job.py` exports `PYTHONHASHSEED=0` for every job it renders, and the phase-2 code passes `rime=false` because the flag exists. Those two differences are declared. They are not edited out of the job generator for this rerun. If they make the series diverge, the verdict is diverged.

**Criterion.** For each seed, sort the original `train.csv` and the rerun `train.csv` by `step`. The comparison set is every row with `step` ≤ 500000. On the original Stoc runs that set is 498 rows, steps 2000, 3000, …, 499000 (`results/STOC_TEACHER_RESULTS.md`). The step sets must be identical. At each step, the parsed float64 values of `true_episode_reward` must be equal. The absolute tolerance is 0. The first diverging step is the smallest step that is present on only one side, or whose absolute difference is greater than 0.

A rerun whose maximum `step` is below 490000, or which has fewer than 20 episodes, is incomplete for this check. Incomplete is not “reproduced” and is not a diverging step.

**Report.** If all four seeds meet the criterion: reproduced. The code and hardware path are equivalent at this tolerance, and the opened 2/10 versus 0/50 E2 gap is then attributable to the seeds. If any seed diverges: diverged, and the first diverging step of each diverging seed is reported. That resolves item 3 of `results/review/PROTOCOL_AUDIT_STOC_VS_PLANB.md` as a real difference. The audit’s post-hoc Fisher figures stay post-hoc. This rerun does not replace them with a rate test.

---

## 4. Endpoints and power

Final true return is the mean of `train.csv` column `true_episode_reward` over the last twenty training episodes after sorting by `step`. That is the Plan B definition. E2 is that mean below 100. E2 is report-only. The opened collapse count is 2/73 Mistake runs: Stoc 2/10 against Plan B arm A 0/50 and the opened H1 + S1 pool 0/13 (`results/review/PROTOCOL_AUDIT_STOC_VS_PLANB.md`, key `chance.pooled_rate_2_of_73` = 0.0273972602739726 in `results/review/protocol_audit_stoc_vs_planb_numbers.json`). A study sized to that rate cannot put its endpoints on collapse. A run whose maximum `step` is below 490000, or which has fewer than 20 episodes, is INCOMPLETE and is dropped. Dropped runs are not imputed. Seeds are not added after any phase-2 outcome file has been opened.

### 4.1 Design effect

The effect the study is sized to is a location shift of the opened Plan B arm A returns by the measured mean gap

`mean(B) − mean(A) = 120.8696203383696`

(`results/phase2/phase2_power.json`, key `design_effect.delta_mean`). Under the alternative, a phase-2 arm A draw is a with-replacement resample of the 50 Plan B arm A returns, and an arm C draw is that resample plus 120.8696203383696. A location shift of this size moves CVaR20 by the same amount.

The measured CVaR20 gap is larger: 465.73158493825974 − 297.1315281755607 = 168.60005676269907 (key `design_effect.delta_cvar20_measured_not_the_shift`). Sizing to that larger gap would make the study look more powerful than the mean-gain alternative. This document does not do that.

Plan B arm A sample variance (ddof = 1) is 30209.100213755293, sample SD 173.80765292056415. Arm B sample variance is 19655.79368749709, sample SD 140.1991215646414. The pooled variance is 24932.44695062619. The conservative variance is the maximum, which is arm A’s (`pilot_planb.variance_max_of_arms`).

The equal-variance one-sided z approximation

`n = ceil(2 * variance * (z_{1−0.05} + z_{0.8})^2 / delta_mean^2)`

with `z_{0.95} = 1.644853626951472` and `z_{0.8} = 0.8416212335729143` gives n = 26 using arm A’s variance (raw 25.568285964720086), n = 17 using arm B’s variance (raw 16.63621062227565), n = 22 using the pooled variance (raw 21.102248293497865), and n = 26 using the maximum. Those four integers were considered. They are not the registered test. The z formula is not a permutation test and it is not a CVaR test. The normal approximation was also evaluated at every integer n from 4 through 80 under the maximum variance (key `normal_approximation.scan_var_max_n_4_to_80`). That scan does not choose n.

### 4.2 Tests

Alpha is 0.05, one-sided, throughout. The power-study generator is `PCG64(20261010)`, 2000 simulations, and is not resumed at analysis. The standard error is `sqrt(power * (1 − power) / 2000)`.

**(i) Mean.** Statistic `mean(C) − mean(A)` on the per-run final returns. Permutation test as in Plan B §3.2 (i): pool the complete runs, reassign the arm labels, 1999 random assignments plus the observed one, `p = (1 + count) / 2000`. Analysis generator `PCG64(20261011)`. The numeric comparison `statistic >= observed - 1e-9` is the one in `tools/planb_rime_power.py` and `tools/phase2_power.py`.

**(ii) CVaR20.** For a sample of size n, `k = max(1, floor(0.2 n))`, and CVaR20 is the mean of the k smallest final returns. At n = 36, k = 7. Statistic `CVaR20(C) − CVaR20(A)`. Pooled bootstrap as in Plan B §3.2 (iii): 999 replicates, each drawing n returns with replacement from the pooled sample for each arm, `p = (1 + count) / 1000`. Analysis generator `PCG64(20261012)`. If the two arms have different complete counts, each draw uses that arm’s complete count and that arm’s k.

H_C passes only if both (i) and (ii) reject in the favorable direction. The conjunction is the pass event. Its power is what the sample size is chosen for.

### 4.3 Power

Monte Carlo sizes considered: 8, 10, 12, 14, 16, 18, 20, 22, 24, 30, 32, 34, 36, 40, 44, 48. Each cell is the power, then its standard error, from `monte_carlo.arms`.

| n | Mean permutation | CVaR20 bootstrap | Both |
|---:|---:|---:|---:|
| 8 | 0.386 (0.01088586239119345) | 0.2 (0.00894427190999916) | 0.156 (0.00811369213120636) |
| 10 | 0.4215 (0.01104168805029376) | 0.335 (0.010554027667198908) | 0.26 (0.009808159868191384) |
| 12 | 0.5135 (0.011176263910627737) | 0.4235 (0.011048704675209669) | 0.336 (0.01056181802532121) |
| 14 | 0.5645 (0.011086923603957953) | 0.413 (0.011009791097019052) | 0.3375 (0.010573404134903763) |
| 16 | 0.6135 (0.010888474411045838) | 0.522 (0.0111695120752878) | 0.4265 (0.011058882176784416) |
| 18 | 0.6635 (0.010565693304274926) | 0.576 (0.011050429855892484) | 0.4775 (0.011169014056755413) |
| 20 | 0.718 (0.010061709596286309) | 0.633 (0.010777546102893738) | 0.5445 (0.01113597211742199) |
| 22 | 0.733 (0.009892193892155572) | 0.6485 (0.010675854766715403) | 0.5625 (0.01109264959331178) |
| 24 | 0.773 (0.009366723012879156) | 0.693 (0.010313849911647929) | 0.614 (0.01088586239119345) |
| 30 | 0.8625 (0.007700446415630719) | 0.8065 (0.008833395440033238) | 0.746 (0.009733550225893941) |
| 32 | 0.865 (0.007641171376170017) | 0.8145 (0.008691655480977141) | 0.756 (0.009603749267864087) |
| 34 | 0.8765 (0.00735689302627135) | 0.8355 (0.008289745170992895) | 0.7775 (0.009300369616310956) |
| 36 | 0.899 (0.006737915107805974) | 0.866 (0.007617217339685143) | 0.8195 (0.008599992732555068) |
| 40 | 0.928 (0.0057799653978203) | 0.901 (0.006678285708173917) | 0.8615 (0.007723915781519111) |
| 44 | 0.9475 (0.004987171041783106) | 0.9175 (0.0061519813881382975) | 0.888 (0.007051808278732484) |
| 48 | 0.967 (0.003994433626936366) | 0.9345 (0.005532167296819575) | 0.9155 (0.006219314672855845) |

**n per arm is 36.** It is the smallest Monte Carlo size at which the mean power, the CVaR20 power, and the conjunction power are all at least 0.8. At n = 34 the conjunction power is 0.7775. At n = 30 both separate tests are at least 0.8 and the conjunction is 0.746, so n = 30 does not power the pass rule.

**H_D.** Secondary. On the complete runs, `share = (mean(B) − mean(A)) / (mean(C) − mean(A))`. Bootstrap: 1999 replicates, generator `PCG64(20261013)`, resampling the complete runs of A, B, and C independently with replacement. The interval is the 0.025 and 0.975 linear quantiles of the replicates whose denominator is not zero. Replicates with a zero denominator are counted and omitted from the quantiles. If more than 5% of replicates have a zero denominator, the interval is undefined and H_D does not pass. H_D passes if the observed denominator is strictly positive and the lower quantile is strictly positive. Values outside [0, 1] stay outside [0, 1]. The same procedure with C' in place of C, generator `PCG64(20261015)`, is reported and is not a pass rule. The CVaR20 analogue of the discard share, computed on the same `PCG64(20261013)` resamples, is reported and is not a pass rule.

**H_E.** Secondary. The accuracy rule is the one already applied in `results/STOC_TEACHER_RESULTS.md` to the amendment sentence in `results/STOC_TEACHER_AMENDMENT_2026-09-28.md`: the comparison is “accuracy not matched” if any of the four gaps `|teacher_acc_cum(A) − teacher_acc_cum(E)|` is greater than 0.02, or if a gap cannot be computed. The four summaries are the unweighted mean and the nontie-weighted mean of the final logged `teacher_acc_cum`, and the same two means at the end of labeling. A gap of 0.02 exactly is matched. The return test is the mean permutation of §4.2 (i) with E in place of C, generator `PCG64(20261014)`, favorable direction `mean(E) − mean(A) > 0`. H_E passes only if accuracy is matched and that test rejects. The return test is still reported when accuracy is not matched. CVaR20 for E versus A is reported and does not gate H_E.

H_E’s Monte Carlo power, at the opened Stoc effect `mean(A80) − mean(M) = 402.5062643577436`, is 1.0 for the mean permutation and 1.0 for the CVaR20 bootstrap at every considered n from 10 through 48 (at n = 8 the mean power is 0.9995 and the CVaR power is 0.999). That power is for an effect as large as the opened Stoc gap. It is not a power for a smaller gap. The Stoc pools are not part of the H_E sample.

**Report only.** E2 counts and the one-sided Fisher table of E2, rows (C, A), columns (E2, not E2), `scipy.stats.fisher_exact(..., alternative="less")`. The same table for B versus A, C' versus A, and E versus A. Flipped-label reproduction on A, B, and E, definition in Plan B §1, undefined below `MIN_PAIRS` (10). Arm C is expected to have no stored flipped pairs; a defined reproduction fraction on C is reported and is a ship-control failure under §8 if any stored pair’s label disagrees with the rational label.

### 4.4 What a shortfall means

At the registered n = 36 the three H_C powers are at least 0.8, so the design itself is not pre-declared underpowered. If either arm in a tested pair finishes with fewer than 36 complete runs, that comparison is labeled UNDERPOWERED in addition to the test result. The tests are still run on the complete runs.

A pre-declared or incompleteness-driven power shortfall changes only the reading of a non-rejection. A non-rejection of an underpowered test is inconclusive. It is not a refutation. A rejection in the favorable direction remains a rejection, and it can still complete a pass. A power shortfall never converts a favorable rejection into a non-pass.

---

## 5. Replication and blinding

Stage A and Stage B are different commits. The results file is `results/PHASE2_RESULTS.md`. The Stage A record is `results/phase2/phase2_stage_a.json`.

**Stage A**, before any `train.csv`, `eval.csv`, `causal_window.csv`, or `reward_update_metrics.csv` of arms A, B, C, C', or E is opened:

- For every complete-looking run that will be scored, the flipped-label reproduction fraction at step 190000, via `nsd.memorization.flipped_label_reproduction`. The four outcome files are not read. A fraction undefined under `MIN_PAIRS` is stored as null.
- For arm C, and only as the ship control: on each stored training pair and each stored held-out pair with finite `r_seg1` and `r_seg2`, whether the stored label equals the rational label. Ties (`r_seg1 == r_seg2`) are counted separately and are not rational-label failures. No other statistic of those arrays is computed.

The Stage B commit’s parent must contain that record. The parent check is added in the Stage B commit, on the pattern of `tests/test_gauge_test1p_blinding.py`. Until `results/PHASE2_RESULTS.md` exists, that test passes.

**Stage B** opens the outcome files once, for all five arms together. It does not recompute the Stage A fractions. It does not open one arm, look at a primary statistic, and then decide whether to open another.

Order inside Stage B: incompleteness, harm (§8), H_C mean permutation, H_C CVaR20 bootstrap, H_D, H_E, reproduction summary, E2 tables, then the determinism report. The determinism rerun’s `train.csv` is opened in that last step and not before. Its result does not move any earlier clause.

**Runtime checks** may read only step and duration fields, as required by `results/review/PLANB_BLINDING_LOG.md`:

```bash
grep -o "S: [0-9]*\|D: [0-9.]* s"
```

**Independent replica.** Stage B is scored twice: once in the Stage B session, and once by an independent replicator. The replicator is a separate top-level session whose workspace root is a sandbox created by `tools/replica_sandbox.py` and launched by Josh (`docs/ENGINEERING.md` §10). The returned object is committed before any comparison. Agreement is clause by clause, not by float equality, under the rule in `results/PLANB_RIME_AMENDMENT1_REPLICATION_2026-10-07.md`. The clauses, in the Stage B order, are incompleteness, harm, the H_C mean test, the H_C CVaR20 test, H_D, H_E, the reproduction summary, the E2 tables, and the determinism report. Any disagreement on any clause makes that verdict `implementation-sensitive`. Both outcomes are reported. Neither is selected after inspection.

The replicator receives only this file, the phase-2 Stage A record, the raw permitted Stage A files, and the raw Stage B outcome files. No other repository file is copied. The sandbox manifest records every copied file.

---

## 6. Provenance

Plan B’s `versions.json` files have `git_hash` null (`results/PLANB_RIME_RESULTS.md`). `_write_versions_json` in `BPref/train_PEBBLE.py` sets that field from `git rev-parse HEAD`, and a git archive has no `.git`, so the call fails and the field is null.

The phase-2 ship writes the shipped commit into a file named `SHIPPED_COMMIT` at the archive root, one line, forty hexadecimal characters. The job copies that line into `versions.json` as `git_hash` when the file is present. `git rev-parse` remains the fallback when the file is absent and a checkout exists. A missing file and a failed rev-parse still store null. The flag commit does not do this. The provenance commit does, with a test that a tree without `.git` and with `SHIPPED_COMMIT` records that hash, and that a tree with neither records null.

The class in `results/review/FIX_LOG.md` is `ARCHIVE-GIT-HASH`. Plan B’s null hashes are not rewritten.

---

## 7. Budget

**Measured wall clock.** Plan B sacct elapsed times are not in the committed record (`results/review/PROTOCOL_AUDIT_STOC_VS_PLANB.md`: Start and End are missing for jobs 12747852 and 12747853). The measured 500,000-step training-loop wall clock is the one Plan B locked: the sum of `train.csv` column `duration` on the ten opened Stoc Mistake runs. The median of those ten sums is 11637.8397564888 s (`results/planb/planb_rime_power.json`, key `wallclock.median_s`). The minimum and maximum in that file are 10757.238293170929 s and 11883.923555374146 s. Both Plan B arms finished 50/50 complete under the 08:05:00 request derived from that median, so the request was long enough for those runs. It is not a measured Plan B elapsed time.

RIME’s extra cost, the discard arm’s saved updates, and the ε = 0 arms were not measured separately. Every projection uses the same median for every arm. If a run hits the limit without reaching step 490000, it is INCOMPLETE under §4.

**Job limit.** `ceil(11637.8397564888 × 2.5 / 60) × 60 = 29100` s, which is `08:05:00` (key `wallclock.slurm_limit_s`). Every phase-2 job requests `08:05:00` on one P100.

**Queue.** The Discovery “Running Jobs” page, last updated 12 January 2025, gpu partition: maximum run time 48 hours, maximum concurrent GPUs 36, maximum concurrent jobs running 36, maximum concurrent jobs queued 100 (https://www.carc.usc.edu/user-guides/hpc-systems/using-our-hpc-systems/running-jobs). The same page charges 4 SU per P100-minute, 1 SU per CPU-minute, and 1 SU per 4 GB-minute, and it charges reserved resources. This job requests 1 P100, 8 CPUs, and 32 GB, which is 4 + 8 + 8 = 20 SU per minute. The page’s example is a job “used for 1 hour,” so the elapsed-time projection assumes the clock stops when the job stops. The limit projection assumes every job consumes the full 08:05:00. The account balance was not read.

**Projected GPU-hours.** Formula: `n_runs × 11637.8397564888 / 3600`. “One arm” is n runs. “Four + det” is `4n + 4`. “Five + det” is `5n + 4`, which is the registered design. Every Monte Carlo size is listed.

| n | One arm | Four arms + 4 reruns | Five arms + 4 reruns |
|---:|---:|---:|---:|
| 8 | 25.861866125530668 | 116.378397564888 | 142.24026369041866 |
| 10 | 32.327332656913335 | 142.24026369041866 | 174.567596347332 |
| 12 | 38.792799188296 | 168.10212981594933 | 206.89492900424534 |
| 14 | 45.25826571967867 | 193.96399594148 | 239.22226166115865 |
| 16 | 51.723732251061335 | 219.82586206701066 | 271.549594318072 |
| 18 | 58.189198782444 | 245.68772819254133 | 303.87692697498534 |
| 20 | 64.65466531382667 | 271.549594318072 | 336.20425963189865 |
| 22 | 71.12013184520933 | 297.41146044360266 | 368.531592288812 |
| 24 | 77.585598376592 | 323.27332656913336 | 400.85892494572533 |
| 30 | 96.98199797074 | 400.85892494572533 | 497.84092291646533 |
| 32 | 103.44746450212267 | 426.720791071256 | 530.1682555733787 |
| 34 | 109.91293103350533 | 452.58265719678667 | 562.495588230292 |
| 36 | 116.378397564888 | 478.4445233223173 | 594.8229208872053 |
| 40 | 129.30933062765334 | 530.1682555733787 | 659.477586201032 |
| 44 | 142.24026369041866 | 581.89198782444 | 724.1322515148587 |
| 48 | 155.171196753184 | 633.6157200755014 | 788.7869168286853 |

At n = 36 the registered design is 184 runs: `5 × 36 + 4`. GPU-hours at the measured median: 594.8229208872053. GPU-hours if every job runs to the limit: `184 × 29100 / 3600` = 1487.3333333333333. Elapsed-time SU: `184 × 20 × (11637.8397564888 / 60)` = 713787.5050646464. Limit SU: `184 × 20 × 485` = 1784800.

**Waves.** 184 jobs do not fit in one queue of 100. Each arm’s array is split in half. Wave 1 submits array tasks 0–17 of A, B, C, C', and E, in that order, and then the determinism array (4 tasks). That is `5 × 18 + 4` = 94 jobs. Wave 2 submits array tasks 18–35 of the same five arms, in the same order. That is 90 jobs. Wave 2 is submitted only when the gpu queue has room for 90 more jobs of this user. It is not submitted one arm at a time, and it is not held until wave 1 has finished running. Both waves contain every arm, so no arm is the only arm running in a later window. The 36-GPU running cap means the tasks still start as slots free. The wave rule blocks a submission gap between arms. It does not put 184 jobs on the machine at once.

**Empty-check.** Before the first `sbatch`, list the Hydra directories for seeds 21204–21383 and for the four determinism seeds’ phase-2 tag. The listing must be empty. A hit is a collision. Submission stops.

---

## 8. Kill rules and ship controls

Reproduction is compared on the runs where the fraction is defined. The arm mean is the mean of those defined fractions.

- If the mean fraction on B is not strictly less than the mean fraction on A, or if either arm has fewer than 10 runs with a defined fraction, the mechanism comparison is uninformative. The return tests are still reported. They are not interpreted as evidence that RIME worked by editing flipped labels.
- If any stored pair on arm C, training or held-out, has a finite unequal segment-reward pair whose stored label disagrees with the rational label, the oracle filter did not remove the flipped labels. H_C and H_D do not pass. The return numbers are still reported and are labeled ship-control failure.
- If `mean(C) < mean(A)`, or `CVaR20(C) < CVaR20(A)`, report harm. The same sentence is reported for B versus A, for C' versus A, and for E versus A. Harm does not require a significant test in the harmful direction.
- If H_C passes and H_D does not, the return result is reported as a removal result whose share of that gain was not shown to be positive for RIME.
- If the determinism check diverges, say so in the determinism slot. Do not drop an arm because of it.

**Ship controls.**

- `rime=false` stays byte-identical to PEBBLE under `tools/rime_false_differential.py --short`. A failure voids arm A as a PEBBLE control until a dated amendment says otherwise.
- `oracle_filter=false` stays byte-identical to the pre-flag commit under the short differential in §2. A failure voids arm C’s claim to be the same code plus a discard.
- `oracle_filter=true` stores only rational labels on the pairs it keeps, under the unit test in §2. The Stage A buffer check is the production instance of that control.
- `SHIPPED_COMMIT` is present in the archive that is shipped, and a phase-2 `versions.json` with a null `git_hash` is a provenance failure. It does not by itself void a return test. It is reported in the results file.

---

## 9. What a pass is

H_C passes only if both primary tests reject in the favorable direction and the ship controls on `rime=false`, `oracle_filter=false`, and the arm C buffer hold. A pass with an uninformative reproduction comparison is a removal result whose RIME mechanism was not shown. Harm is reported whenever §8 says so, including on a pass.

H_D passes only under its own rule in §4.3. It does not gate H_C. A pass of H_D calls C an oracle reference. It does not call C a ceiling.

H_E passes only under its own rule in §4.3. It does not gate H_C. A pass is a matched-accuracy return difference on this Walker PEBBLE protocol. It is not a claim that noise geometry has a single established harm ordering, and it is not the R³M experiment.

E2 is not a pass rule.

None of these passes is a claim about a human teacher, another environment, or `feed_type=1`.

The sentence that keeps a pass reachable: a pre-declared or incompleteness-driven power shortfall changes only the reading of a non-rejection, and it never converts a favorable rejection into a non-pass.

---

## Ready / Not evidence / To claim

1. **Ready:** the three hypotheses, the five arms and the seed blocks, the discard flag’s contract, the determinism criterion, the primary conjunction and its power at n = 36, the secondary tests, the null-reading rule, the replication and blinding clauses, the provenance contract, and the measured wall-clock projection.
2. **Not evidence yet:** any phase-2 return, E2 label, share, accuracy gap, or determinism comparison. The Plan B and Stoc numbers above are pilot inputs. The powers are design calculations.
3. **To claim a finding:** commit the flag, the provenance fix, the registry blocks, and the jobs; ship one archive that contains `SHIPPED_COMMIT`; pass the empty-check; submit the two waves from that commit; then Stage A, then both Stage B implementations, and apply the pass rules above without adding a bar that a rejection cannot clear.
