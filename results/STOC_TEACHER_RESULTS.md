# F-STOC results

**Verdict: FAIL.**

Prediction, amendment: `rate(A80) > rate(M)`. The point estimate is 0.0 versus 0.3. One-sided Fisher p is 1.0. The verdict is FAIL.

Amendment, where it replaces the parent: "Primary contrast: collapse rate(A80) vs rate(M), n=10 each." Parent pass rule, with that substitution: "Primary PASS: p̂_S > p̂_M and one-sided Fisher p < 0.05. Primary FAIL: p̂_S ≤ p̂_M, or one-sided p ≥ 0.05." Amendment: "PASS / FAIL: as parent (point estimate A80 > M and one-sided Fisher p < 0.05 → PASS; else FAIL; underpowered null stated honestly)."

The parent primary arm was fixed-β Stoc (`S_match`, seeds 21061–21070). The amendment reassigns those seeds to A80 and moves fixed β=0.25 to seeds 21071–21080 as a secondary arm. The amendment governs.

Accuracy check: the gap is ≤ 0.02, so the amendment says to treat accuracy as matched for the primary claim. Gap (final logged cum, unweighted arm means) = 0.009200000000000097. The primary verdict is still FAIL. Matching accuracy does not reverse the collapse contrast.

## Integrity

Governing sentence, parent: "All arms: Walker-walk PEBBLE, `max_feedback=1000`, `num_train_steps=500000`, `dump_nullspace=true`, `deterministic=true`." Amendment adds `log_teacher_acc=true` and the revised teacher modes.

Runs found: 30. Seed block complete: True. Checkpoint `reward_model_500000_{0,1,2}.pt` present for every run: True.

The loop in `BPref/train_PEBBLE.py` is `while self.step < self.cfg.num_train_steps`, and the reward model is saved at `self.step` after the loop. A file named `reward_model_500000_0.pt` is the record that the counter reached 500000. Every `train.csv` has 498 rows, minimum `step` 2000.0, maximum `step` 499000.0, and a constant step delta of 1000.0. There is no logged episode at step 1000 or at step 500000. The roll-20 window at steps ≥ 150000 is twenty rows of that series; the missing step-1000 row is not inside those windows.

Per-run Hydra `config.yaml` is not in the copied tree (`.hydra/` absent). `versions.json` records `seed`, `deterministic_cfg`, and `cubLAS_workspace`. It does not record `teacher_mode`, `teacher_beta`, `teacher_eps_mistake`, or `target_acc`. β and ε below are parsed from the Hydra run directory, which `BPref/config/train_PEBBLE.yaml` builds as `teacher_b${teacher_beta}_g${teacher_gamma}_m${teacher_eps_mistake}_s${teacher_eps_skip}_e${teacher_eps_equal}`. `teacher_mode` and `target_acc` are not in that path. The experiment directory name is the `experiment=` override. For A80 that name contains `btmatched_acc0.8`. Runtime corroboration is `teacher_beta_t` in `reward_update_metrics.csv`: Mistake leaves it unset (NaN; the default branch does not assign it), fixed Stoc sets it to `teacher_beta`, and `bt_matched` sets the bisected β_t.

| Seed | Arm | Path β | Path ε | versions seed | max train step | n episodes | 500k checkpoint | deviations |
|---:|---|---:|---:|---:|---:|---:|---|---|
| 21051 | M | -1.0 | 0.2 | 21051 | 499000.0 | 498 | true | 6 |
| 21052 | M | -1.0 | 0.2 | 21052 | 499000.0 | 498 | true | 6 |
| 21053 | M | -1.0 | 0.2 | 21053 | 499000.0 | 498 | true | 6 |
| 21054 | M | -1.0 | 0.2 | 21054 | 499000.0 | 498 | true | 6 |
| 21055 | M | -1.0 | 0.2 | 21055 | 499000.0 | 498 | true | 6 |
| 21056 | M | -1.0 | 0.2 | 21056 | 499000.0 | 498 | true | 6 |
| 21057 | M | -1.0 | 0.2 | 21057 | 499000.0 | 498 | true | 6 |
| 21058 | M | -1.0 | 0.2 | 21058 | 499000.0 | 498 | true | 6 |
| 21059 | M | -1.0 | 0.2 | 21059 | 499000.0 | 498 | true | 6 |
| 21060 | M | -1.0 | 0.2 | 21060 | 499000.0 | 498 | true | 6 |
| 21061 | A80 | -1.0 | 0.0 | 21061 | 499000.0 | 498 | true | 6 |
| 21062 | A80 | -1.0 | 0.0 | 21062 | 499000.0 | 498 | true | 6 |
| 21063 | A80 | -1.0 | 0.0 | 21063 | 499000.0 | 498 | true | 6 |
| 21064 | A80 | -1.0 | 0.0 | 21064 | 499000.0 | 498 | true | 6 |
| 21065 | A80 | -1.0 | 0.0 | 21065 | 499000.0 | 498 | true | 6 |
| 21066 | A80 | -1.0 | 0.0 | 21066 | 499000.0 | 498 | true | 6 |
| 21067 | A80 | -1.0 | 0.0 | 21067 | 499000.0 | 498 | true | 6 |
| 21068 | A80 | -1.0 | 0.0 | 21068 | 499000.0 | 498 | true | 6 |
| 21069 | A80 | -1.0 | 0.0 | 21069 | 499000.0 | 498 | true | 6 |
| 21070 | A80 | -1.0 | 0.0 | 21070 | 499000.0 | 498 | true | 6 |
| 21071 | S_match | 0.25 | 0.0 | 21071 | 499000.0 | 498 | true | 6 |
| 21072 | S_match | 0.25 | 0.0 | 21072 | 499000.0 | 498 | true | 6 |
| 21073 | S_match | 0.25 | 0.0 | 21073 | 499000.0 | 498 | true | 6 |
| 21074 | S_match | 0.25 | 0.0 | 21074 | 499000.0 | 498 | true | 6 |
| 21075 | S_match | 0.25 | 0.0 | 21075 | 499000.0 | 498 | true | 6 |
| 21076 | S_match | 0.25 | 0.0 | 21076 | 499000.0 | 498 | true | 6 |
| 21077 | S_match | 0.25 | 0.0 | 21077 | 499000.0 | 498 | true | 6 |
| 21078 | S_match | 0.25 | 0.0 | 21078 | 499000.0 | 498 | true | 6 |
| 21079 | S_match | 0.25 | 0.0 | 21079 | 499000.0 | 498 | true | 6 |
| 21080 | S_match | 0.25 | 0.0 | 21080 | 499000.0 | 498 | true | 6 |

Deviation strings. The same six strings are on all 30 runs. No seed has an additional deviation.

- per-run .hydra/config.yaml absent
- versions.json git_hash is null
- versions.json has no teacher_mode
- versions.json has no teacher_beta
- versions.json has no teacher_eps_mistake
- versions.json has no target_acc

Directories in the three schedule roots whose names are not these 30 Stoc runs were not opened. Count of such directory names: 26.

Train-csv source for every run: ['train.csv:true_episode_reward']. Step deltas (unique across runs): [1000.0].

## Accuracy check

Amendment: "If |teacher_acc_cum(M) − teacher_acc_cum(A80)| > 0.02 at end of labeling (or final logged cum), the primary comparison is reported as “accuracy not matched” with the observed gap." "If the gap is ≤ 0.02, treat accuracy as matched for the primary claim."

The arm number is not defined as a single formula. Two summaries are computed from `reward_update_metrics.csv` column `teacher_acc_cum`: the unweighted mean of the per-run values, and the nontie-weighted mean using `sum(teacher_n_batch - teacher_ties)` as the weight. End of labeling is the first row whose `total_feedback` equals that column's maximum. Final logged cum is the last finite `teacher_acc_cum`. The comparison is labeled "accuracy not matched" if any of those four gaps is greater than 0.02, or if a gap cannot be computed. That is the reading on which a structure-only claim is harder. The threshold itself is the amendment's: greater than 0.02, so a gap of 0.02 exactly would be matched.

Label: treat accuracy as matched. All four gaps are ≤ 0.02, so the amendment's "accuracy not matched" sentence does not fire.

| Arm | Final cum mean | End-of-labeling cum mean | Nontie-weighted final |
|---|---:|---:|---:|
| M | 0.79 | 0.79 | 0.79 |
| A80 | 0.7992000000000001 | 0.7992000000000001 | 0.7992 |
| S_match | 0.7696 | 0.7696 | 0.7696 |

Gap final unweighted |M − A80| = 0.009200000000000097. Gap end-of-labeling unweighted = 0.009200000000000097. Gap final weighted = 0.009199999999999986. Gap end weighted = 0.009199999999999986.

| Seed | Arm | Final cum | End-of-labeling cum | End step | Feedback at end | β_t finite | β_t unique | β_t min | β_t max |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 21051 | M | 0.774 | 0.774 | 190000.0 | 1000.0 | 0 | null | null | null |
| 21052 | M | 0.814 | 0.814 | 190000.0 | 1000.0 | 0 | null | null | null |
| 21053 | M | 0.787 | 0.787 | 190000.0 | 1000.0 | 0 | null | null | null |
| 21054 | M | 0.795 | 0.795 | 190000.0 | 1000.0 | 0 | null | null | null |
| 21055 | M | 0.795 | 0.795 | 190000.0 | 1000.0 | 0 | null | null | null |
| 21056 | M | 0.803 | 0.803 | 190000.0 | 1000.0 | 0 | null | null | null |
| 21057 | M | 0.786 | 0.786 | 190000.0 | 1000.0 | 0 | null | null | null |
| 21058 | M | 0.791 | 0.791 | 190000.0 | 1000.0 | 0 | null | null | null |
| 21059 | M | 0.779 | 0.779 | 190000.0 | 1000.0 | 0 | null | null | null |
| 21060 | M | 0.776 | 0.776 | 190000.0 | 1000.0 | 0 | null | null | null |
| 21061 | A80 | 0.792 | 0.792 | 190000.0 | 1000.0 | 10 | 10 | 0.147053433364243 | 0.673155795033684 |
| 21062 | A80 | 0.811 | 0.811 | 190000.0 | 1000.0 | 10 | 10 | 0.142125771127484 | 0.7345927519786435 |
| 21063 | A80 | 0.8 | 0.8 | 190000.0 | 1000.0 | 10 | 10 | 0.1260369878773124 | 1.779516224270898 |
| 21064 | A80 | 0.788 | 0.788 | 190000.0 | 1000.0 | 10 | 10 | 0.1501956083011201 | 0.8792512389224765 |
| 21065 | A80 | 0.809 | 0.809 | 190000.0 | 1000.0 | 10 | 10 | 0.1415954091148783 | 0.7188553787154137 |
| 21066 | A80 | 0.791 | 0.791 | 190000.0 | 1000.0 | 10 | 10 | 0.1676404044401866 | 0.3829602116431612 |
| 21067 | A80 | 0.791 | 0.791 | 190000.0 | 1000.0 | 10 | 10 | 0.1538580202258653 | 0.9026581341176788 |
| 21068 | A80 | 0.801 | 0.801 | 190000.0 | 1000.0 | 10 | 10 | 0.1636147638875512 | 0.5633024350341975 |
| 21069 | A80 | 0.801 | 0.801 | 190000.0 | 1000.0 | 10 | 10 | 0.1286377195145933 | 1.2488002360422716 |
| 21070 | A80 | 0.808 | 0.808 | 190000.0 | 1000.0 | 10 | 10 | 0.1216577616839519 | 0.7314104850590377 |
| 21071 | S_match | 0.78 | 0.78 | 190000.0 | 1000.0 | 10 | 1 | 0.25 | 0.25 |
| 21072 | S_match | 0.796 | 0.796 | 190000.0 | 1000.0 | 10 | 1 | 0.25 | 0.25 |
| 21073 | S_match | 0.804 | 0.804 | 190000.0 | 1000.0 | 10 | 1 | 0.25 | 0.25 |
| 21074 | S_match | 0.749 | 0.749 | 190000.0 | 1000.0 | 10 | 1 | 0.25 | 0.25 |
| 21075 | S_match | 0.759 | 0.759 | 190000.0 | 1000.0 | 10 | 1 | 0.25 | 0.25 |
| 21076 | S_match | 0.759 | 0.759 | 190000.0 | 1000.0 | 10 | 1 | 0.25 | 0.25 |
| 21077 | S_match | 0.766 | 0.766 | 190000.0 | 1000.0 | 10 | 1 | 0.25 | 0.25 |
| 21078 | S_match | 0.744 | 0.744 | 190000.0 | 1000.0 | 10 | 1 | 0.25 | 0.25 |
| 21079 | S_match | 0.741 | 0.741 | 190000.0 | 1000.0 | 10 | 1 | 0.25 | 0.25 |
| 21080 | S_match | 0.798 | 0.798 | 190000.0 | 1000.0 | 10 | 1 | 0.25 | 0.25 |

β_t corroboration flags: ['M beta_t all non-finite; A80 beta_t finite and not constant; S_match beta_t identically 0.25'].

Figure: `results/figures/stoc_teacher_accuracy.png`. The thick line is the unweighted mean of `teacher_acc_cum` on a shared step grid. No step was interpolated.

## Primary

Collapse rule, parent and amendment (same sentence): "Failure = first env step ≥ 150000 where the rolling mean over the last 20 training episodes of true episode return (train.csv true_episode_reward; fallback causal_window.csv true_return) is < 100." A seed is a failure if that event occurs within the 500k run; else success.

Before any run file was read, the same function was applied to constructed series. Planted true return 40 at steps 10000, 20000, …, 500000 fires at step 200000.0. Constant true return 250 stays silent (collapse step null). Lows only before step 150000 stay silent (null). Lows only after step 260000 fire the full-run rule at 410000.0 and do not fire the Stage B E1 truncation at 260000 (null). The endpoint is the full-run rule. E2 is not substituted.

Rows are sorted by `step` before the rolling mean. File order disagreed with step order on 0 runs.

| Arm | Collapses | n | Rate | Wilson lo | Wilson hi |
|---|---:|---:|---:|---:|---:|
| M | 3 | 10 | 0.3 | 0.10779126740630099 | 0.6032218525388546 |
| A80 | 0 | 10 | 0.0 | 0.0 | 0.2775327998628892 |
| S_match | 0 | 10 | 0.0 | 0.0 | 0.2775327998628892 |

2×2 table, rows (A80, M), columns (collapse, not collapse): [[0, 10], [3, 7]].

Difference p̂_A80 − p̂_M = -0.3. Newcombe method-10 95% interval [-0.6032218525388546, 0.03759243457905065]. Parent: "Difference p̂_S − p̂_M with Wilson or Newcombe CI (report both point and CI)." The interval reported is Newcombe 1998 method 10, which is built from the two Wilson intervals. The pass rule does not use this interval.

One-sided Fisher (alternative: A80 odds of collapse greater than M) p = 1.0, odds ratio 0.0. Two-sided p = 0.21052631578947367, odds ratio 0.0. Both calls go through `nsd.stats.fisher_exact`.

Point estimate higher: False. Underpowered-null flag (higher point estimate and one-sided p ≥ 0.05): False. Parent: "Underpowered null (small n): state underpowered; do not flip claim." This FAIL is not that case. The A80 rate is lower than the Mistake rate, so the prediction fails on the point estimate. Seed 21059 meets the roll-20 rule at step 211000.0 and does not meet E2: its last-twenty mean is 503.85665906039503. The primary counts the roll-20 event. E2 is report-only. All three roll-20 events (21053 at 345000.0, 21055 at 316000.0, 21059 at 211000.0) are at or after the end-of-labeling step 190000.0.

| Seed | Arm | Collapse step | E2 | Last-twenty mean | Final episode return |
|---:|---|---:|---|---:|---:|
| 21051 | M | null | false | 573.6909222713606 | 698.1927975848552 |
| 21052 | M | null | false | 442.2004595642631 | 494.5911738938306 |
| 21053 | M | 345000.0 | true | 92.72793031150107 | 90.57766965474164 |
| 21054 | M | null | false | 413.99510212822736 | 448.6615956704543 |
| 21055 | M | 316000.0 | true | 62.94848114355911 | 61.39866565495433 |
| 21056 | M | null | false | 548.1052618977964 | 585.5877440560606 |
| 21057 | M | null | false | 552.2090549895927 | 559.5965155405555 |
| 21058 | M | null | false | 873.6438663477636 | 916.2343125996168 |
| 21059 | M | 211000.0 | false | 503.85665906039503 | 484.96054582057815 |
| 21060 | M | null | false | 352.36379262566084 | 386.0157416833918 |
| 21061 | A80 | null | false | 852.8031392273442 | 877.6745861138653 |
| 21062 | A80 | null | false | 866.9439233443447 | 868.7854021246864 |
| 21063 | A80 | null | false | 753.9096085475016 | 748.3003330263966 |
| 21064 | A80 | null | false | 949.4475107769152 | 958.5368082596964 |
| 21065 | A80 | null | false | 939.9166690330258 | 970.4030271301166 |
| 21066 | A80 | null | false | 822.3386569601068 | 845.812306496257 |
| 21067 | A80 | null | false | 910.679751267887 | 909.284990491307 |
| 21068 | A80 | null | false | 752.7643084965009 | 750.4368078947731 |
| 21069 | A80 | null | false | 813.380035601027 | 820.4578084541484 |
| 21070 | A80 | null | false | 778.620570662901 | 774.5615945770818 |
| 21071 | S_match | null | false | 775.1374087472793 | 789.8593573386223 |
| 21072 | S_match | null | false | 927.3443093119062 | 973.8538641615318 |
| 21073 | S_match | null | false | 727.5955928134161 | 729.2491543727294 |
| 21074 | S_match | null | false | 934.0733098669574 | 964.315205051888 |
| 21075 | S_match | null | false | 508.5927354393736 | 508.3822396622948 |
| 21076 | S_match | null | false | 568.3393649786938 | 561.6761454071693 |
| 21077 | S_match | null | false | 952.2635199029395 | 989.347069178203 |
| 21078 | S_match | null | false | 525.1067718038612 | 570.683740760394 |
| 21079 | S_match | null | false | 657.5981315902916 | 691.3632187073428 |
| 21080 | S_match | null | false | 888.3653695779358 | 892.8598884476642 |

## Secondary

No PASS/FAIL is attached to this section. Amendment: "Secondary (report only)."

### Fixed β = 0.25

Amendment: "Fixed Stoc β=0.25 collapse rate vs M / A80 (structure+amount confound; not primary)." S_match collapses 0 / 10, rate 0.0, Wilson [0.0, 0.2775327998628892].

### Dose check

Amendment, which drops the parent's S_high arm: "Dropped from this batch: parent S_high (fixed β=0.5). Dose check moves to a possible later arm: bt_matched with target_acc=0.90 (new seeds; not part of this array)." The dose check is not estimated. There is no `target_acc=0.90` arm in this array. A80 versus S_match is not used as a substitute dose contrast.

### Final-return distributions

The distribution is the ten last-twenty means. Median is `numpy.quantile` at 0.5 (linear, averaging the two central order statistics at n=10). E2 is the indicator that this mean is below 100. Figure: `results/figures/stoc_teacher_final_returns.png`.

| Arm | min | q25 | median | q75 | max | E2 count |
|---|---:|---:|---:|---:|---:|---:|
| M | 62.94848114355911 | 367.7716200013025 | 473.0285593123291 | 551.1831067166436 | 873.6438663477636 | 2 |
| A80 | 752.7643084965009 | 787.3104368974325 | 837.5708980937255 | 899.7457942870014 | 949.4475107769152 | 0 |
| S_match | 508.5927354393736 | 590.6540566315932 | 751.3665007803477 | 917.5995743784135 | 952.2635199029395 | 0 |

### E2 rate

E2, as Stage B used it: "The mean true return of the last twenty training episodes of the run is below 100." Column `train.csv` `true_episode_reward`, step order.

| Arm | E2 | n | Rate | Wilson lo | Wilson hi |
|---|---:|---:|---:|---:|---:|
| M | 2 | 10 | 0.2 | 0.05668215145437519 | 0.5098375284633583 |
| A80 | 0 | 10 | 0.0 | 0.0 | 0.2775327998628892 |
| S_match | 0 | 10 | 0.0 | 0.0 | 0.2775327998628892 |

### Realized-accuracy curves

Plotted from `teacher_acc_cum` against `step` in `reward_update_metrics.csv`. See the accuracy section for the end-of-run numbers.

### Flipped-label reproduction

Computed by `nsd.memorization.analyze_checkpoint` on `checkpoints/prefbuf_190000.npz`, `archive_190000.npz`, `archive_150000.npz`, and `reward_model_190000_{0,1,2}.pt`. The fraction is the one in `results/GAUGE_MEMORIZATION_RESULTS.md`: flipped pairs whose predicted label equals the stored label, undefined below 10 flipped pairs. The Phase 1 reading that compares seeds 12348, 20011, and 20012 is not applied. Offline buffer accuracy (`nsd.memorization` realized accuracy on prefbuf `r_seg1`/`r_seg2`) is not the pre-registered check. Unweighted means of that column are 0.789125 (M), 0.7986250000000001 (A80), and 0.769 (S_match). The M−A80 gap is 0.009500000000000175. The largest absolute per-seed difference between logged `teacher_acc_cum` and this buffer accuracy is 0.011499999999999955. Neither crosses 0.02. The check above stays on `teacher_acc_cum`.

| Seed | Arm | n flipped | n reproduced | Fraction | Buffer realized accuracy |
|---:|---|---:|---:|---:|---:|
| 21051 | M | 188 | 188 | 1.0 | 0.765 |
| 21052 | M | 152 | 147 | 0.9671052631578947 | 0.81 |
| 21053 | M | 174 | 170 | 0.9770114942528736 | 0.7825 |
| 21054 | M | 160 | 155 | 0.96875 | 0.8 |
| 21055 | M | 159 | 157 | 0.9874213836477987 | 0.80125 |
| 21056 | M | 154 | 151 | 0.9805194805194806 | 0.8075 |
| 21057 | M | 176 | 169 | 0.9602272727272727 | 0.78 |
| 21058 | M | 167 | 160 | 0.9580838323353293 | 0.79125 |
| 21059 | M | 175 | 170 | 0.9714285714285714 | 0.78125 |
| 21060 | M | 182 | 182 | 1.0 | 0.7725 |
| 21061 | A80 | 162 | 155 | 0.9567901234567902 | 0.7975 |
| 21062 | A80 | 150 | 137 | 0.9133333333333333 | 0.8125 |
| 21063 | A80 | 160 | 157 | 0.98125 | 0.8 |
| 21064 | A80 | 172 | 165 | 0.9593023255813954 | 0.785 |
| 21065 | A80 | 159 | 145 | 0.9119496855345912 | 0.80125 |
| 21066 | A80 | 174 | 168 | 0.9655172413793104 | 0.7825 |
| 21067 | A80 | 165 | 157 | 0.9515151515151515 | 0.79375 |
| 21068 | A80 | 154 | 149 | 0.9675324675324676 | 0.8075 |
| 21069 | A80 | 157 | 152 | 0.9681528662420382 | 0.80375 |
| 21070 | A80 | 158 | 151 | 0.9556962025316456 | 0.8025 |
| 21071 | S_match | 180 | 170 | 0.9444444444444444 | 0.775 |
| 21072 | S_match | 159 | 150 | 0.9433962264150944 | 0.80125 |
| 21073 | S_match | 155 | 151 | 0.9741935483870968 | 0.80625 |
| 21074 | S_match | 198 | 197 | 0.9949494949494949 | 0.7525 |
| 21075 | S_match | 202 | 195 | 0.9653465346534653 | 0.7475 |
| 21076 | S_match | 198 | 192 | 0.9696969696969697 | 0.7525 |
| 21077 | S_match | 190 | 186 | 0.9789473684210527 | 0.7625 |
| 21078 | S_match | 197 | 189 | 0.9593908629441624 | 0.75375 |
| 21079 | S_match | 208 | 201 | 0.9663461538461539 | 0.74 |
| 21080 | S_match | 161 | 153 | 0.9503105590062112 | 0.79875 |

### χ from sealed Stage A

Source: `results/gauge/test1p_stage_a.json`, commit a3ee87e. Only experiments whose names start with `PEBBLE_nullspace_stoc_` are reported. Stage A stores χ_τ and χ_mag and a curve over ε multiples 0.5, 1, 2, and 4. It does not store χ against environment step. The curve below is that sealed grid, mean ± sample standard deviation across the ten seeds (`ddof=1`). Figure: `results/figures/stoc_teacher_chi_curves.png`.

χ_τ equals the primary curve at multiple 1 on every Stoc run: True. χ_mag equals the primary curve at multiple 1 on every Stoc run: True.

| Arm | mean χ_τ | sd χ_τ | mean χ_mag | sd χ_mag |
|---|---:|---:|---:|---:|
| M | 0.10473684210526316 | 0.03162277660168379 | 9.872756394648963 | 7.270197402006036 |
| A80 | 0.11947368421052632 | 0.027071033857522193 | 19.13585373912175 | 3.7392222551943095 |
| S_match | 0.12789473684210526 | 0.04541454352200172 | 16.47540595203353 | 9.526039732960246 |

| Seed | χ_τ | χ_mag | τ at 0.5 | τ at 1 | τ at 2 | τ at 4 |
|---:|---:|---:|---:|---:|---:|---:|
| 21051 | 0.1526315789473684 | 1.3243980889469054 | 0.16842105263157897 | 0.1526315789473684 | 0.15789473684210525 | 0.16842105263157897 |
| 21052 | 0.13157894736842107 | 15.731945119191082 | 0.13157894736842107 | 0.13157894736842107 | 0.1473684210526316 | 0.17894736842105263 |
| 21053 | 0.09473684210526317 | 19.501721996296396 | 0.1473684210526316 | 0.09473684210526317 | 0.1105263157894737 | 0.16842105263157897 |
| 21054 | 0.12631578947368421 | 14.6446097158353 | 0.1526315789473684 | 0.12631578947368421 | 0.13684210526315788 | 0.1894736842105263 |
| 21055 | 0.09999999999999998 | 13.945254339503544 | 0.1105263157894737 | 0.09999999999999998 | 0.12105263157894736 | 0.12105263157894736 |
| 21056 | 0.1105263157894737 | 14.090424338530676 | 0.1105263157894737 | 0.1105263157894737 | 0.09999999999999998 | 0.12631578947368421 |
| 21057 | 0.06842105263157894 | 14.025666797523826 | 0.05263157894736842 | 0.06842105263157894 | 0.08421052631578946 | 0.10526315789473684 |
| 21058 | 0.11578947368421055 | 1.9116315605401848 | 0.14210526315789473 | 0.11578947368421055 | 0.13684210526315788 | 0.11578947368421055 |
| 21059 | 0.10526315789473684 | 3.6053490928288117 | 0.09473684210526317 | 0.10526315789473684 | 0.10526315789473684 | 0.12105263157894736 |
| 21060 | 0.04210526315789476 | -0.05343710270710389 | 0.04210526315789476 | 0.04210526315789476 | 0.04210526315789476 | 0.07894736842105265 |
| 21061 | 0.12631578947368421 | 15.490158979863697 | 0.12105263157894736 | 0.12631578947368421 | 0.1526315789473684 | 0.20526315789473687 |
| 21062 | 0.13157894736842107 | 19.177983380531288 | 0.14210526315789473 | 0.13157894736842107 | 0.1631578947368421 | 0.23157894736842105 |
| 21063 | 0.12105263157894736 | 19.870818127422005 | 0.12105263157894736 | 0.12105263157894736 | 0.1105263157894737 | 0.12631578947368421 |
| 21064 | 0.16842105263157897 | 21.878599884455028 | 0.17368421052631577 | 0.16842105263157897 | 0.17894736842105263 | 0.2578947368421053 |
| 21065 | 0.14210526315789473 | 10.432828081169367 | 0.12631578947368421 | 0.14210526315789473 | 0.1526315789473684 | 0.16842105263157897 |
| 21066 | 0.12631578947368421 | 20.945932718171676 | 0.09473684210526317 | 0.12631578947368421 | 0.13157894736842107 | 0.1631578947368421 |
| 21067 | 0.09999999999999998 | 19.89913556612302 | 0.09999999999999998 | 0.09999999999999998 | 0.12105263157894736 | 0.1473684210526316 |
| 21068 | 0.09999999999999998 | 23.986131991357503 | 0.09473684210526317 | 0.09999999999999998 | 0.08421052631578946 | 0.07894736842105265 |
| 21069 | 0.1105263157894737 | 19.41059453945428 | 0.10526315789473684 | 0.1105263157894737 | 0.11578947368421055 | 0.1526315789473684 |
| 21070 | 0.06842105263157894 | 20.26635412266963 | 0.08947368421052632 | 0.06842105263157894 | 0.06842105263157894 | 0.1631578947368421 |
| 21071 | 0.08421052631578946 | 27.93337007918663 | 0.07894736842105265 | 0.08421052631578946 | 0.06315789473684208 | 0.08421052631578946 |
| 21072 | 0.08947368421052632 | 15.650480764408082 | 0.1105263157894737 | 0.08947368421052632 | 0.09473684210526317 | 0.13157894736842107 |
| 21073 | 0.1473684210526316 | 16.053660965629728 | 0.13157894736842107 | 0.1473684210526316 | 0.1526315789473684 | 0.1842105263157895 |
| 21074 | 0.05263157894736842 | 36.24276416677601 | 0.06315789473684208 | 0.05263157894736842 | 0.06842105263157894 | 0.08947368421052632 |
| 21075 | 0.09473684210526317 | 11.029373380745701 | 0.08947368421052632 | 0.09473684210526317 | 0.06842105263157894 | 0.10526315789473684 |
| 21076 | 0.17894736842105263 | 10.242947877216984 | 0.1894736842105263 | 0.17894736842105263 | 0.1894736842105263 | 0.1894736842105263 |
| 21077 | 0.13684210526315788 | 3.081868305718647 | 0.13684210526315788 | 0.13684210526315788 | 0.14210526315789473 | 0.1526315789473684 |
| 21078 | 0.17368421052631577 | 15.885406797185905 | 0.16842105263157897 | 0.17368421052631577 | 0.2 | 0.2263157894736842 |
| 21079 | 0.1842105263157895 | 18.57518912967869 | 0.17368421052631577 | 0.1842105263157895 | 0.16842105263157897 | 0.2368421052631579 |
| 21080 | 0.13684210526315788 | 10.058998053788951 | 0.11578947368421055 | 0.13684210526315788 | 0.13684210526315788 | 0.1631578947368421 |

### κ trajectories

Parent: "κ trajectories per arm (`dump_nullspace=true`): mean ± seed band of `kappa_mean` vs step; no claim that κ separates teachers." `kappa_mean` is not a column of train.csv, causal_window.csv, or reward_update_metrics.csv ({'train_has_kappa_mean': False, 'causal_has_kappa_mean': False, 'reward_has_kappa_mean': False}). Archives are on disk. This analysis does not fit a new κ series.

### Collapse timing relative to the last feedback step

Not a pass rule. For each collapsed seed, the collapse step is compared with the end-of-labeling step defined above (first row at maximum `total_feedback`). Collapsed seeds: [{'seed': 21053, 'arm': 'M', 'collapse_step': 345000.0, 'end_labeling_step': 190000.0, 'at_or_after_end_of_labeling': True}, {'seed': 21055, 'arm': 'M', 'collapse_step': 316000.0, 'end_labeling_step': 190000.0, 'at_or_after_end_of_labeling': True}, {'seed': 21059, 'arm': 'M', 'collapse_step': 211000.0, 'end_labeling_step': 190000.0, 'at_or_after_end_of_labeling': True}].

### Pooled Mistake ∪ S1

Amendment: "Optional pooled M ∪ base-rate S1 — secondary only (different seeds; parent note stands)." This comparison is not run. S1 is still blind. No base-rate file was opened.

## Disclosure

Gauge Test 1P Stage B (commit c25f5d3, `results/GAUGE_TEST1P_RESULTS.md` and `results/gauge/test1p_stage_b_scores.json`) already opened `train.csv` for all three Stoc pools and reported E2 and some E1 values. The F-STOC rules were locked on 2026-09-28, before that: prereg `835d62f` and amendment `d539557`. F-STOC's rules, arms, endpoint, and test were fixed before any Stoc outcome was opened, and nothing in Stage B was used to choose the arms, the endpoint, the accuracy tolerance, or the test.

## Stage B consistency

Quantities Stage B also reported, recomputed here and compared with exact equality (`==`) to `results/gauge/test1p_stage_b_scores.json` events for experiments starting with `PEBBLE_nullspace_stoc_`: E2 per run, and the last-twenty mean.

Runs compared: 30. E2 mismatches: 0. Last-twenty mismatches: 0. Agreement: True.

No mismatch.

## Replication

A second implementation recomputed integrity, the accuracy gaps, the collapse labels, and the Fisher test from the preregistration, the amendment, and the raw Stoc files. It did not import `results/stoc_teacher_analyze.py` for those numbers. Launch instruction and the file-access log are in `results/review/STOC_TEACHER_REPLICA_PROVENANCE.md`.

Clauses compared, exact equality. Collapse steps: 21053 at 345000.0, 21055 at 316000.0, 21059 at 211000.0, and no other seed. Counts: M 3/10, A80 0/10, S_match 0/10. Table [[0, 10], [3, 7]]. One-sided p 1.0. Two-sided p 0.21052631578947367. Odds ratio 0.0. Verdict FAIL. Wilson intervals for M, A80, and S_match match the table above. The four accuracy gaps match, including 0.009200000000000097 (unweighted) and 0.009199999999999986 (weighted). Per-run final and end-of-labeling `teacher_acc_cum` match. Both readings treat the gap as ≤ 0.02. No clause-level numeric disagreement.

The replica's file-access log is not a clean allowlist. After the statistics, the log includes `results/stoc_teacher_analyze.py`, `results/STOC_TEACHER_RESULTS.md`, `results/stoc_teacher_measured.json`, `results/gauge/score_test1p_stage_b.py`, and `results/GAUGE_TEST1P_RESULTS.md`. The replica's note says those paths were hit by a workspace search and that no number was copied from them. That note is recorded. It is not treated as a proof that the reads did not happen. The numeric clauses still agree; the blind-replication condition does not.

A later replica, [F-STOC sandbox replica](bb7c33b4-071d-4aca-b4f2-2c66ea347a5b), was launched with working directory `/private/tmp/fstoc-replica-sandbox-3b7d4ce`. `tools/replica_sandbox.py` built that directory from the preregistration, the amendment, the thirty runs' `versions.json`, `train.csv`, and `reward_update_metrics.csv`, and name-only directory listings. The manifest has 152 files (92 copies, 60 name listings) and is `results/review/stoc_teacher_replica_sandbox_manifest.json`. The returned object was committed as `results/review/stoc_teacher_replica_rerun.json` in `2bdf913` before the comparison in this paragraph. The raw message repeated the key `failure_step` with value null twice on seed 21064. The committed file keeps one key. The values are the returned values.

Compared with `results/stoc_teacher_measured.json` after that commit. No numeric clause disagreed. Collapse steps, counts, the table, one-sided p 1.0, two-sided p 0.21052631578947367, odds ratio 0.0, verdict FAIL, the three Wilson intervals, the four accuracy gaps, and per-run final and end-of-labeling `teacher_acc_cum` match. The label strings are `matched` and `accuracy matched`.

The returned `file_access` has 134 paths. Twenty-one are outside the sandbox: a listing of `/Users/joshuaterranova/Desktop/Coding Projects/LiraLab`, which is a different tree from this repository, and two agent-tools captures. The replica's deviation note says those paths were not read. That note is recorded and is not treated as proof. This repository's analysis script, results file, measured JSON, and Stage B files are not in this log. The log lists `versions.json` for seed 21051 only, while the integrity object claims the versions seed matches the directory on every seed. That claim is not resolved by picking one. The working directory was left. The blind-replication condition does not hold for this rerun. The first breach in the previous paragraph is unchanged.

## Limitations

One task (Walker-walk), one algorithm (PEBBLE / SAC), scripted teachers, n = 10 per arm. The primary verdict is about this contrast only. It is not a held-out Fork A result and not a Phase 1 κ result. Ground-truth environment reward is used for the collapse label and for the teacher's rational label. The learner trains on the learned reward.

Exact power of the pre-registered test. Reject iff k_A80 > k_M and scipy.stats.fisher_exact alternative=greater p < 0.05. Power = sum over that (k_A80, k_M) of Bin(k_A80; 10, p_A80) Bin(k_M; 10, p_M), independent arms, exact rational arithmetic. Independent Binomial(n=10) collapses. No accuracy-mismatch penalty. The point-estimate clause is k_A80 > k_M because both arms have n=10. Rejecting tables: 23. Smallest collapse-count gap inside that set: 4.

| p_A80 | p_M | Power (exact fraction) | Power (float) |
|---|---|---|---:|
| 1/1 | 0/1 | 1/1 | 1.0 |
| 4/5 | 1/5 | 76807973896192/95367431640625 | 0.8053899803617343 |
| 3/5 | 1/5 | 40516140446208/95367431640625 | 0.42484252484523 |
| 1/2 | 1/10 | 603318966057/1280000000000 | 0.47134294223203127 |
| 2/5 | 1/10 | 888434351085969/3051757812500000 | 0.29112216816385034 |
| 1/5 | 1/5 | 1427230024192/95367431640625 | 0.014965591498471506 |
| 1/2 | 1/2 | 2765/131072 | 0.02109527587890625 |
| 1/10 | 1/10 | 56501392351289949/12500000000000000000 | 0.004520111388103196 |

These powers are PROJECTED from that formula, not measured frequencies. Equal rates are the exact size of the test at that rate. A count gap below the minimum in the rejecting set cannot reach p < 0.05, whatever the true rates are. The parent says an underpowered null is stated and is not flipped into a PASS.

Per-run `config.yaml` was not copied, so `teacher_mode` and `target_acc` are not confirmed from a config file sitting next to the run. The accuracy check uses the logged cumulative accuracy the amendment named.

Numbers in this file are written by `results/stoc_teacher_analyze.py` from `results/stoc_teacher_measured.json`.
