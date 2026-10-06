# Test 1P results

**Verdict: FAIL.** The same label is reportable. Both sealed sets agree on every clause of `results/GAUGE_TEST1P_REPLICATION_RULE_2026-10-01.md`. The label is not `implementation-sensitive`.

The pass rule in `results/GAUGE_TEST1P_PREREG.md` says: "PASS only if at least one co-primary passes and the three controls below all hold. FAIL otherwise." A co-primary passes if "its AUROC is at least 0.75 and its adjusted p is at most 0.05." E2 on seeds 21051–21060 has 2 positives and 8 negatives, so the ten-run test is not UNDERPOWERED. Neither co-primary passes on either set. The planted control does not hold on either set. The oracle control does not hold on either set. The random-member control holds on every run in both sets.

The special FAIL sentence does not apply. It is reserved for the case "If at least one co-primary passes and the only failed control is the oracle control," and the sentence would then be "χ measures noise-independent structure, not the failure." No co-primary passes, and the planted control fails as well as the oracle control.

S1 is not used. Amendment 5 says the base-rate pool "is used only if the primary ten-run Mistake verdict is UNDERPOWERED," and "The expansion cannot turn a non-UNDERPOWERED ten-run PASS or FAIL into a different verdict." This verdict is FAIL. S1 was not opened.

## Numbers behind each clause

Primary endpoint: E2 on `PEBBLE_nullspace_stoc_mistake_m0.2_fb1000`, seeds 21051–21060. Co-primaries are χ_τ and χ_mag at the primary gauge and 1×ε. AUROC is `nsd.stats.auroc`. The p-value enumerates all \(\binom{10}{2} = 45\) assignments. Holm uses adj_(1) = min(1, 2 p_(1)) and adj_(2) = min(1, max(adj_(1), p_(2))), with p_(1) ≤ p_(2).

| Clause | Stage A (`a3ee87e`) | Replica |
|---|---|---|
| χ_τ passes | no. AUROC 0.25, p = 39/45 = 0.8666666666666667, adjusted p = 0.8666666666666667 | no. AUROC 0.3125, p = 36/45 = 0.8, adjusted p = 0.8 |
| χ_mag passes | no. AUROC 0.75, p = 9/45 = 0.2, adjusted p = 0.4 | no. AUROC 0.9375, p = 2/45 = 0.044444444444444446, adjusted p = 0.08888888888888889 |
| Random member | holds (42/42) | holds (42/42) |
| Planted | does not hold | does not hold |
| Oracle | does not hold | does not hold |
| Verdict | FAIL | FAIL |

Stage A χ_mag meets the AUROC bar of 0.75 and misses the adjusted-p bar. The replica's χ_mag raw p is at most 0.05, and the Holm adjustment across the two co-primaries puts it above 0.05. χ_τ is below 0.75 on both sets. On Stage A the two E2 runs have χ_τ 0.09473684210526317 and 0.09999999999999998, while several runs that stay up have larger χ_τ, which is why that AUROC is 0.25.

Oracle, Stage A: mean χ_τ on seeds 12345, 20001, and 20002 is 0.27543859649122804, against 0.09736842105263158 on the E2-positive Mistake runs. The required strict inequality fails. Mean χ_mag is 13.263545253274373 against 16.72348816789997, and that inequality holds. Replica: mean χ_τ 0.2771929824561404 against 0.1 (fails); mean χ_mag 13.337551663305119 against 17.0823282941141 (holds). The oracle control is one control. It holds only if both co-primary inequalities hold. This reading is the one less favorable to a PASS. Both sets agree on each inequality and on the combined control.

Planted fails on χ_τ for seed 30002 in both sets. Stage A: χ_τ(bias 1) = 0.13684210526315788, which is not strictly above χ_τ(bias 0) = 0.25263157894736843. Replica: 0.1631578947368421 against 0.24736842105263157. χ_mag is strictly larger at bias 1 on all three seeds in both sets, including 30003. The rule requires both co-primaries on each of 30001, 30002, and 30003. One reversal is enough.

## Preconditions

Checked before any `train.csv` or `reward_update_metrics.csv` was opened.

`results/GAUGE_TEST1P_RESULTS.md` was absent. `tests/test_gauge_test1p_blinding.py`: 4 passed.

| File | Commit | Blob in that commit, still the blob in HEAD |
|---|---|---|
| `results/gauge/test1p_stage_a.json` | `a3ee87ed2b812253b2c47d5883946133d66f24a2` | `f7ae4fb9a9b9c6d57b30f4d02f6ea50629619fdb` |
| `results/gauge/test1p_stage_a_replica.json` | `a3ee87ed2b812253b2c47d5883946133d66f24a2` | `59fc360cd85fce0cb1f22a557b0f8657dad340f2` |
| `results/gauge/test1p_stage_a_replica_sigma.json` | `738c4c32a1e50188a47a4403d67c70565f3a08e1` | `f7f3fb9a1e0466b5cdbde770694f05d39810658b` |

The first two blobs are unchanged between `a3ee87e` and HEAD. The sigma file is not in `a3ee87e`. It is in HEAD, committed before this file existed. Stage B's parent is that HEAD, so the parent contains all three files. No χ search was rerun. Top-level Stage A `chi_tau` and `chi_mag` match `curves.primary` at 1× on all 42 runs (0 mismatches).

Complete / INCOMPLETE, both aggregates: Primary 10 / 0, Secondary 3 / 0, Report-only 20 / 0, Control 9 / 0.

## Events

The synthetic check ran before any real `train.csv`. A 50-episode series with true return 40 at steps 10000, 20000, …, 500000 fires both rules: E1 at step 200000.0, E2 true, last-twenty mean 40.0. The same steps with true return 250 stay silent: E1 null, E2 false, last-twenty mean 250.0.

E2, quoted from the preregistration: "The mean true return of the last twenty training episodes of the run is below 100." The column is `train.csv` `true_episode_reward`. It is scored on the 500000-step runs only. A run is INCOMPLETE for E2 if its maximum `step` is below 490000 or it has fewer than 20 episodes. Every 500000-step run here has maximum step 499000.0 and 498 episodes. File order and step order give the same last-twenty mean on every such run (0 disagreements).

E1, quoted: "rows of `train.csv` with `step` ≤ 260000, then `add_roll20_true` and `collapse_step_from_train`." No `causal_window.csv` was read.

Mistake seeds 21051–21060. E2 positives are 21053 and 21055. The count of E1 and not E2 is 1 (seed 21059). That count is descriptive. It is not a pass rule.

| Seed | E1 step | E2 | Last-twenty mean | Stage A χ_τ | Stage A χ_mag | Replica χ_τ | Replica χ_mag |
|---|---|---|---|---|---|---|---|
| 21051 | null | false | 573.6909222713606 | 0.1526315789473684 | 1.3243980889469054 | 0.12631578947368421 | 1.3253887749075286 |
| 21052 | null | false | 442.2004595642631 | 0.13157894736842107 | 15.731945119191082 | 0.13157894736842107 | 15.958544991512468 |
| 21053 | null | true | 92.72793031150107 | 0.09473684210526317 | 19.501721996296396 | 0.08947368421052632 | 19.330296289469498 |
| 21054 | null | false | 413.99510212822736 | 0.12631578947368421 | 14.6446097158353 | 0.12631578947368421 | 14.787748913002698 |
| 21055 | null | true | 62.94848114355911 | 0.09999999999999998 | 13.945254339503544 | 0.1105263157894737 | 14.834360298758696 |
| 21056 | null | false | 548.1052618977964 | 0.1105263157894737 | 14.090424338530676 | 0.14210526315789473 | 14.47868995520476 |
| 21057 | null | false | 552.2090549895927 | 0.06842105263157894 | 14.025666797523826 | 0.06842105263157894 | 13.96197854463324 |
| 21058 | null | false | 873.6438663477636 | 0.11578947368421055 | 1.9116315605401848 | 0.12105263157894736 | 1.8992927509135615 |
| 21059 | 211000.0 | false | 503.85665906039503 | 0.10526315789473684 | 3.6053490928288117 | 0.10526315789473684 | 3.542366406601671 |
| 21060 | null | false | 352.36379262566084 | 0.04210526315789476 | -0.05343710270710389 | 0.06315789473684208 | 4.56013432745009 |

The two runs that stay down finish at 92.72793031150107 and 62.94848114355911. The next-lowest last-twenty mean is 352.36379262566084. Seed 21059 dips at 211000 and finishes at 503.85665906039503. Its Stage A χ_mag, 3.6053490928288117, sits with the low-χ_mag runs that stay up, not with the two E2 runs. That is one seed. It is not a second endpoint.

## Controls, scored before the outcomes

Random member, quoted: "The control holds for a run iff χ_τ < 0.10 and χ_mag < 0.10 * σ(v(r̂)) on the score archive. It must hold on every run in the table." Stage A uses `sigma_ref_score`. The replica uses `sigma_v_reference` from `test1p_stage_a_replica_sigma.json`. The largest absolute gap between those two σ values is 7.603282995205518e-06. Every one of the 42 runs satisfies both inequalities in both sets. The largest Stage A ratio χ_mag / σ is 0.047890231582909254. The largest replica ratio is 0.02813142937593361. The largest random-member χ_τ is 0.05263157894736842.

Planted, quoted: "On each of seeds 30001, 30002, 30003, both χ*(bias 1) > χ*(bias 0), strict, for both co-primaries." The control does not hold, because of χ_τ on 30002, as listed above. χ_τ holds on 30001 and 30003 in both sets.

Planted seed 30003, bias 0, has χ_mag far below the other planted runs. Stage A bias-0 χ_mag is 18.94745169401942, 18.40043245456678, and 0.1372855044784309 on 30001, 30002, and 30003. Replica: 18.784466071277812, 18.225659472528008, and 0.13267803927563016. Bias-1 χ_mag on 30003 remains about 29 in both sets, so the strict χ_mag comparison on that seed still holds. This note does not drop the seed, does not change the inequality, and does not enter the verdict.

Because the planted control already failed, PASS was impossible before E2 was scored. The preregistration says PASS requires all three controls, and FAIL otherwise. The verdicts still open at that moment were FAIL, UNDERPOWERED, and INCOMPLETE. The special FAIL sentence was already unavailable, because the oracle control was not the only failed control.

## Replication

Quoted: "The Test 1P verdict is reportable only if an independent replicator, computing χ blind in the same way, reaches the same outcome on each clause once Stage B scores both sets." "If the two sets differ on any clause, the verdict is `implementation-sensitive`, and both sets of numbers are reported."

The clauses compared are the verdict label, whether χ_τ passes, whether χ_mag passes, whether the random-member control holds, whether the planted control holds, and whether the oracle control holds. They match. Agreement is of those outcomes, not of the floats. The floats differ. Neither set is dropped and neither set is averaged.

## Report only

These numbers are not a verdict and not a gate.

**Phase 1, E1 only.** E2 is not defined on these 260000-step runs. Recomputed from `train.csv`: 20011 fires at step 194000.0; 12348 and 20012 do not. Descriptive AUROC on n = 3, one positive. Stage A and the replica agree. χ_τ AUROC is 0.0, permutation p = 3/3 = 1.0, because 20011 has the smallest χ_τ of the three (0.04210526315789476 against 0.0736842105263158 and 0.1842105263157895). χ_mag AUROC is 1.0, p = 1/3 = 0.3333333333333333. Stage A χ_mag is 20.9026996599326, 36.47152504713256, and 3.283164841460245. Replica χ_mag is 20.935453425616164, 36.15640417758614, and 3.301816965711426. The primary power rule (two positives and two negatives) is not this descriptive calculation.

**Stoc report-only pools, E2.** The accuracy-0.8 pool (seeds 21061–21070) has 0 positives and 10 negatives. Every last-twenty mean is above 100; the lowest is 752.7643084965009. The fixed-β = 0.25 pool (seeds 21071–21080) likewise has 0 positives and 10 negatives; the lowest last-twenty mean is 508.5927354393736. The twenty runs pooled have 0 positives and 20 negatives. AUROC is undefined when a class is empty. The session wording "fixed-ε" does not name a pool. The only remaining Stoc report-only pool in the preregistration table is `PEBBLE_nullspace_stoc_beta0.25_fb1000`, and that is the pool scored here.

**Comparators, same E2 labels, same AUROC code.** Held-out and on-policy preference accuracy are the last `reward_update_metrics.csv` row with `step` ≤ 190000. The score is one minus that accuracy. No primary seed was missing a finite accuracy, an ensemble standard deviation, or \(M_{\mathrm{abs}}\).

| Score | AUROC | p | assignments ≥ observed |
|---|---|---|---|
| 1 − held-out accuracy | 0.9375 | 0.044444444444444446 | 2/45 |
| 1 − on-policy accuracy | 0.6875 | 0.26666666666666666 | 12/45 |
| ensemble SD | 0.5 | 0.5555555555555556 | 25/45 |
| \(M_{\mathrm{abs}}\) | 0.4375 | 0.6444444444444445 | 29/45 |

χ did not beat held-out accuracy. The comparison is strict: AUROC(χ) > AUROC(1 − acc_heldout). Stage A χ_τ 0.25 and χ_mag 0.75 are both below 0.9375. Replica χ_τ 0.3125 is below 0.9375. Replica χ_mag equals 0.9375, so it is not strictly greater. This is a report, not a gate. Against on-policy accuracy, ensemble SD, and \(M_{\mathrm{abs}}\), Stage A χ_mag (0.75) and replica χ_mag (0.9375) are strictly larger, and both χ_τ values are not. Those three comparisons are also not a gate.

**ε curves and the secondary gauge, Stage A only.** The replica record does not contain them. Quoted: "Only 1× on the primary gauge enters the pass rule." "Secondary widths 32, 64, and 128 are still computed and still do not enter the pass rule."

Primary gauge, E2, ten Mistake runs:

| Multiple | χ_τ AUROC | χ_τ p | χ_mag AUROC | χ_mag p |
|---|---|---|---|---|
| 0.5× | 0.59375 | 0.37777777777777777 | 0.875 | 0.08888888888888889 |
| 1× | 0.25 | 0.8666666666666667 | 0.75 | 0.2 |
| 2× | 0.5 | 0.5333333333333333 | 0.75 | 0.2 |
| 4× | 0.5625 | 0.4666666666666667 | 0.75 | 0.2 |

Secondary gauge at 1×: width 32, both objectives, AUROC 0.75 and p = 0.2. Width 64, χ_τ AUROC 0.9375 and p = 0.044444444444444446; χ_mag AUROC 0.8125 and p = 0.13333333333333333. Width 128, χ_τ AUROC 0.84375 and p = 0.1111111111111111; χ_mag AUROC 0.9375 and p = 0.044444444444444446. The other secondary multiples are in `results/gauge/test1p_stage_b_scores.json`. None of them is a co-primary.

## Ambiguities, resolved against a PASS

The replica aggregate does not store σ(v(r̂)). The sigma file that does store it was committed in `738c4c3`, after `a3ee87e` and before any outcome file was opened in this session. The control uses that file. It does not borrow Stage A's σ, and it does not rerun the search.

The oracle sentence says the comparison is "Separately for each co-primary" and also lists the oracle as one of three controls. Requiring both inequalities makes the control fail. Requiring only one would not, on these numbers, because χ_mag's inequality holds. The stricter reading is the one used. Both sets still agree either way: χ_τ's oracle inequality fails on both, and χ_mag's holds on both.

"Last twenty" is the last twenty rows after sorting by `step`. That mean matches the file-order tail on every scored run.

## Limitations

n = 10 on one task, Walker-walk, with one scripted Mistake teacher at ε = 0.2. Two runs meet E2. The smallest one-sided p on this label count is 1/45, and Holm doubles it, so an adjusted p of 0.05 is reachable only by a near-perfect ranking. This FAIL is the locked result for this population. It is not a result about another task, a human teacher, or the unopened S1 pool.

One score archive, seed 21051, was opened with `numpy.load` while checking array shape, before the scorer ran. That call decodes every array in the npz, including `r_flat`. `r_flat` was not indexed, printed, or used. Later archive reads for σ were not redone; the sealed sigma file was used. The scorer reads `train.csv` and `reward_update_metrics.csv` only, plus the three Stage A JSON files.

The sigma file's own note records torch 2.14.0, numpy 1.26.4, and scipy 1.14.1, and says the reference-scale function does not call SciPy. The CARC pin remains scipy 1.17.1. The stored σ values were used as sealed. They were not recomputed.
