# Claims ledger — `paper/main_v2.tex`

Date: 2026-10-06. Draft target NeurIPS 2027, style file `neurips_2026.sty`.

Display rule for every `\NsdRegPv2*` value: `float(format(source, ".6g"))`, recorded as `extra.pv2_display_rule_sigfigs = 6` in `results/registry/paper_v2_numbers_20261006T235845Z.json`. Raw values stay in the hashed inputs of that record. The main text prints those macros to three significant figures. Appendix tables print the same macros at the recorded precision. No source and no macro changed. A claim with no row below is not allowed in the draft. Plan B outcome sentences exist only inside `\PLANBBRANCH{}` and are PENDING. One branch is printed, marked as a placeholder. The other two are in a source comment and are not printed.

## Summary

| Rung | Count |
| --- | --- |
| PROVED | 4 |
| CONFIRMATORY-MEASURED | 18 |
| REPORT-ONLY LEAD | 2 |
| REPORT-ONLY | 1 |
| PENDING | 0 |

## PROVED

Assumptions are the ones named in `paper/main_v2.tex` Section Theory, copied from `results/theory/gauge.tex`. The Walker network, SAC, and the collapse rule are outside these proofs.

| ID | Claim | File and key |
| --- | --- | --- |
| P1 | Result 1. Under linear features and i.i.d. windowed pairs with no straddling pair, pair differences have mean zero and second moment \(2\Sigma_t\), independent of \(\mu_t\) and \(m_t\). The preference Fisher along \(\hat m_t\) is at most half the within-window variance along \(\hat m_t\). The expected pooled Gram on a unit vector is zero iff every window with positive count is flat along that vector. Differing covariances are not sufficient (`diag(1,0)` vs `diag(2,0)`). | `results/theory/gauge.tex`, Result 1 (mean cancellation, Fisher bound, pooled Gram). |
| P2 | Result 2, proved part only. The Bradley–Terry negative Hessian of a pair does not contain the label, so the common-mode upper bound does not grow with \(\varepsilon\). Exact-kernel gradient flow \(\dot\alpha=-\pi_0\alpha\) does not depend on the labels. Under the clamped-margin assumption, ridgeless least-squares variance on a weak column grows with \(\varepsilon(1-\varepsilon)\) on \([0,1/2]\) and is sign-symmetric. The Walker instance is not verified. | `results/theory/gauge.tex`, Result 2. Paper sentence: "Result 2 is not verified on Walker." |
| P3 | Result 3. If \(\delta\mu\) is orthogonal to \(\ker(\Sigma_D)\), the kernel remainder is zero. If only \(k<\dim K\) directions are neutralized and leftover true-reward mass remains in the kernel, the remainder along a displacement of norm \(\rho\) does not vanish and is attained in the leftover kernel. The likelihood-ball extension is not proved. | `results/theory/gauge.tex`, Result 3 (exact neutrality). |
| P4 | Result 4. \(\chi_\tau=(1-\tau_b)/2\) and \(\chi_{\mathrm{mag}}\) is the difference of population standard deviations of episode sums. There exist episode-return vectors with \(\chi_\tau=1\) and a nonzero step orthogonal to a training difference, so the training-label discrepancy of those pairs is zero. The Zhu ellipsoid support function is the Zhu width. \(\chi\) is not that width. The level set is the Marx construction with Bradley–Terry loss. Membership of the true parameter in the Zhu set under the Mistake teacher is unverified. | `results/theory/gauge.tex`, Result 4. |

## CONFIRMATORY-MEASURED

| ID | Claim | File and key |
| --- | --- | --- |
| M1 | Development triple at Mistake \(\varepsilon=0.2\): last-twenty true returns 44.2491, 644.6507, 864.3075 and freeze held-out accuracies 0.5967, 0.5983, 0.6383. An autopsy of three runs. The numbers are in the appendix. The test is the pre-registered population endpoint. | `results/multiseed_summary.json` keys `final_return_last20_mean_by_seed` for seeds 12348, 20011, 20012, and `runs[].final_heldout`. Macros `\NsdFailFinalTrue`, `\NsdOkAFinalTrue`, `\NsdOkBFinalTrue`, `\NsdFailHeldout`, `\NsdOkAHeldout`, `\NsdOkBHeldout`. |
| M2 | Phase 1 is void. The collapse rule marked seed 20011 at training step 194000 and did not mark the development failure seed. | `results/registry/phase1_sanity_gate_20260930T220746Z.json` key `extra.collapse_20011_train`. Macro `\NsdRegCollapse20011Train`. `results/NULLSPACE_PHASE1_RESULTS.md`. |
| M3 | Test 1P verdict is FAIL on Stage A and on the replica. Clauses agree, so the label is reportable. E2 has 2 positives and 8 negatives, so the ten-run test is not underpowered. Exact \(p\) is over 45 assignments. \(\chi_\tau\) AUROC 0.25 (Stage A, 39/45, adjusted \(p\) 0.866667) and 0.3125 (replica, adjusted \(p\) 0.8). \(\chi_{\mathrm{mag}}\) AUROC 0.75 (Stage A, 9/45, adjusted \(p\) 0.4) and 0.9375 (replica raw \(p\) 0.0444444 from 2/45, adjusted \(p\) 0.0888889). Both co-primaries fail both implementations. The special FAIL sentence does not apply. | `results/gauge/test1p_stage_b_scores.json` and `results/gauge/test1p_stage_a_replica.json`, hashed by the paper-v2 registry. Keys `extra.pv2_n_pos`, `pv2_n_neg`, `pv2_n_assign`, `pv2_sa_tau_*`, `pv2_re_tau_*`, `pv2_sa_mag_*`, `pv2_re_mag_*`. Pass bar `extra.pv2_auroc_bar` parsed from `results/GAUGE_TEST1P_PREREG.md`. Verdict file `results/GAUGE_TEST1P_RESULTS.md`. |
| M4 | Random-member control holds on 42/42 Stage A runs and 42/42 replica runs. Planted control fails: seed 30002 \(\chi_\tau\) is 0.136842 at bias 1 and 0.252632 at bias 0. Oracle control fails on \(\chi_\tau\) (oracle mean 0.275439 vs positive mean 0.0973684) and the \(\chi_{\mathrm{mag}}\) inequality holds (13.2635 vs 16.7235); the control requires both. Replica agrees on the two oracle inequalities. PASS was impossible before E2 was scored because the planted control failed. | Same score files. Keys `extra.pv2_n_random`, `pv2_random_holds_sa`, `pv2_random_holds_re`, `pv2_planted_seed`, `pv2_planted_tau_b1`, `pv2_planted_tau_b0`, `pv2_oracle_sa_tau`, `pv2_pos_sa_tau`, `pv2_oracle_sa_mag`, `pv2_pos_sa_mag`. |
| M5 | Runs with E1 and not E2 number 1. Descriptive, not a pass rule. | `results/registry/gauge_test1p_stage_b.json` key `extra.test1p_e1_not_e2`. Macro `\NsdRegTest1PE1NotE2`. |
| M6 | F-STOC prediction (A80 collapse rate greater than Mistake) fails. Counts under the teacher endpoint: Mistake 3/10, A80 0/10, fixed-\(\beta\) 0/10. One-sided Fisher \(p\) in the predicted direction is 1. Final unweighted accuracy gap is 0.0092 (Mistake mean 0.79, A80 mean 0.7992), inside the pre-registered matching tolerance. Wilson interval on the Mistake rate 0.3 is [0.107791, 0.603222] and is not part of the pass rule. | `results/stoc_teacher_measured.json`, hashed by the paper-v2 registry. Keys `extra.pv2_fstoc_k_m`, `pv2_fstoc_k_a80`, `pv2_fstoc_k_s`, `pv2_fstoc_n`, `pv2_fstoc_p_greater`, `pv2_fstoc_gap`, `pv2_fstoc_acc_m`, `pv2_fstoc_acc_a80`, `pv2_fstoc_rate_m`, `pv2_wilson_m_lo`, `pv2_wilson_m_hi`. Verdict file `results/STOC_TEACHER_RESULTS.md`. |
| M7 | The F-STOC numeric replica agrees on counts, one-sided \(p\), two-sided \(p\) 0.210526, and the accuracy gap. The blind condition does not hold. The sandbox rerun log has 134 paths, 21 outside the sandbox. | `results/review/stoc_teacher_replica_rerun.json` keys behind `extra.pv2_fstoc_p_two`, `pv2_replica_paths`, `pv2_replica_outside`. `results/review/FIX_LOG.md` allowlist section. |
| M8 | On the same teacher runs, E2 (not the teacher endpoint) is 2/10 for Mistake and 0/10 for A80. | `extra.pv2_e2_k_m`, `pv2_e2_k_a80` from `results/stoc_teacher_measured.json`. |
| M9 | One-episode leverage does not explain the Pearson–Spearman gap on the two development rollouts (20 episodes each). Seed 12348: Pearson −0.909814, Spearman −0.270677. Seed 20011: Pearson 0.770156, Spearman 0.792481. Dropping the largest leave-one-out episode leaves the gap unshrunk and leaves Pearson out of line with Spearman. Both recorded indicators are 0 on both rollouts. Scope is these two rollouts. | `results/pair_freeze_probe_episodes.json`. Keys `extra.pv2_lev_*`. |
| M10 | The pre-registered memorization reading named seed 12348, which Phase 1 did not mark as collapsed, so the reading is uninformative about which run collapsed. On the nine \(\varepsilon=0.2\) rows, reproduced-flip vs correct-pair Pearson is −0.9315 and the reproduced-flip fraction spans 0.902778 to 0.988024. Rejected-pair counts on the Phase 1 triple are 4, 6, and 9, all below the minimum of ten, so that contrast is undefined. | `results/GAUGE_MEMORIZATION_RESULTS.md` (parsed table and Pearson sentence). Keys `extra.pv2_mem_pearson`, `pv2_mem_frac_min`, `pv2_mem_frac_max`, `pv2_mem_rej_a`, `pv2_mem_rej_b`, `pv2_mem_rej_c`. |
| M11 | \(\chi_{\mathrm{mag}}\) is unstable across implementations on the primary Mistake pool. Largest absolute gap is seed 21060: Stage A −0.0534371, replica 4.56013. Clauses still agree. | `results/gauge/test1p_stage_a.json` and `results/gauge/test1p_stage_a_replica.json`, experiments ending `mistake_m0.2_fb1000`. Keys `extra.pv2_seed_unstable`, `pv2_sa_mag_unstable`, `pv2_re_mag_unstable`. |
| M12 | Plan B power under the pre-declared halving (\(p_A=0.2\) to \(p_B=0.1\); expected-return shift 45.467 against pilot SD 236.966). At \(n=50\): CVaR power 0.383 (SE 0.0108699), mean-permutation power 0.2765, Fisher halving power 0.305411. Elimination Fisher power 0.981504 is not the design. Smallest \(n\) with Fisher halving power 0.800256 is 173. The primary is underpowered for a halving. These are design calculations, not arm outcomes. | `results/planb/planb_rime_power.json` and the halving sentence in `results/PLANB_RIME_PREREG.md`. Keys `extra.pv2_cvar_pow50`, `pv2_cvar_se50`, `pv2_mean_pow50`, `pv2_fish_half50`, `pv2_fish_elim50`, `pv2_fish_n80`, `pv2_fish_pow80`, `pv2_n_arm`, `pv2_pilot_sd`, `pv2_pilot_pa`, `pv2_half_pb`, `pv2_shift`. |
| M13 | Protocol locks and amendments, with the dates, changes, and reasons in the appendix table: data-present declaration (2026-09-30); random-member unit vector and Kendall \(2/3\) typo (2026-10-01); S1-only expansion and S2 exclusion (2026-10-02); ray repair that makes \(\chi_{\mathrm{mag}}\) defined, locked before outcomes (2026-10-03); S1 as a separate population using the repair, unused here (2026-10-04). Replication rule is clause agreement, locked 2026-10-01. Teacher contrast locked 2026-09-28. | `results/GAUGE_TEST1P_AMENDMENT_2026-09-30.md`, `results/GAUGE_TEST1P_AMENDMENT3_2026-10-01.md` through `AMENDMENT7`, `results/GAUGE_TEST1P_REPLICATION_RULE_2026-10-01.md`, `results/GAUGE_TEST1P_PREREG.md`. |
| M14 | Deviations: task 35 (oracle seed 20002) overwritten by a duplicate job; the verdict uses the post-repair Stage A. Stage B full-loaded seed 21051, decoding `r_flat` without indexing it. Both replica permitted-file breaches. The sandbox does not confine a process that can read outside it. Gauge Stage B had opened `train.csv` before the teacher-contrast results file; the contrast rules were already committed, and the recomputed endpoint matched. | `results/review/GAUGE_TEST1P_RUN_LOG.md`, `results/review/FIX_LOG.md`, `results/STOC_TEACHER_RESULTS.md`. |
| M15 | Static underdetermination is already Skalse et al., Zhu et al., and FREEHAND. This paper tests the ranking-diameter piece and that test fails. A non-pessimistic policy constraint along the same direction is not tested. The paper body does not cite the internal review. | `results/review/NOVELTY_VERDICT_GAUGE.md` §§1–2. Citations already in `paper/refs.bib`. |
| M16 | Plan B has 50/50 complete runs. Both implementations agree that CVaR20 is 297.132 on PEBBLE and 465.732 on PEBBLE+RIME, with the registered bootstrap p = 0.001; means are 525.604 and 646.473, with reported permutation p = 0.0005. Both arms have 0 E2 events, so Fisher p = 1. H_B is implementation-sensitive: the Stage B scorer applies the explicit halving-UNDERPOWERED declaration and returns UNDERPOWERED, while the replica treats the §8 label as incompleteness-only and returns PASS. Amendment 1 forbids selecting either after inspection. | `results/planb/planb_stage_b_scores.json`; `results/planb/planb_replica_return.json`; `results/planb/planb_replication_comparison.json`; macros `\NsdRegPlanb*`. |
| M17 | Plan B flipped-label reproduction is defined on 50/50 runs and falls from 0.969732 on PEBBLE to 0.441487 on PEBBLE+RIME in both implementations. The mechanism comparison is informative because the primary rejects; it is not mechanism-refuted or mechanism-uninformative. Reproduction AUROC against E2 is undefined because the pooled arms have no E2 positive. | Same Plan B score and comparison files; `results/PLANB_RIME_RESULTS.md`; macros `\NsdRegPlanbReproduction*`. |
| M18 | Plan B H_H is UNDERPOWERED in both implementations. The eligible arm-A + H1 + S1 pool has 0 E2 and 63 non-E2 runs; held-out and ensemble-SD AUROCs and p-values are undefined. H2 remains excluded. The replica reports 232 accessed paths, all relative and within the committed sandbox manifest. | Same Plan B score and comparison files; `results/PLANB_RIME_ERRATUM_H2_2026-10-06.md`; `results/review/PLANB_REPLICA_SANDBOX_MANIFEST.json`; macros `\NsdRegPlanbHh*`. |

## REPORT-ONLY LEAD

| ID | Claim | File and key |
| --- | --- | --- |
| L1 | Held-out preference error at the freeze has AUROC 0.9375 against E2, exact \(p\) 0.0444444 (2 of 45 assignments), on 10 runs with 2 positives. Comparators on the same labels: on-policy 0.6875, ensemble SD 0.5, \(M_{\mathrm{abs}}\) 0.4375. \(\chi\) does not strictly beat held-out error. Not a pass rule. Confirmation is the unopened Plan B held-out hypothesis. | `extra.pv2_heldout_auroc`, `pv2_heldout_p`, `pv2_heldout_nge`, `pv2_onpolicy_auroc`, `pv2_ens_auroc`, `pv2_mabs_auroc` from `results/gauge/test1p_stage_b_scores.json`. Report-only status in `results/GAUGE_TEST1P_PREREG.md`. |
| L2 | Flip type, same counts as M6 read in the observed direction: uniform flips 3/10, near-tie noise 0/10. Two-sided \(p\) is 0.210526 and does not clear 0.05. A one-sided \(p\) in the observed direction is not in the committed test and is not stated. | `extra.pv2_fstoc_k_m`, `pv2_fstoc_k_a80`, `pv2_fstoc_p_two`. `results/STOC_TEACHER_RESULTS.md`. |

## REPORT-ONLY

| ID | Claim | File and key |
| --- | --- | --- |
| R1 | Test 1P search-stability audit. The Stage A vs replica disagreement is concentrated: \(\chi_{\mathrm{mag}}\) has one high-gap primary Mistake run, seed 21060, while 41/42 \(\chi_{\mathrm{mag}}\) gaps are within one Stage A restart SD; \(\chi_\tau\) has 27/42 within one SD and 36/42 within two SD. The only selected negative \(\chi_{\mathrm{mag}}\) is Stage A seed 21060. Rank-stability variants are post-hoc and not verdicts. | `results/gauge/TEST1P_SEARCH_STABILITY.md`; `results/registry/test1p_search_stability_20261007T025803Z.json` keys `extra.test1p_search_*`; macros `\NsdRegTest1PSearch*`; figure `results/figures/test1p_search_gap_vs_restart_sd.png`. |

## PENDING

None. The Plan B outcome remains absent from `paper/main_v2.tex` by instruction; this ledger records the sealed evidence without editing that draft.

## Removed, or never written, for lack of support

These sentences are not in `paper/main_v2.tex`.

- "First" as a priority claim. The draft does not use "first," and the body does not cite the internal review.
- RIME as a method of this paper. Cheng et al. 2024 is the intervention.
- \(\kappa\) as a working diagnostic, and query steering. Both belong to the superseded `paper/main.tex` framing.
- Neutrality / piece C as a tested contribution. Verdict §2: outcomes not shown.
- Any S1, S2, H1, H2, or Plan B outcome. Those files were not opened.
- A one-sided Fisher \(p\) in the observed flip direction. It is not in the committed F-STOC test.
- Averaging the two \(\chi\) implementations. The replication rule scores clauses.
- Secondary-gauge AUROCs as co-primaries. The \(\varepsilon\)-curve caption says they are not.
- Result 2 verified on Walker, the likelihood-ball extension of Result 3, and the Mistake teacher as an instance of Zhu et al. Lemma 3.1.
