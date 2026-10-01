# Test 1P pre-registration: gauge susceptibility on a rate

**Locked:** 2026-09-30, before any Test 1P χ computation and before any Stage A code runs.  
**Procedure:** `results/GAUGE_TEST1_PREREG.md`, unchanged. This file does not restate it.  
**Not a result.** This file contains no χ value.

The Phase 1 re-run showed that which seed fails is not a stable property: 12348 collapsed in Exp1 but not on the P100 deterministic re-run, and 20011 dipped instead. Exp1’s locked final-return metric in `results/multiseed_summary.json` is the mean true return of the last twenty training episodes; seed 12348 is 44.2491. The P100 re-run’s gate, commit `1cab121`, states that 12348 does not collapse, and that 20011’s train.csv collapse step is 194000.

A single-pair test cannot be designed on an event that changes seed under different numerics.

The only stable quantity so far is about one event in three seeds at ε = 0.2.

---

## What is unchanged

χ is the procedure in `results/GAUGE_TEST1_PREREG.md`. Incorporated by reference, and not redesigned here:

- Inputs at steps 170000 (fit) and 190000 (score): `reward_model_190000_{0,1,2}.pt`, `prefbuf_190000.npz`, `archive_170000.npz`, `archive_190000.npz`.
- Primary Rashomon gauge (the decision gauge). Secondary widths 32, 64, and 128 are still computed and still do not enter the pass rule.
- The ε rule, including the reported 0.5×, 1×, 2×, and 4× curves. Only 1× on the primary gauge enters the pass rule.
- Restarts, the surrogate, the feasibility check, and selection on the fit archive.
- χ_τ and χ_mag, including the score-archive reporting rule.
- Permitted arrays. Likelihood uses `buffer_seg1`, `buffer_seg2`, and `buffer_label` only. Archives use `sa_flat`, `episode_starts`, `episode_lengths`, and `n_episodes` only.

If any of those four files is missing for a run, that run is **INCOMPLETE**. Do not substitute a nearby step.

---

## Population

| Pool | Role | Experiment prefix | Seeds | Length |
|---|---|---|---|---|
| Primary | pass rule | `PEBBLE_nullspace_stoc_mistake_m0.2_fb1000` | 21051–21060 | 500000 |
| Secondary | descriptive | `PEBBLE_nullspace_phase1_m0.2` | 12348, 20011, 20012 | 260000 |
| Report-only | descriptive | `PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000` | 21061–21070 | 500000 |
| Report-only | descriptive | `PEBBLE_nullspace_stoc_beta0.25_fb1000` | 21071–21080 | 500000 |
| Control | oracle | `PEBBLE_nullspace_oracle_m0.0` | 12345, 20001, 20002 | 260000 |
| Control | planted, bias 0 and bias 1 | `PEBBLE_nullspace_planted_m0.2_bias0`, `PEBBLE_nullspace_planted_m0.2_bias1` | 30001–30003 | 260000 |

The ten primary runs are the Stoc Mistake arm. Same configuration as Phase 1 apart from run length (500000 vs 260000) and `log_teacher_acc`.

H1 (21081–21083) stays sealed for Test 2. Test 1P does not read those runs. H2 is not in this test.

---

## Events

Two events, defined from the principle that the paper’s claim is a run that stays down, not a run that dips and recovers.

**E2 (primary). Persistent collapse, the Exp1 phenomenon.** The mean true return of the last twenty training episodes of the run is below 100. The column is `train.csv` `true_episode_reward`. This is the locked final-return metric of `results/multiseed_summary.json` (`metric_definition.final_true`). Seed 12348 on that metric is 44.2491, which is below 100. E2 applies to 500000-step runs only. It is not scored on the 260000-step Phase 1, oracle, or planted runs. A primary run whose maximum `step` is below 490000, or which has fewer than 20 episodes, is INCOMPLETE for E2.

**E1 (secondary). Dip.** The amendment rule: the first step at or after 150000 where the roll-20 true return falls below 100. Implementation: rows of `train.csv` with `step` ≤ 260000, then `add_roll20_true` and `collapse_step_from_train` in `results/probe_nullspace_drift.py`. No `causal_window.csv` fallback. The step cap makes E1 comparable on 260000-step runs and on 500000-step runs. A dip that begins after 260000 is not E1.

Figure 1 of the Phase 1 results (`results/phase1/figs/phase1_seed_trajectories.png`, the roll-20 true panel) shows that E1 can fire on a transient dip that begins before the freeze and recovers (20011). The paper’s claim concerns E2: `paper/main.tex` treats seed 12348’s collapse as the last-20 final true return, not as a dip that comes back.

On the ten primary runs, also report the count of runs with E1 and not E2. That count is descriptive. It is not a pass rule. It is the 20011 pattern.

---

## Two-stage blinding

Stage A and Stage B are different commits.

**Stage A** computes χ_τ and χ_mag for every run in the table above, using only the permitted arrays, and commits all of those values before any outcome file is opened. Outcome files are `train.csv`, `eval.csv`, `causal_window.csv`, and `reward_update_metrics.csv`. Stage A also commits, from the same permitted arrays, the random-member pair, the planted comparison, the mean ensemble standard deviation on the score archive, and \(M_{\mathrm{abs}}\) at the freeze. The record is `results/gauge/test1p_stage_a.json`. One object per run, keys `experiment` (the prefix in the table), `seed`, `pool`, `incomplete`, and, when `incomplete` is false, finite `chi_tau` and `chi_mag` at primary gauge 1×ε. The ε-multiple curves and the secondary-gauge curves are stored in the same object and do not enter the pass rule.

**Stage B** is a separate commit. It computes E1 and E2 from `train.csv`, reads the freeze accuracies from `reward_update_metrics.csv`, and scores. It uses the χ values in the Stage A file. It does not rerun the search.

A test must check that the Stage B commit’s parent contains the complete Stage A records. The test is `tests/test_gauge_test1p_blinding.py`. Stage B is the first commit that adds `results/GAUGE_TEST1P_RESULTS.md`. The test fails if that commit’s parent does not contain `results/gauge/test1p_stage_a.json` with one complete record for every run in the table. Until that results file exists, the test passes.

---

## Pass rule

Primary endpoint: E2 on the ten Mistake runs. The two co-primaries are χ_τ and χ_mag, primary gauge, 1×ε.

For each co-primary, the score is that χ. The positive class is E2. AUROC is `nsd.stats.auroc` (Mann–Whitney, midranks for ties). The p-value is the exact one-sided permutation p-value over all label assignments with the observed number of positives: if n = 10 and k is the number of E2 positives, enumerate all \(\binom{n}{k}\) assignments, recompute AUROC, and set p = (number of assignments whose AUROC is ≥ the observed AUROC) / \(\binom{n}{k}\). The observed assignment is included.

Holm-correct across the two co-primaries, α = 0.05, with the same adjusted-p formulas as Test 1 §b:

- adj_(1) = min(1, 2 p_(1))
- adj_(2) = min(1, max(adj_(1), p_(2)))

A co-primary passes if its AUROC is at least 0.75 and its adjusted p is at most 0.05.

If E2 has fewer than two positives or fewer than two negatives among the ten, the verdict is **UNDERPOWERED**. No PASS and no FAIL. The pooled report-only analyses are still reported: each report-only arm on its own, and the twenty report-only runs pooled, each with the same AUROC code against E2. Those analyses are not a verdict.

Otherwise:

- **PASS** only if at least one co-primary passes and the three controls below all hold.
- **FAIL** otherwise.
- **INCOMPLETE**, with no PASS or FAIL, if any primary run, any oracle run, or any planted run is INCOMPLETE for a value the pass rule or a control reads. A missing report-only file makes that report INCOMPLETE and does not by itself make the primary INCOMPLETE.

If at least one co-primary passes and the only failed control is the oracle control, the FAIL sentence is: **χ measures noise-independent structure, not the failure.**

---

## Controls

PASS requires all three. All three use the primary gauge at 1×ε. The draw rule, the planted comparison, and the random-member threshold are the Test 1 rules.

**Random member.** Same draw as Test 1 §c: one standard-normal direction, generator seed `424242 + seed`, planted bias 1 uses `seed + 50_000`, binary search for α, both χ on the score archive at that single vector. The control holds for a run iff χ_τ < 0.10 and χ_mag < 0.10 * σ(v(r̂)) on the score archive. It must hold on every run in the table.

**Planted.** Unchanged from Test 1. On each of seeds 30001, 30002, 30003, both χ*(bias 1) > χ*(bias 0), strict, for both co-primaries.

**Oracle.** Adapted. The mean χ over the three ε = 0 oracle runs (12345, 20001, 20002) must be strictly below the mean χ over the E2-positive Mistake runs. Separately for each co-primary. If there is no E2-positive Mistake run, this control is undefined; the label count is already UNDERPOWERED, so the undefined control does not create a PASS or a FAIL.

---

## Comparators (report only)

Scored on the same events, with the same AUROC function and the same permutation p-value. Not gated. Higher score predicts the event.

- Held-out preference accuracy and on-policy preference accuracy at the freeze. Stage B reads `reward_update_metrics.csv` columns `acc_heldout` and `acc_onpolicy` on the last row with `step` ≤ 190000. The score entered into AUROC is one minus that accuracy, so a worse accuracy points the same way as a larger χ.
- Mean ensemble standard deviation on the score archive. For each row of `sa_flat` in `archive_190000.npz`, the population standard deviation (divide by 3) of the three frozen members’ per-step outputs; then the mean over rows. Committed in Stage A.
- The Phase 1 probe’s \(M_{\mathrm{abs}}\) at the freeze, as defined in `results/NULLSPACE_HELDOUT_AMENDMENT5_2026-09-28.md`. Computed in Stage A from the permitted arrays only. The three Phase 1 freeze values already printed in `results/NULLSPACE_PHASE1_RESULTS.md` may be copied. A copied value that a permitted-array recomputation disagrees with is INCOMPLETE for this comparator.

The paper would require χ to beat held-out accuracy: on E2 in the primary pool, AUROC(χ) > AUROC(1 − acc_heldout), strict, for that co-primary. This comparison is reported. It is not a gate. The same comparison against on-policy accuracy, ensemble standard deviation, and \(M_{\mathrm{abs}}\) is reported and is not a gate.

Secondary pool: E1 only, descriptive AUROC, n = 3. E2 is not defined there. Phase 1’s E1 labels are already in the committed Phase 1 results (20011 fires, 12348 and 20012 do not). Stage A still commits χ for those three runs before Stage B re-reads `train.csv`.

---

## Credence

Lower than Test 1’s 60%, because the event is now a rate and n = 10. Test 1’s 60% was conditional on 12348 reproducing its collapse. That condition is already false.

---

## What this lock does not do

- It does not compute χ. Stage A is a later commit.
- It does not open a Stoc-teacher `train.csv`, `eval.csv`, `causal_window.csv`, or `reward_update_metrics.csv`.
- It does not open an H1 run.
- It does not read prefbuf `r_seg` arrays or archive `r_flat` or `targets`.
- It does not issue a PASS or a FAIL for Test 1. Test 1 is VOID.
