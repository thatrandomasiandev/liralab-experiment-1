# Amendment 2 to the phase-2 pre-registration: blind-spot gate and flip audit

**Date:** 2026-10-10
**Parent, locked and not edited:** `results/PHASE2_PREREG.md`
**Also locked and not edited:** `results/PHASE2_PREREG_AMENDMENT1_HISTENV_2026-10-08.md`
**Scope:** three additions. (A) A Stage A blind-spot test on arm B, which is the go/no-go gate for the later method study's motivation. (B) Two report-only Stage B clauses, appended after the determinism report. (C) One report-only Stage A timing summary for arm A, reported in that same new Stage B slot. Hypotheses, arm definitions, endpoints, sample size, pass rules, the `rime=false` difference, the historical-environment determinism comparison, and the order of every clause already in §5 stay as they are.
**Lock:** This amendment is committed before any phase-2 Stage A input is copied or read. `results/phase2/phase2_stage_a.json` does not exist. `results/PHASE2_RESULTS.md` does not exist. `results/review/PHASE2_BLINDING_LOG.md` records that no phase-2 outcome file has been opened.

---

## Artifact listing

`tools/phase2_audit_listing.sh` prints names and byte sizes for arm A (`PEBBLE_phase2_control_m0.2_fb1000`, seeds 21204–21239) and arm B (`PEBBLE_phase2_rime_m0.2_fb1000`, seeds 21240–21275). Josh runs it. The verbatim paste is appended under this heading before `tools/phase2_stage_a_copy.sh` is run. This commit does not contain that paste. The paste is names and sizes only.

---

## Code facts the reconstruction follows

The training code wins where a sketch of the update would have said otherwise.

`learn_reward` samples the new labels before any reward epoch (`BPref/train_PEBBLE.py:487–506`), then, on the RIME path, calls `_train_reward_rime` once per reward epoch and logs that epoch (`BPref/train_PEBBLE.py:513–516`). Flipped labels are restored before the epoch returns (`BPref/reward_model.py:1237–1238` and `:1287–1288`). `log_reward_update_metrics` then saves `reward_model_{step}_*.pt` and `prefbuf_{step}.npz` at the env step where the update fired, which is still the pre-increment step (`BPref/train_PEBBLE.py:461–471`, called from `:531`). So `prefbuf_{step_k}.npz` is the buffer update k trained on, including the labels added at k, with the stored labels rather than the temporary flipped labels.

`reward_model_{step_k}_*.pt` is the weights after every reward epoch of update k. Nothing trains the reward model between that save and epoch 0 of the next update. The warm start runs only in the unsupervised branch (`BPref/train_PEBBLE.py:734–738`). After `step` passes `num_seed_steps + num_unsup_steps`, the loop takes the preference branch (`:703–731`). Relabeling and the SAC update do not train the reward model. Therefore `reward_model_{step_{k-1}}_*` is exactly the weights that enter epoch 0 of update k, for every update that has a predecessor.

The first preference update is the exception. It fires at `step == num_seed_steps + num_unsup_steps` (`BPref/train_PEBBLE.py:657–679`), which is step 10000 under the phase-2 job (`num_seed_steps=1000`, `num_unsup_steps=9000`). The warm start has already trained the reward model, and no checkpoint is written before that first `learn_reward`. The weights that enter the first update are not on disk. That update is not reconstructed. Later updates are every `num_interact=20000` steps, so the scheduled steps are 10000, 30000, …, 190000. Ten updates. `total_feedback` advances by `reward_batch=100` (`BPref/train_PEBBLE.py:505`) while it is below `max_feedback=1000`, and `reward_schedule=0` leaves the batch size at 100. The held-out split is `n_val = int(100 * 0.2) = 20` (`BPref/reward_model.py:721–722`), so each update adds 80 training pairs. The preference-buffer capacity default is `5e5` (`BPref/reward_model.py:93`), so those 800 training pairs do not wrap.

`scores` are the cross-entropy of the ensemble-mean softmax, not a per-member score and not the softmax of the mean logits (`BPref/reward_model.py:1180–1192`). The masks are `selection_masks(scores, tau_lower, tau_upper)` (`BPref/reward_model.py:1210–1212`, rule in `nsd/rime.py:111–124`). Logged `tau_lower` and `tau_upper` are the thresholds that were applied. Logged `rho_max`, `kl_var`, and `beta` determine `tau_lower` only together with the fixed constants (α = 0.5, variance mode `kl`, log floor, cap 3). They do not determine `scores`. `tau_upper` is `-log(flipping_tau)` and does not depend on those three (`BPref/reward_model.py:1199–1209`). Reconstruction applies the logged `tau_lower` and `tau_upper`. It does not re-derive them.

Rows with `reward_epoch == 0` are epoch 0. The early-stop break requires `epoch > rime_least_reward_update` (`BPref/train_PEBBLE.py:524–526`), so epoch 0 is logged whenever the RIME branch runs. The CSV columns written by `_append_rime_update_row` are `step`, `reward_epoch`, `rime_update_step`, `n_kept`, `n_flipped`, `n_excluded`, `n_overlap`, `tau_lower`, `tau_upper`, `beta`, `rho_max`, `kl_var`, `uncertainty`, `precision`, `recall` (`BPref/train_PEBBLE.py:538–543`). None of them is a return.

`archive_{step}.npz` holds state and action in `sa_flat` (observation concatenated with action), with `episode_starts`, `episode_lengths`, and `n_episodes` giving the episode cuts. The reward key is `r_flat`. There is no `targets` key in the archive dump (`BPref/reward_model.py:491–517`). The archive at an update step is written at the end of the previous iteration (`BPref/train_PEBBLE.py:763–767`), so `archive_{step_k}.npz` is the last complete episodes before update k. The dump keeps at most 20 episodes. The first update, at step 10000, has no same-step archive, because the dump condition requires `step` already past the unsupervised budget.

`label_margin` stays at its default 0 and the phase-2 job sets `teacher_eps_equal=0`, so the selection target is the one-hot of the stored label (`nsd/rime.py:92–108`). Those two values are locked here because they enter `scores` and they are not columns of the CSV.

---

## (A) Stage A addition: blind-spot test

Arm B only. This clause is a gate for the later method study. It does not read an outcome file. It does not change a phase-2 pass rule.

### Permitted inputs

For this clause, and only these:

- `prefbuf_*.npz`, keys `buffer_seg1`, `buffer_seg2`, `buffer_label`, `r_seg1`, `r_seg2`. Kind `phase2_pref` in `nsd/permitted_loader.py`.
- `reward_model_*_{0,1,2}.pt`.
- `rime_update_metrics.csv`, and only the fifteen columns listed above. A header outside that list fails the integrity gate. The file has no return column.
- `archive_*.npz`, keys `sa_flat`, `episode_starts`, `episode_lengths`, `n_episodes`. Kind `phase2_archive`. `r_flat` and `targets` are refused before any byte of those arrays is read.

Validation reward arrays stay forbidden.

### Reconstruction

Sort the `reward_epoch == 0` rows by `step`. The earliest row is the update whose entering weights were not saved. It is reported as not reconstructed. It is not a gate failure by itself.

For each later epoch-0 row at step `s`, with predecessor step `p`:

- Load `prefbuf_{s}.npz` and the three members `reward_model_{p}_{0,1,2}.pt`.
- Recompute `scores` on CPU in the order above: float32 network, float32 softmax, float64 cross-entropy, `label_margin=0`, `teacher_eps_equal=0`.
- Apply the logged `tau_lower` and `tau_upper` through `nsd.rime.selection_masks`.

A missing predecessor checkpoint, a missing preference buffer, two epoch-0 rows at the same step, or a row whose buffer length differs from the mask length fails the gate for the whole run. A hole is not skipped.

### Integrity gate

On every reconstructed update, `n_kept`, `n_flipped`, and `n_excluded` match the logged epoch-0 integers exactly. `precision` and `recall` match the logged values with absolute tolerance `1e-12`, and a logged NaN matches a recomputed NaN.

The tolerance covers the CSV round-trip of a float64 ratio of integer counts (`str(float)` parsed by `float()`). It sits below a one-count change on a buffer of at most 800 pairs: the smallest such change is on the order of `1/800² ≈ 1.6e-6`. Float32 arithmetic enters only by moving a score across a threshold, and that movement changes an integer count. The integer comparison has tolerance 0. Training ran on CUDA and reconstruction runs on CPU. A forward-pass difference that changes a count fails the gate.

A run that fails the gate is excluded from this test and reported. It is not repaired. Reconstructed `n_overlap` is reported beside the logged value and is not part of the gate.

A run with zero reconstructed updates fails the gate. The reason is recorded as `no reconstructed update`.

### Truth

On each reconstructed update, using the stored `r_seg` sums:

- A tie is a row with finite `r_seg1`, finite `r_seg2`, and `r_seg1 == r_seg2`. Ties are counted and then left out of every class below.
- A non-finite label or a non-finite sum is counted as non-finite. It is not called a tie, and it is left out of every class.
- The rational label on the remaining rows is 0 when `r_seg1 > r_seg2` and 1 otherwise. This matches `nsd.rime.discriminator_precision_recall` (`nsd/rime.py:286`) on the rows that remain.
- A true flip is a remaining row whose stored label differs from the rational label. A clean row is a remaining row whose stored label equals it.
- MISSED = true flip and kept under its stored label (`kept` from the mask).
- CAUGHT = true flip and (`flip` or `excluded`). An overlap row is inside `flip`, so it is CAUGHT when it is a true flip.
- COLLATERAL = clean and (`flip` or `excluded`).
- Correctly kept clean = clean and `kept`.

### Covariates

Both covariates are fixed here. They are not tuned after any phase-2 file is read. The estimator lives in `nsd/polar_density.py`. The later method imports that module unchanged.

**Embedding.** Walker-walk observation dimension 24, action dimension 6, segment length 50, episode length 1000 (`BPref/custom_dmc2gym/dmc2gym/__init__.py:14`). A state is the leading 24 coordinates of a state-action row. A segment embedding is the coordinate-wise mean of those states. Actions are not in the embedding. A buffer or archive whose last dimension is not 30, or whose segment length is not 50, makes `rho_hat` and sparsity non-finite for that update. The mask gate does not use the embedding, so this mismatch does not by itself fail the gate. The update is reported as an embedding mismatch.

**Policy reference.** The last `W = 20` episodes in `archive_{s}.npz` (file order; the dump's most recent episode is last). `W = 20` because the dump keeps 20 episodes and `num_interact / episode_length = 20000 / 1000 = 20`, so the file is one feedback cycle of the current policy. An earlier archive is not added. Each episode is cut into contiguous non-overlapping length-50 blocks. A tail shorter than 50 is dropped. Each block contributes one segment embedding.

**Buffer reference.** One segment embedding for `buffer_seg1` and one for `buffer_seg2` of every row in `prefbuf_{s}.npz`.

**Standardization.** Mean and population standard deviation (`ddof = 0`, float64) of the buffer embeddings, fit before any leave-one-out removal. A coordinate with standard deviation below `1e-8` is dropped. The same affine map is applied to the policy embeddings and to the queries. `d` is the number of retained coordinates. If `d = 0`, the ratios are non-finite.

**Distance and ratio.** Euclidean distance after standardization. `k = 10` for both reference sets. This is one integer because the later method imports one `k`, and a common `k` cancels the `(k − 1)` factor in the Loftsgaarden–Quesenberry density estimator (Ann. Math. Statist. 36:1049–1051, 1965, eq. 3.2). The plug-in ratio at a query `z` is

`rho(z) = (n_D / n_π) * (R_D(z) / R_π(z))^d`

where `R` is the distance to the `k`-th neighbor. For a buffer segment, that segment is removed before the buffer neighbor search and `n_D` is the number of remaining buffer segments. The sibling segment of the same pair stays in the buffer reference. The query is not removed from the policy reference, and `n_π` is the number of policy segments. After the neighbor is selected, a finite distance below `1e-8` is raised to `1e-8` so a duplicated embedding does not divide by zero. If fewer than `k` neighbors remain, the ratio is non-finite.

`k = 10` is a finite-sample choice. It does not satisfy `k → ∞`. At the smallest reconstructed buffer (160 pairs, 320 segments) `k/n = 10/320`. On a full policy window of 20 episodes it is `10/400`. It was chosen before any phase-2 file was read.

**Pair ratio.** `rho_hat` of a pair is the geometric mean of the two segment ratios. If either segment ratio is non-finite or not strictly positive, the pair ratio is non-finite.

**Sparsity.** Concatenate the two standardized segment embeddings. Sparsity is the Euclidean distance from that vector to the `k`-th nearest other buffer pair, with the pair itself removed. The same `k = 10`. This is a distance, not a density ratio. A larger value is a more isolated pair.

### Primary statistic

Pool, inside one run, the finite `rho_hat` values of MISSED pairs and of CAUGHT pairs across reconstructed updates. A pair that is present at two updates contributes two scores. The per-run statistic is the Mann–Whitney AUROC from `nsd.stats.auroc`, with MISSED as the positive class and CAUGHT as the negative class. A larger `rho_hat` ranking toward MISSED is the favorable direction: a missed flip sits at a higher policy-to-buffer density ratio than a caught flip.

A run is ineligible when it fails the integrity gate, when it has fewer than 5 MISSED or fewer than 5 CAUGHT, or when the AUROC is undefined because fewer than 5 of either class have a finite `rho_hat`. Ineligible runs are reported and left out of the test and out of the median. Class counts use the truth masks. Finite-covariate counts are reported beside them.

### Test and GO rule

Let `x` be `(AUROC − 0.5)` on the eligible runs. Drop non-finite values and drop exact zeros. If nothing remains, the test is undefined and the verdict is NO-GO. Otherwise call `scipy.stats.wilcoxon(x, alternative="greater", zero_method="wilcox", method="exact")` (SciPy 1.14.1). One-sided, alpha 0.05. The median is the median of the eligible AUROCs, zeros included.

GO requires both: the one-sided test rejects (`p < 0.05`), and the median AUROC is at least 0.55. Either condition alone is NO-GO.

The 0.55 bar is the midpoint between chance (0.50) and the alternative this amendment's power calculation assumes (0.60). At n = 36 a Wilcoxon test can reject a median that is only slightly above 0.50. A separation whose median stays below the midpoint is too small to carry the blind-spot motivation into the method study. The bar is not estimated from phase-2 outcomes.

### Secondary, report-only

- The same Wilcoxon procedure on sparsity, with MISSED as the positive class. The 0.55 bar is not applied. The result does not enter GO.
- Per run, the AUROC of `rho_hat` with COLLATERAL as the positive class and correctly kept clean rows as the negative class. No Wilcoxon and no bar. An empty class makes that AUROC undefined and is reported.

### Consequences

GO allows the phase-3 method study to use the blind-spot motivation. NO-GO removes that motivation, and the phase-3 draft uses its pre-written alternative branch. Neither verdict changes a phase-2 hypothesis, arm, endpoint, sample size, pass rule, or the order of the clauses already in §5.

### Power

The design is n = 36. This section does not change n.

Each of 10 updates contributes 80 training labels. The first update is not reconstructed, so the pooled count is `80 * (2 + … + 10) = 4320` label-instances. With `ε = 0.2` and no ties, the expected number of true-flip instances is `0.2 * 4320 = 864`. Ties, which are left out of the classes, would make the realized count smaller. The missed-versus-caught split is not identified by `ε`. The simulation uses a missed fraction of 1/2, which maximizes the smaller class and therefore minimizes eligibility loss. It is a design assumption, not an estimate.

Scores are drawn MISSED ~ Normal(δ, 1) and CAUGHT ~ Normal(0, 1), with `δ = √2 Φ^{-1}(0.60) = 0.3582869092425833`, so the population Mann–Whitney AUROC is 0.60. Each study draws 36 runs, drops runs with fewer than 5 in either class, and applies the GO rule. Generator `PCG64(20261016)`, 2000 studies. The Monte Carlo called `wilcoxon(..., method="exact", zero_method="wilcox")`. SciPy 1.14.1 warns and switches to a normal approximation if a difference is exactly zero; under the design alternative the per-run AUROC sits at 0.60, so that branch is not the design result.

Result, design assumption: 2000/2000 studies met GO. The mean fraction of ineligible runs was 0. The mean of the per-run AUROCs was 0.6000636317575924. The design power is not below 0.8.

Two sensitivities, same generator and same GO rule, reported so the 1/2 split is not doing hidden work:

- One copy of each of the 800 training labels, instead of 4320 instances. Pooled updates repeat pairs, so the instance simulation overstates the information. GO power was again 2000/2000, mean ineligible fraction 0, mean AUROC 0.5999231564135339.
- Missed fraction `5/864`, so the expected minority class is the eligibility floor of 5. GO power was 0.9445. The mean fraction of ineligible runs was 0.4432777777777778. The rejection rate without the median bar was 0.9715, and the fraction of studies with median at least 0.55 was 0.9585. This sensitivity is still not below 0.8. It is not a reason to change n, and it is not the design alternative.

---

## (B) Stage B additions

These clauses are appended after the determinism report. No earlier clause moves. They are report-only. They have no pass rule. Stage A computes the counts and the masses from the permitted inputs above. Stage B joins them to the final true return from §3. Stage A does not open `train.csv`.

### B1. Gap breakdown

On arm B runs that are complete under §3 and that passed the integrity gate, report the Spearman correlation of the final true return with the MISSED count and with the COLLATERAL count. Each count is the sum of the pair-instances of that class over reconstructed updates. Spearman uses `scipy.stats.spearmanr` (average ranks for ties). If fewer than 3 such runs remain, or if a variable is constant, the correlation is undefined and is reported as undefined.

Beside those correlations, report `mean(return of complete C) − mean(return of complete B)` from the §3 populations, and report the mean MISSED count and the mean COLLATERAL count on the gate-passing complete B runs. A complete B run that failed the gate stays in `mean(B)` and stays out of the two means. The populations are named in the report. No test.

### B2. Policy-weighted flip mass

Arms A and B, at the Stage A freeze step 190000.

- `M_raw` is the count of memorized flips. A memorized flip is a non-tied pair whose predicted label equals the stored label, with the predicted label and the flipped-pair mask defined as in `nsd.memorization.flipped_label_reproduction` (`nsd/memorization.py:133–170` and `:191–206`). The count is the numerator of that fraction. `MIN_PAIRS` does not blank the count. The prediction is the argmax of the two segment sums of the ensemble-mean per-step reward at `reward_model_190000_{0,1,2}.pt`, and equal sums match neither label. This is the memorization path, not the RIME softmax score.
- `M_pol` is the sum of `rho_hat` over those memorized flips. `rho_hat` is the pair ratio at step 190000, from `archive_190000.npz` and `prefbuf_190000.npz`, under the covariate definition above. If any memorized flip has a non-finite `rho_hat`, or if the archive or the buffer is missing, `M_pol` is undefined.

For each arm separately, on complete runs with finite return, finite `M_raw`, and finite `M_pol`, report Spearman(`M_raw`, return) and Spearman(`M_pol`, return). Report a paired bootstrap confidence interval for

`Spearman(M_pol, return) − Spearman(M_raw, return)`.

The bootstrap draws 10000 resamples of the run index with replacement, generator `PCG64(20261017)`, and recomputes both correlations on the same resample. The interval is the 0.025 and 0.975 linear quantiles (`numpy` default). A resample whose Spearman is undefined is omitted and counted. If more than 5% of resamples are omitted, the interval is undefined and is reported as undefined. No pass rule.

### C. Memorization timing

Arm A only, report-only. Among flips present in `prefbuf_190000.npz`, the fraction that are memorized at the freeze step, split by the update that collected the flip.

A pair's identity is the exact float32 contents of `(buffer_seg1, buffer_seg2, buffer_label)`. Its collection update is the earliest scheduled snapshot that contains it. The scheduled steps are 10000 + 20000·i for i = 0, …, 9. If the snapshot immediately before the first snapshot that contains the pair is missing, the collection update is unidentified. Unidentified flips are counted and left out of the thirds.

The ten scheduled updates are split by index into thirds, with the remainder in the late third: early is indices 0–2 (steps 10000, 30000, 50000), middle is indices 3–5 (70000, 90000, 110000), late is indices 6–9 (130000, 150000, 170000, 190000). The fraction in a third is the number memorized divided by the number of identified flips in that third. A third with no flips has an undefined fraction and is reported as undefined.

The freeze prediction is the same memorization rule as `M_raw`. Arm A has `rime=false`, so this clause does not use `rime_update_metrics.csv`.

---

## (C) Replication and scope

The replicator's clause list is the §5 list, in that order, and then, after the determinism report: B1, B2, and C. Agreement on these three is clause by clause under the same rule as `results/PLANB_RIME_AMENDMENT1_REPLICATION_2026-10-07.md`. They carry no PASS/FAIL label. A disagreement on a reported number's clause outcome, including an undefined-versus-defined disagreement, makes the verdict `implementation-sensitive`. Both reports are kept.

The replicator receives this amendment together with the files §5 already names.

`results/review/PREREG_SCOPE.yaml` maps this file to `PEBBLE_phase2_control_m0.2_fb1000*` and `PEBBLE_phase2_rime_m0.2_fb1000*`.

`tests/test_phase2_amendment2_blinding.py` fails if `results/phase2/phase2_stage_a.json` is added by a commit that does not have this amendment's commit as a strict ancestor.

---

## Exploratory pilot

Plan B RIME seeds 21154–21203 may be scored with the locked code only after this amendment is committed, and only if those runs have the same artifact kinds. The output is labeled EXPLORATORY PILOT. It may be used to describe realized power. It changes no locked choice: not `W`, not `k`, not the embedding, not the tolerance, not the 0.55 bar, not n, and not the GO rule.

---

## Ready / Not evidence / To claim

1. **Ready:** the reconstruction rule, the integrity gate, the blind-spot GO rule and its power under the stated sampling model, the report-only Stage B clauses, and the permit lists.
2. **Not evidence yet:** any phase-2 return, any reconstructed mask, any AUROC, and the CARC listing, which is not in this commit.
3. **To claim the gate:** append the listing paste, copy only the permitted inputs, run the locked code on arm B, and apply the GO rule without changing a threshold.
