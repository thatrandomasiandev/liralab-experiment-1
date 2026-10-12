# Addendum to phase-2 Amendment 2: age strata and between-run spread

**Date:** 2026-10-11
**Parent, locked and not edited:** `results/PHASE2_PREREG_AMENDMENT2_FLIP_AUDIT_2026-10-10.md` (commit `7f68de6`)
**Also locked and not edited:** `results/PHASE2_PREREG.md` and `results/PHASE2_PREREG_AMENDMENT1_HISTENV_2026-10-08.md`
**Scope:** report-only. This addendum adds an age-stratum summary, an age-adjusted logistic coefficient, and a design calculation for between-run spread in the blind-spot AUROC. The GO rule, the 0.55 bar, `W`, `k`, the embedding, the tolerance, `n`, and the Stage B order stay as Amendment 2 locked them.
**Lock:** This addendum is committed before `tools/phase2_stage_a_copy.sh` is run. `results/phase2/phase2_stage_a.json` does not exist. `results/PHASE2_RESULTS.md` does not exist. `results/review/PHASE2_BLINDING_LOG.md` records that no phase-2 outcome file has been opened. No local directory matches `PEBBLE_phase2_control_m0.2_fb1000*` or `PEBBLE_phase2_rime_m0.2_fb1000*`.

---

## Artifact listing

`tools/phase2_audit_listing.sh` prints names and byte sizes. Josh runs it. The verbatim paste is appended under this heading before `tools/phase2_stage_a_copy.sh` is run. The paste is names and sizes only. This commit does not contain that paste.

When the paste is appended, the transfer size is the sum of the integers on the `SIZE` lines. That sum is the uncompressed byte count of the files the listing enumerates, which are the files the copy script packs. The flag threshold is `15 × 10^9` bytes. A sum strictly greater than that threshold is marked `FLAG 15GB` in this section, next to the sum. The flag does not drop a file and does not change the copy script. The copy stays unrun until the paste and the sum are in this section.

The listing paste is absent from this commit. The byte total is not computed. The 15 GB flag is not evaluated.

---

## Age strata

These quantities are report-only. They use the permitted Stage A inputs and the covariate definition in Amendment 2. They are written in the Stage A record and repeated in the results file. They carry no pass rule. B1, B2, and C stay in that order after the determinism report. A difference between two implementations on an age-stratum number is kept in both reports. It does not change the `implementation-sensitive` rule Amendment 2 states for the clauses already in its replication list.

**Purpose.** The summaries distinguish "missed flips sit where the policy goes" from "missed flips are just older or newer."

A pair's collection update is the earliest scheduled snapshot that contains it, as Amendment 2 defines it under memorization timing, including the unidentified case. The identity is the exact float32 contents of `(buffer_seg1, buffer_seg2, buffer_label)`. The scheduled steps are `10000 + 20000·i` for `i = 0, …, 9`. The code that implements that rule is `nsd.flip_audit._collection_step`.

A pair-instance is one occurrence of a pair at one reconstructed update, the same pooling as the primary AUROC. Its scoring update is the step of that epoch-0 row. A pair present at two reconstructed updates contributes two instances. Those two instances share a collection update and can sit in different strata. The first preference update, step 10000, can be a collection update. It is never a scoring update, because that update is not reconstructed.

Unidentified collection updates are counted and left out of every stratum and out of the regression.

### Within-stratum AUROC

On each gate-passing run, group the MISSED and CAUGHT instances by the pair `(collection update, scoring update)`. Inside one stratum, the AUROC is `nsd.stats.auroc` on the finite `rho_hat` values, with MISSED as the positive class and CAUGHT as the negative class. A stratum whose MISSED class or CAUGHT class has no finite `rho_hat` has an undefined AUROC and is omitted from the weighted mean. The count of omitted strata is reported. The primary eligibility floor of 5 is not applied inside a stratum. A stratum with one finite value in each class has a defined AUROC.

The stratum size is the number of instances in the stratum that enter the AUROC: finite `rho_hat` and class in `{MISSED, CAUGHT}`. The run summary is the size-weighted mean of the defined within-stratum AUROCs. If every stratum is undefined, the weighted mean is undefined.

### Age-adjusted Wilcoxon

Across gate-passing runs whose weighted mean is finite, apply the Wilcoxon procedure from Amendment 2: let `x` be `(weighted mean − 0.5)`, drop non-finite values, drop exact zeros, and call `scipy.stats.wilcoxon(x, alternative="greater", zero_method="wilcox", method="exact")` (SciPy 1.14.1). One-sided, alpha 0.05. The 0.55 bar is not applied. The result does not enter GO.

The test fails when it does not reject, or when it is undefined. It is undefined when no finite weighted mean remains, or when every remaining difference is zero. Runs that fail the integrity gate are excluded. A gate-passing run with an undefined weighted mean is omitted and counted. The primary run-level eligibility counts are not reapplied on top of the gate.

### Age-adjusted logistic coefficient

On each gate-passing run, fit one logistic regression. The sample is the MISSED and CAUGHT instances with finite `rho_hat` and an identified collection update. The outcome is 1 for MISSED and 0 for CAUGHT. Collateral rows and correctly kept clean rows are outside this sample.

Standardize `rho_hat` inside that sample: subtract the sample mean and divide by the population standard deviation (`ddof = 0`, float64). If that standard deviation is below `1e-8`, or if the outcome is constant, or if the sample has fewer than two rows, the coefficient is undefined.

The collection update enters as a categorical covariate. The reference level is the earliest scheduled step present in that run's sample. The other present steps enter as dummies, in increasing step order. A step with no row in the sample has no column. When only one collection step is present, the design is an intercept plus the standardized `rho_hat`, and the report marks `one collection level`.

The fit is the unpenalized binomial MLE from `statsmodels.api.Logit` (statsmodels 0.15.0), Newton updates, `maxiter=100`. The design-matrix column order is intercept, standardized `rho_hat`, then the dummies. The reported coefficient is the standardized-`rho_hat` column. If the fit raises, if `mle_retvals["converged"]` is false, or if the coefficient is non-finite, the coefficient is undefined. The report gives the coefficient and its sign. A positive coefficient means a higher standardized `rho_hat` raises the log-odds of MISSED after the collection-update adjustment. That is the same direction as an AUROC above 0.5.

The study-level direction is the sign of the median of the finite per-run coefficients. The median uses gate-passing runs with a finite coefficient. A strictly negative median is a reversal. A zero median is reported as zero. An empty set of finite coefficients makes the median undefined, and the report says the age-adjusted coefficient was not estimated.

### Interpretation rule

The paper may describe the missed-versus-caught association as surviving collection-update age only when three conditions hold: the GO verdict is GO, the age-adjusted Wilcoxon rejects, and the median coefficient is strictly positive. When the GO verdict is GO and the median coefficient is strictly negative, or the age-adjusted Wilcoxon fails, the paper says the blind spot is confounded by label age. That sentence does not change the GO verdict.

---

## Between-run spread in the design power

This section is a design calculation. It reads no phase-2 file. It does not change `n`, the 0.55 bar, or the GO rule. The design alternative in Amendment 2 remains a common population AUROC of 0.60. The cells below add between-run dispersion around that mean.

The class counts are the counts that reproduce Amendment 2. For each run, `n_flip ~ Binomial(4320, 0.2)`, then `n_missed ~ Binomial(n_flip, f)`, and `n_caught = n_flip − n_missed`. A run with fewer than 5 in either class is ineligible. Restarting `PCG64(20261016)` on this count model, and drawing the scores as Amendment 2 specifies, reproduces that amendment's eligibility-floor figures: ineligible fraction `0.4432777777777778`, GO power `0.9445`, rejection rate without the median bar `0.9715`, and median-bar fraction `0.9585`. The same restart reproduces the reported mean AUROCs of the common-shift design to the rounding of the sum.

In the cells below, the per-run AUROC is drawn from `Normal(0.60, σ)` instead of being computed from those scores. A draw outside `(0, 1)` is non-finite. A non-finite draw makes the run ineligible for the same reason an undefined AUROC does. Every run draws `n_flip`, then `n_missed`, then the normal AUROC, including runs that the class counts already make ineligible. One generator, `PCG64(20261011)`, covers all four cells in this order: `σ = 0.05` then `σ = 0.10`, and within each `σ` the missed fraction `1/2` then `5/864`. Each cell has 2000 studies of 36 runs. The GO rule is the locked one, including the 0.55 bar. The Wilcoxon call is the one in Amendment 2. The record is `results/phase2/phase2_auroc_spread_power.json`, written by `tools/phase2_auroc_spread_power.py`.

GO power:

- `σ = 0.05`, missed fraction `1/2`: `2000/2000`. The class-count ineligible fraction was 0. No draw fell outside `(0, 1)`. The mean of the eligible AUROCs was `0.6001304424078747` and their sample standard deviation was `0.04990292614437108`.
- `σ = 0.05`, missed fraction `5/864`: `2000/2000`. The class-count ineligible fraction was `0.43954166666666666`. No draw fell outside `(0, 1)`. The mean of the eligible AUROCs was `0.5997738231648241` and their sample standard deviation was `0.05018195351558647`.
- `σ = 0.10`, missed fraction `1/2`: `1982/2000 = 0.991`. The class-count ineligible fraction was 0. One draw fell outside `(0, 1)`, and that run had eligible class counts, so 71999 runs entered. The Wilcoxon rejected in `2000/2000` studies. The median reached 0.55 in `1982/2000` studies. Every study that missed GO missed the median bar. The mean of the eligible AUROCs was `0.5997860608444494` and their sample standard deviation was `0.09993598891841242`.
- `σ = 0.10`, missed fraction `5/864`: `1929/2000 = 0.9645`. The class-count ineligible fraction was `0.44172222222222224`. One draw fell outside `(0, 1)`, and that run was already ineligible on the class counts. The Wilcoxon rejected in `1985/2000` studies. The median reached 0.55 in `1933/2000` studies. The mean of the eligible AUROCs was `0.6000189290662351` and their sample standard deviation was `0.09922048886007481`.

Each cell's GO power is above 0.8. The losses at `σ = 0.10` sit on the 0.55 bar. This calculation is not a reason to change `n`.

---

## Ready / Not evidence / To claim

1. **Ready:** the age-stratum definitions, the interpretation rule, and the four-cell design power under the stated between-run AUROC dispersion.
2. **Not evidence yet:** any phase-2 AUROC, any logistic coefficient, the CARC listing, and the transfer size.
3. **To claim the gate:** append the listing paste, record the byte sum and the 15 GB flag, copy only the permitted inputs, and apply the GO rule from Amendment 2 without changing a threshold. The age-stratum numbers are reported beside that verdict.
