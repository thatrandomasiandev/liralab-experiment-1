# Novelty verdict — flipped preference labels

**Date:** 2026-10-07  
**Claims:** C1 measured flip reproduction, C2 matched-accuracy noise type, and C3 planned exact-flip oracle decomposition.  
**Local measurements read first:** `results/PLANB_RIME_RESULTS.md`, `results/STOC_TEACHER_RESULTS.md`, `results/GAUGE_MEMORIZATION_RESULTS.md`, and `docs/RIME_SPEC.md`.  
**Search trails:** `results/review/lit/SEARCH_LOG_FLIPS_MEMORIZATION.md`, `SEARCH_LOG_FLIPS_PBRL.md`, `SEARCH_LOG_FLIPS_RLHF_DPO.md`, and `SEARCH_LOG_FLIPS_NOISE_TYPE.md`.  
**Read date for every source below:** 2026-10-07, unless an existing full-read note gives an earlier date.

“Not found” below means not found in the searches and opened papers recorded here. It is not a certificate that no such paper exists, and it is not a license to write “first.”

---

## C1 — PARTLY PRE-EMPTED

The broad claim does not survive. Deep networks can fit noisy labels, classification papers already count corrupted examples predicted in the corrupted direction, and RIME already improves preference-based RL under noisy labels. The exact Walker measurement remains.

What is already established:

- Zhang et al. (ICLR 2017) show that standard deep networks can fit random labels. Arpit et al. (ICML 2017) show that they generally fit shared structure before idiosyncratic noise.
- Liu et al. (NeurIPS 2020), Figure 1, explicitly separate corrupted examples predicted correctly, predicted as the wrong stored label, and predicted as neither. Early-learning regularization suppresses the wrong-label fraction while improving test accuracy. This is the closest measurement precedent.
- Cheng et al. (ICML 2024) already report that RIME’s KL filter and label flipping, together with reward-model warm start, improve PEBBLE under Mistake noise, including Walker. Their SAC-with-true-reward curve is not the measurement in C1, but their downstream improvement is not new.
- TREND (ICRA 2025), Figure 5, reports a selected-set clean-label ratio. That is a precision-like filter statistic, not reward-model reproduction of every known flip, and it omits recall.

What remains:

> On this Walker, PEBBLE, Mistake \(\varepsilon=0.2\) protocol, the frozen reward model predicts the stored direction for 0.9697 of realized flipped pairs; the concurrent RIME arm predicts it for 0.4415, while its mean and CVaR20 of final true return are higher.

That sentence is a measurement, not a causal finding. The locked Plan B analysis calls the reproduction difference an informative association. It does not identify flip reproduction as the cause of the return difference, because RIME also changes warm start, critic reset, update schedule, and which pairs receive gradients. No E2 collapse occurs in either 50-run arm, so the result cannot be described as preventing collapse.

## C2 — PARTLY PRE-EMPTED

The noise-type distinction is not new. The matched-accuracy Walker comparison is not found, but the current evidence does not establish it.

Closest prior work:

- B-Pref defines Mistake and stochastic Bradley–Terry teachers and shows both wrong-label settings degrade performance. It compares fixed parameter settings, not realized teacher accuracy.
- Bukharin et al. (NeurIPS 2024), §5.1 and Figure 1, compare stochastic noise concentrated where true reward differences are unclear with “irrational” flips assigned to the largest reward gaps. This is the closest conceptual pre-emption. It does not match realized preference accuracy.
- Li et al. (arXiv:2601.01904, 2026) compare uniform and margin-targeted preference noise in PbRL at matched nominal corruption rates. This is a preprint and its margin rule differs from stochastic Bradley–Terry, but it is too close to omit.
- Oyen et al. (NeurIPS 2022) show that high-margin, boundary-creating flips can be more damaging than boundary-targeted noise at low rates. Gu et al. (Machine Learning 2023) show the opposite ordering in binary tasks: boundary corruption can be worse because it removes the examples that locate the separator. Menon et al. (Machine Learning 2018) show that boundary-consistent noise can preserve ranking under restrictive assumptions. Margin alone is therefore not an established harm ordering.

The strongest sentence that survives is:

> In one Walker PEBBLE comparison, uniform Mistake noise and an accuracy-matched Bradley–Terry teacher have mean cumulative teacher accuracies 0.790 and 0.799. The collapse counts are 3/10 and 0/10. The pre-registered one-sided test gives \(p=1\), and the two-sided Fisher \(p\) is approximately 0.211. This is a lead, not evidence that noise type changes collapse rate.

The current result is also not “near-tie noise does not degrade outcomes.” There is no oracle-teacher arm in that contrast, and the fixed-temperature arm is a different accuracy and a secondary condition.

## C3 — NOT FOUND as specified, but not novel as a control

No opened PbRL, RLHF, or DPO paper removes or restores exactly the realized flipped labels and reports the downstream return recovered by that intervention. Existing “oracle” curves are different objects:

- true scalar environment reward, as in RIME’s SAC reference and SARA’s Oracle IQL;
- clean-teacher or clean-data training;
- rDPO’s theoretical clean-risk equivalence under a known global flip rate.

Those searches do not prove absence. A reviewer could still find an unindexed corruption-attribution or data-cleaning paper using “oracle relabeling,” “counterfactual data cleaning,” or “influence of corrupted preferences” rather than the terms searched here. The four query logs state the surfaces, queries, and the Exa quota limit.

The clean-label intervention is also not safely called a ceiling. Patel et al. (COLM Insights 2024), Table 4, report a setting where DPO trained with 25% synthetic flips outperforms DPO trained on clean labels. Deleting corrupted pairs changes sample size as well as label correctness. If C3 is run, the defensible wording is:

> Exact deletion and exact correction of the realized flipped pairs are oracle reference interventions. A practical method’s return difference can be reported as a fraction of each reference difference, without forcing that fraction into \([0,1]\) or calling either intervention an absolute performance ceiling.

C3 has not been run.

---

## Strongest paper-safe wording

1. **C1:** “On this protocol, PEBBLE reproduces 96.97% of realized Mistake flips and RIME reproduces 44.15%, with higher mean and lower-tail return; whether reproduction mediates the return difference is not identified.”
2. **C2:** “A matched-accuracy comparison is motivated by conflicting noise-geometry results, but 3/10 versus 0/10 does not establish a difference.”
3. **C3:** “An exact-flip correction reference is a useful causal control if run; it is not yet a result and is not an absolute ceiling.”

## What the paper must cite and discuss

- **Cheng et al., RIME (ICML 2024):** the actual method and the established noisy-PbRL improvement.
- **Lee et al., B-Pref (NeurIPS 2021):** the teacher definitions and the fact that both Mistake and stochastic teachers were already known failure settings.
- **Bukharin et al., R³M (NeurIPS 2024):** near-tie stochastic versus blatant high-margin corruption.
- **Liu et al., ELR (NeurIPS 2020):** direct measurement of predictions equal to corrupted labels.
- **Huang et al., TREND (ICRA 2025):** selected-set clean-label ratio and the missing recall.
- **Oyen et al. (NeurIPS 2022) and Gu et al. (Machine Learning 2023):** opposing evidence on boundary versus high-margin harm.
- **Verhoeven et al. (arXiv:2607.24484):** reward-model memorization exists, but their measured memorization concentrates on easy, high-margin human pairs rather than planted flips.
- **Patel et al. (COLM Insights 2024):** clean data is not automatically the empirical maximum.

Li et al. (arXiv:2601.01904) should be disclosed as an unchecked-priority preprint that compares uniform and margin-targeted preference noise at nominal rates.

## Phase 2, if C2 and C3 are to clear this prior work

Run one paired protocol, not separate exploratory arms:

1. Use the same queries, seeds, budget, architecture, and optimizer. Compare uniform Mistake, stochastic near-tie Bradley–Terry, exact deletion of realized flips, exact correction of those flips, and RIME. Add a RIME filter-only arm so warm start is not credited to denoising.
2. Match realized teacher accuracy within a pre-registered tolerance. Report the full accuracy distribution, not only the mean.
3. For every learned filter, report precision, recall, false positives on hard clean pairs, and retained-pair count against the known flip mask. TREND’s clean ratio alone is not enough.
4. Define the C3 estimand before running:
   \[
   \frac{R_{\text{method}}-R_{\text{noisy}}}{R_{\text{oracle reference}}-R_{\text{noisy}}}.
   \]
   Report deletion and correction separately. Do not truncate values outside \([0,1]\).
5. Power the collapse comparison for the observed base rate. The current 3/10 versus 0/10 contrast cannot reach the pre-registered significance bar.
6. Repeat on at least one second task or non-scripted feedback source before making a general noise-type claim.

## Prior results that contradict broad readings

- Gu et al. (2023): boundary-centered noise can be more harmful than random noise in binary classification.
- Patel et al. (2024): injected flips do not monotonically worsen the reported DPO outcome, and clean data is not always best.
- Verhoeven et al. (2026): observed reward-model memorization is concentrated on easy, high-margin examples, not on ambiguous pairs.
- The Plan B result itself contradicts “RIME prevents collapse”: neither 50-run arm has an E2 event. It supports a lower-tail and mean-return shift only.

## Limits of the search

The searches covered Scholar-targeted web, general web, arXiv, OpenReview, PMLR, NeurIPS, IEEE/Springer publisher pages, ACL Anthology, and project PDFs. Exa’s free endpoint rate-limited during the session; failed requests were not treated as zero hits. I did not inspect every citation descendant of every survey. A paper outside the queried terminology, especially one archived only in a proceedings PDF or posted after indexing, could still contain one of the missing measurements.

**Ready:** the prior-art boundary and the three verdicts are source-backed.  
**Not evidence yet:** C2’s effect and all of C3.  
**To claim a finding:** run the paired, accuracy-matched oracle-deletion and oracle-correction protocol above at adequate power.
