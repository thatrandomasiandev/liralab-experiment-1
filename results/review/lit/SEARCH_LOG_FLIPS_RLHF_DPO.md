# Search log — noisy preferences in RLHF and DPO

**Read/search date:** 2026-10-07  
**Surfaces:** Scholar-targeted web, arXiv/ar5iv, OpenReview, ACL Anthology, PMLR, NeurIPS proceedings, official code/docs, and Exa until quota exhaustion.

## Queries actually run

1. `site:scholar.google.com DPO noisy preference labels robust conservative label smoothing random instance dependent noise RLHF reward model memorization`
2. `site:scholar.google.com "noisy preferences" DPO RLHF robust preference optimization`
3. `site:arxiv.org DPO noisy preference labels robust conservative label smoothing cDPO`
4. `site:openreview.net DPO noisy preference robust label noise RLHF`
5. `site:proceedings.mlr.press "noisy preferences" reinforcement learning human feedback`
6. `site:arxiv.org OR site:openreview.net reward model noisy preference labels RLHF memorization filtering oracle cleaned`
7. `"Robust DPO" noisy preferences Chowdhury 2024 arxiv 2403.00409`
8. `"conservative DPO" label smoothing preference noise paper section 3.3`
9. `"Perplexity-aware Correction for Robust Alignment with Noisy Preferences"`
10. `Wang 2024 label smoothing reward model RLHF noisy data preference "same loss function"`
11. `DPO "oracle cleaned" preference labels upper bound noisy`

## Opened and retained

- Mitchell (2023), cDPO technical note: label smoothing assumes a global random flip probability; no per-example detection.
- Ray Chowdhury et al. (ICML 2024), rDPO §§2–3 and experiments: unbiased clean-risk estimate under known independent flip rate; no margin-dependent noise or exact-flip attribution.
- Kong et al. (NeurIPS 2024), PerpCorrect §§2–3/Figures 1–2: detects and swaps suspected noisy pairs using perplexity differences and a small clean validation set.
- Wang et al. (Findings EMNLP 2024), §§3.1–3.4: voting-based preference strength separates likely incorrect from ambiguous pairs; flips the former and smooths the latter.
- Liang et al. (ICML 2025), ROPO §§2–3 and Algorithm 1: robust loss plus top-loss filtering/replacement; Theorem 3.3 highlights the difficulty near preference probability 0.5.
- Patel et al. (COLM Insights 2024), §3.3/Table 4: DPO with 25% synthetic flip noise can outperform clean-data DPO and cDPO can underperform DPO, contradicting a monotone “more flips always means worse” account.
- Verhoeven et al. (arXiv 2026), full main text: counterfactual RM memorization concentrates on easy/high-margin examples and dataset artifacts, not injected known flips.

## Four required checks

1. No opened paper reports the fraction of an injected noisy set whose wrong preference direction the fitted reward model reproduces.
2. PerpCorrect and ROPO detect suspected noise, but no opened RLHF/DPO paper reports both precision and recall over known flips in a way that answers C1.
3. No opened work matches uniform and margin-dependent preference noise on realized accuracy.
4. The clean-risk result in rDPO and clean-data conditions are not C3’s empirical exact-flip correction/removal ceiling.

## Limits and exclusions

- Pappu et al. study policy memorization/regurgitation in code, not reward-model label memorization.
- “Filtered DPO” and policy-filtration methods target broad data or policy-sample quality, not known preference-label flips.
- Exa returned quota errors for the final semantic searches; no evidence is attributed to unseen Exa results.
