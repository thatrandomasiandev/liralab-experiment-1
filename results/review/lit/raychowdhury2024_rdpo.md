# Ray Chowdhury et al. 2024 — robust DPO

**Citation:** Sayak Ray Chowdhury, Anush Kini, Nagarajan Natarajan. “Provably Robust DPO: Aligning Language Models with Noisy Feedback.” ICML 2024, PMLR 235.  
**URL:** https://proceedings.mlr.press/v235/ray-chowdhury24a.html  
**Read:** 2026-10-07; abstract, §§1–3, Eq. 8, Eq. 11, Lemma 3.2/Eq. 12, experiments, and proof appendices A.2–A.4.  
**Quality:** trust.

## Decisive result

rDPO assumes independent random preference flips at known global rate epsilon and constructs an unbiased estimate of the clean DPO loss. Its performance bound incurs a factor \(1/(1-2\epsilon)\). The paper compares DPO, conservative/label-smoothed DPO, and rDPO on IMDb and Anthropic HH.

## C1–C3

- **C1 — partly pre-empts noise-robust preference optimization, not memorization measurement.**
- **C2 — partial only.** It owns the uniform-random-flip theory baseline; it does not model instance/margin-dependent noise or match accuracy across types.
- **C3 — does not touch.** Expected clean-risk debiasing is not an empirical exact-flip correction ceiling.

The candidate paper must not present “preference flips require a robust loss” as new.
