# Liang et al. 2025 — ROPO

**Citation:** Xize Liang et al. “ROPO: Robust Preference Optimization for Large Language Models.” ICML 2025, PMLR 267.  
**URL:** https://openreview.net/pdf?id=5WEmyTooVV  
**Read:** 2026-10-07; abstract, §§1–3, Figure 1, Theorems 3.2–3.4, Algorithm 1, and noise-rate analysis.  
**Quality:** trust.

## Decisive result

ROPO combines a robust loss with iterative top-loss filtering and replacement. Theorem 3.3 emphasizes that separating clean from noisy examples becomes difficult when Bradley–Terry preference probabilities are near 0.5; hard clean pairs can resemble corrupt pairs.

## C1–C3

- **C1 — partly pre-empts the filtering mechanism.** It does not count known flips whose direction the model reproduces.
- **C2 — partly pre-empts the near-tie difficulty argument.** It does not compare uniform and margin-dependent noise at matched realized accuracy.
- **C3 — does not report exact-flip oracle recovery.**

**Important caveat:** high loss/disagreement is not equivalent to corruption. Phase 2 must report false positives on hard clean pairs.
