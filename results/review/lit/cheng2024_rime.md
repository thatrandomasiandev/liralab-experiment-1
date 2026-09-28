# Cheng et al. 2024 — RIME

**Citation:** Cheng, Xiong, Dai, Miao, Lv, Wang. *RIME: Robust Preference-based Reinforcement Learning with Noisy Preferences.* ICML 2024 (PMLR 235). arXiv:2402.17257.  
**PDF:** `pdfs/cheng2024_rime.pdf` (full-read).  
**Quality:** trust.

## Setting

PEBBLE-style PbRL under scripted / human label noise. **Denoising discriminator** filters preferences by KL between predicted and annotated labels (dynamic lower + upper thresholds). **Warm-start** RM from intrinsic-reward pretraining to bridge unsupervised → online.

## Exact claims

1. Noise (e.g. ≥10–20% flips) breaks PEBBLE; RIME restores robustness on Meta-World + DMC locomotion (incl. Walker).
2. Warm start reduces cumulative error from bad filtrations and helps the pretrain→online transition.
3. Ablations: both discriminator and warm start matter at high noise.

## Overlap with our C1 / C2 / C3

| Claim | Overlap | Notes |
|-------|---------|-------|
| **C1–C3** | **none** on mechanism | Addresses **label noise**, not preference-coverage / null-space drift. Complementary baseline: noise denoising ≠ covering D⊥. |
| Practical | **orthogonal ablation** | O3 notes RIME as alternative explanation for fail/ok; bake-off: RIME vs steer vs RIME+steer. |

## Cite as

Robustness-to-noise SOTA on same stack. Not a novelty threat for C1–C3.
