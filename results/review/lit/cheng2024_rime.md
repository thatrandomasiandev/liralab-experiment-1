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

## Overlap with gauge claims A / B / C / memorization (2026-10-03)

| Question | Overlap | Quote / locus |
|----------|---------|----------------|
| **A** | **none** | Noise is something to filter. They do not argue that on-policy pairs leave the progress direction unidentified. |
| **B** | **none** | The KL discriminator is a sample filter during RM training, not a freeze-time measurement of ranking instability. |
| **C** | **none** | No policy constraint. The upper threshold “flip[s] highly unreliable labels” (p. 2) and the warm start bridges pretrain to online (Abstract, p. 1). Both act while labels are still being used. |
| **Memorization** | **partial, as the alternative treatment of the same noise** | RIME assumes noisy preferences hurt because the RM fits them, and responds by dropping or flipping high-KL labels (p. 2). It does not test whether the fitted flips lie on the policy’s progress direction, and it does not explain why two seeds with the same noise rate and the same held-out accuracy diverge after the freeze. If Plan B is “the failure is memorized flips,” RIME is the method that tries to stop the memorization rather than a paper that measured it. |

## Flip-claim audit (2026-10-07)

**URL:** https://proceedings.mlr.press/v235/cheng24k.html  
**Read:** 2026-10-07; abstract, Figure 1, §4.1–4.2, §5, Tables 1–7, and limitations.

RIME keeps low-KL pairs, flips labels above an upper threshold, and warm-starts the reward model. Its Walker and manipulation results show improved return or success under uniform Mistake noise. SAC with true scalar reward is its performance reference, not an exact-flip intervention.

- **C1 — partly pre-empts the outcome and intervention.** “RIME improves PbRL under noisy preferences” is established. The paper does not report the fraction of known flips whose wrong direction the reward model reproduces, so 0.97 versus 0.44 is not pre-empted.
- **C2 — does not touch matched-accuracy noise type.**
- **C3 — does not touch.** Its true-reward SAC curve is not the return recovered by removing exactly the realized flipped labels.
