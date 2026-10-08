# Liang et al. 2022 — RUNE

**Citation:** Xinran Liang et al. “Reward Uncertainty for Exploration in Preference-based Reinforcement Learning.” ICLR 2022.  
**URL:** https://arxiv.org/abs/2205.12401  
**Read:** 2026-10-07; abstract, method overview, and experimental setup.  
**Quality:** trust.

## Decisive result

RUNE uses reward-model ensemble uncertainty as an intrinsic exploration signal. It aims at exploration and feedback efficiency, not known-label-noise correction.

## C1–C3

- **C1:** no per-flip reproduction or detector confusion matrix.
- **C2:** no matched-accuracy teacher-type comparison.
- **C3:** no exact-flip oracle intervention.

RUNE is relevant because later feature-dependent-noise work finds it comparatively stable in some conditions, but that does not pre-empt any candidate claim.
