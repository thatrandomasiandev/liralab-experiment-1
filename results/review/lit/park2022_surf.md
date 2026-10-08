# Park et al. 2022 — SURF

**Citation:** Jongjin Park, Younggyo Seo, Joon-Young Shin, Honglak Lee, Pieter Abbeel, Kimin Lee. “SURF: Semi-supervised Reward Learning with Data Augmentation for Feedback-efficient Preference-based Reinforcement Learning.” ICLR 2022.  
**URL:** https://openreview.net/forum?id=FeXmLKuHtX-  
**Read:** 2026-10-07; abstract, method overview, and confidence-filtered pseudo-labeling sections.  
**Quality:** trust.

## Decisive result

SURF uses data augmentation and confidence-filtered pseudo-labels to improve preference efficiency. Its filtering decides whether to use generated pseudo-labels; it is not a detector for known corrupted human labels.

## C1–C3

- **C1:** does not report flip reproduction or true-flip filter metrics.
- **C2:** does not compare matched-accuracy noise types.
- **C3:** no exact-flip oracle ceiling.

SURF belongs in the baseline lineage, not as evidence that any of C1–C3 was already measured.
