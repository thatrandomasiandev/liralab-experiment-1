# Arpit et al. 2017 — learning before memorization

**Citation:** Devansh Arpit et al. “A Closer Look at Memorization in Deep Networks.” ICML 2017, PMLR 70:233–242.  
**URL:** https://proceedings.mlr.press/v70/arpit17a.html  
**Read:** 2026-10-07; PMLR abstract and main paper’s memorization experiments/discussion.  
**Quality:** trust.

## Decisive result

Deep networks can memorize noisy data but tend to fit simple, shared patterns before idiosyncratic noise. This is the direct ancestor of small-loss and early-learning methods.

## C1–C3

- **C1 — partly pre-empts mechanism language.** “The RM memorizes noise” is established vocabulary, not a contribution. The paper does not count known preference flips at a freeze or connect them to policy return.
- **C2 — partly motivates only.** Structure and learning difficulty matter, but there is no matched-accuracy comparison of preference-noise types.
- **C3 — does not touch.**

**Decisive locus:** abstract and experiments separating real-pattern learning from random-label memorization.
