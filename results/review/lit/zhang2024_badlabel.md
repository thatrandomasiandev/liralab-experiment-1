# Zhang et al. 2024 — BadLabel

**Citation:** Jingfeng Zhang et al. “BadLabel: A Robust Perspective on Evaluating and Enhancing Label-noise Learning.” *IEEE Transactions on Pattern Analysis and Machine Intelligence* 46(6):4398–4409, 2024.  
**URL:** https://arxiv.org/abs/2305.18377  
**Read:** 2026-10-07; abstract, §1, Figure 1, §§3.1–3.4, and experimental setup.  
**Quality:** trust for adversarial robustness; provisional as a model of ordinary annotator mistakes.

## Decisive result

BadLabel deliberately flips clustered examples far from the class boundary. Figure 1 and §3.4 contrast this with symmetric and conventional near-boundary instance-dependent noise: the latter may shift the boundary, while coherent far-boundary clusters can induce complex wrong boundaries or unstable training.

## C1–C3

- **C1 — does not touch preference memorization.**
- **C2 — partly pre-empts the worst-case direction.** Coherent high-margin/far-boundary flips can be more destructive than ordinary boundary noise. Adversarial selection is not the same as uniform Mistake flips.
- **C3 — does not touch.**
