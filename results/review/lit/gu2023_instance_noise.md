# Gu et al. 2023 — instance-dependent noise simulation

**Citation:** Keren Gu, Xander Masotto, Vandana Bachani, Balaji Lakshminarayanan, Jack Nikodem, Dong Yin. “An Instance-Dependent Simulation Framework for Learning with Label Noise.” *Machine Learning* 112:1871–1896, 2023.  
**URL:** https://link.springer.com/article/10.1007/s10994-022-06207-7  
**Read:** 2026-10-07; abstract, §§1–3.3, §4.2, Figures 4–6, and conclusion.  
**Quality:** trust.

## Decisive result

At matched error rates, boundary-centered instance-dependent noise is more damaging than random noise in binary tasks because it corrupts the informative boundary. On CIFAR-100, related-class mistakes can be less damaging than random cross-class flips.

## C1–C3

- **C1 — does not touch.**
- **C2 — contradicts an unconditional claim.** Boundary noise is not universally less harmful; binary boundary corruption can be worse. It does not study PbRL or matched realized preference accuracy.
- **C3 — does not touch.**
