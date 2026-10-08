# Menon et al. 2018 — instance-dependent boundary noise

**Citation:** Aditya Krishna Menon, Brendan van Rooyen, Nagarajan Natarajan. “Learning from Binary Labels with Instance-Dependent Noise.” *Machine Learning* 107:1561–1595.  
**URL:** https://link.springer.com/article/10.1007/s10994-018-5715-3  
**Read:** 2026-10-07; abstract, introduction, §3, §4.1–4.3, Definition 4, Proposition 1, and Theorem 2.  
**Quality:** trust, with narrow assumptions.

## Decisive result

Boundary-consistent noise makes “hard” instances near the optimal separator more likely to flip. Under binary, order-preserving assumptions, clean posterior ordering and ranking consistency can survive this noise.

## C1–C3

- **C1 — does not touch preference-RM memorization.**
- **C2 — partly pre-empts one possible explanation.** It supplies theory for why boundary-linked noise can be benign for ranking under restrictive assumptions. It does not establish finite-sample Walker returns or compare with uniform flips at matched accuracy.
- **C3 — does not touch.**

The result prevents a categorical statement that all near-boundary noise is harmful, but it also cannot justify calling the A80 condition harmless.
