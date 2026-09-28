# Fluri et al. 2024/2025 — Perils of optimizing learned reward functions

**Citation:** Fluri, Lang, Abate, Forré, Krueger, Skalse. *The Perils of Optimizing Learned Reward Functions: Low Training Error Does Not Guarantee Low Regret.* ICML 2025 (PMLR 267); arXiv:2406.15753.  
**PDF:** `pdfs/fluri2024.pdf` (full-read).  
**Quality:** trust.

## Setting

Reward models trained by supervised learning (incl. preferences); then policies optimised on the learned reward. Formalises **error–regret mismatch**: low expected test error on the training distribution can coexist with high true regret after policy optimisation, primarily via **distributional shift** into poorly covered regions.

## Exact claims (selected)

1. **Thm 3.1–3.2:** As expected error → 0, worst-case regret → 0 (sufficiently accurate RM is safe).
2. **Thm 3.3:** For any ε>0, if a data distribution has low coverage of some bad policy, there exists a reward model with expected error ≤ε whose optimal policy has large regret.
3. **Thm 3.4–3.5:** Characterise *safe* data distributions via linear coverage constraints; with many independent bad policies, every distribution can be unsafe.
4. Regularisation (incl. KL-RLHF) does not principledly fix this (Thm 4.1–4.2; Thm 6.1 for contextual-bandit RLHF).

## Overlap with our C1 / C2 / C3

| Claim | Overlap | Notes |
|-------|---------|-------|
| **C1** | **partial** | Shares “low preference error ≠ safe for RL.” Their mechanism is **shift into low-coverage regions**. Our Exp1 freeze probe argues failure can occur **without** large visitation shift; we name a specific closed-loop cause (windowed queries → unchecked \(m\)). Fluri does not analyze sliding-window on-policy query geometry. |
| **C2** | **none** | No κ; safety characterised via coverage of bad policies, not unchecked-gain share. |
| **C3** | **none** | No query-steering method; implications for collecting covering data, not drift-spanning acquisition. |

## Cite as

Error–regret mismatch / coverage necessity. Explicitly contrast: we target the *query-induced* unchecked direction even when state visitation looks similar (matched-accuracy pair).
