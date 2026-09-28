# Karwowski et al. 2023 — Goodhart’s law in RL

**Citation:** Karwowski, Hayman, Bai, Kiendlhofer, Griffin, Skalse. *Goodhart’s Law in Reinforcement Learning.* arXiv:2310.09144.  
**PDF:** `pdfs/karwowski2023.pdf` (full-read).  
**Quality:** trust (theory + controlled empirics).

## Setting

Proxy reward misspecification in MDPs. Quantifies Goodhart: past a critical optimisation level, proxy↑ while true↓. Geometric account in MDPs; **optimal early stopping** given knowledge of the proxy–true gap; worst-case training under reward uncertainty.

## Exact claims

1. Empirically, imperfect proxies exhibit Goodhart curves across environments.
2. Geometric explanation for why over-optimisation of a proxy yields true-objective decline.
3. Optimal early-stopping rule with regret bounds **when the proxy–true relationship is known / estimable**.
4. Maximin training method under uncertainty about true reward.

## Overlap with our C1 / C2 / C3

| Claim | Overlap | Notes |
|-------|---------|-------|
| **C1** | **partial** | Same failure shape (proxy/true divergence under optimisation). Cause = proxy misspecification + optimisation pressure, **not** preference-query null space under closed-loop PbRL. |
| **C2** | **none** | Stopping needs proxy–true gap; our κ is label-/GT-free from preferences + archives. |
| **C3** | **none** | Early stop / maximin — not query steering. |

## Role in our paper

Baseline / citation for overoptimisation curves and early stopping (EvalStop/Karwowski-style). Contrast: we try to *measure* the relevant gap from preference coverage alone and *fix* via queries rather than only stop.
