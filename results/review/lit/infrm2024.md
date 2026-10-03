# Miao, Zhang, Ding, Bao, Zhang & Tao 2024 — InfoRM

**Citation:** Yuchun Miao, Sen Zhang, Liang Ding, Rong Bao, Lefei Zhang, Dacheng Tao. *InfoRM: Mitigating Reward Hacking in RLHF via Information-Theoretic Reward Modeling.* arXiv:2402.09345v5 (1 Nov 2024). Wuhan / Sydney / Fudan / NTU. No venue printed on the PDF I used.  
**PDF:** `pdfs/infrm2024.pdf`. Read the abstract, the method overview, and the CSI construction (p. 9). Appendix sweeps were not re-analyzed.  
**Quality:** provisional. CSI is a concrete detector with a stated procedure; the paper is an LLM RLHF methods paper, and I have not confirmed a refereed version.

## Exact claims

1. Reward hacking here is “reward misgeneralization, where reward models compute reward using spurious features that are irrelevant to human preferences” (Abstract, p. 1).
2. InfoRM trains the RM with a variational information-bottleneck objective “to filter out irrelevant information” (Abstract, p. 1).
3. They “identify a correlation between overoptimization and outliers in the IB latent space” and define the **Cluster Separation Index (CSI)** as a detector (Abstract, p. 1). Computation (p. 9): cluster RLHF outputs in that latent space, then quantify separation among clusters. CSI is used to guide later mitigation, not as a pre-registered freeze test.
4. Experiments cover RM scales 70M, 440M, 1.4B, and 7B (Abstract, p. 1).

## Setting and method

LLM RLHF with their bottleneck reward model. CSI is computed on the policy’s generations *during* RLHF, in InfoRM’s latent space. It is not defined for an arbitrary ensemble RM, and it does not search a set of preference-feasible rewards.

## Overlap with A, B, C, and memorization

| Question | Overlap | Quote / locus |
|----------|---------|----------------|
| **A** | **none** | Spurious features in an IB latent space are not the common mode of on-policy segment pairs. |
| **B** | **partial** | CSI is a real “is optimization going bad?” statistic that does not require a second human labeling pass (p. 9). It requires their RM, it fires on policy outputs after optimization has started, and it measures cluster geometry rather than whether equally likely rewards reorder episodes. A reward can be unsafe to freeze, in the gauge sense, before any of those clusters exist. |
| **C** | **none** | The bottleneck is a training penalty on the RM. It is not a neutral constraint on the policy. |
| **Memorization** | **none** | Spurious features are not identified as memorized flips. |

## What we must cite / not reinvent

If a reviewer says “just detect overoptimization,” InfoRM/CSI is the citation. χ is earlier (freeze, before the 310k-step climb) and is about identifiability of the ranking, not about latent outliers of one bottleneck model.
