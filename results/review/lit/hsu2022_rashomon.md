# Hsu & Calmon 2022 — Rashomon Capacity

**Citation:** Hsiang Hsu, Flavio P. Calmon. *Rashomon Capacity: A Metric for Predictive Multiplicity in Classification.* NeurIPS 2022. Proceedings file `ba4caa85ecdcafbf9102ab8ec384182d`.  
**PDF:** `pdfs/hsu2022_rashomon_neurips.pdf` (full main text, 14 pages).  
**Quality:** trust. NeurIPS; definition, axiomatic properties, and a computable estimator.  
**ID warning:** arXiv:2202.07052 is a *different* paper (Tuddenham, Prügel-Bennett & Hare, gradient orthogonalisation). Do not cite that id for this work. This note uses the NeurIPS PDF.

## Exact claims

1. Predictive multiplicity: models with “statistically indistinguishable performances assign conflicting predictions to individual samples” (Abstract, p. 1).
2. A predictive-multiplicity metric \(m\) on sets of score vectors in the simplex must satisfy four axioms: range in \([1,c]\), equals 1 iff the set has at most one score, equals \(c\) iff all corners are present, and is monotone under inclusion (Definition 1, p. 5).
3. **Rashomon Capacity** of a sample \(x_i\) is \(m_C(x_i)=2^{C(M_\varepsilon(x_i))}\), where \(C\) is the channel capacity of the set of probabilistic predictions assigned to \(x_i\) by models in the Rashomon set (Definition 2, p. 6).
4. The Rashomon parameter can be set from a reference empirical-risk minimizer as \(\varepsilon=\hat L(h_{\theta^\star})+\varepsilon'\) (p. 7). Exploring the set by random seeds underestimates score variation relative to an adversarial-weight perturbation that *maximizes* score disagreement inside the set (p. 9).
5. On UCI Adult, COMPAS, HSLS, and CIFAR-10, models with indistinguishable test loss still have non-zero Rashomon Capacity on a non-trivial fraction of samples (p. 9).

## Setting and method

Probabilistic classification. The Rashomon set is a loss ball in a hypothesis class. Capacity is estimated by sampling or by adversarial weight perturbation, then by a small convex capacity computation on the resulting score vectors. Reported at the sample level, before deployment. No RL.

## Overlap with A, B, C, and memorization

| Question | Overlap | Quote / locus |
|----------|---------|----------------|
| **A** | **none** | No preferences, no on-policy window, no progress direction. |
| **B** | **partial** | Closest formal cousin of χ: a number, for each input, of how much near-optimal models disagree on that input’s score, with the disagreement set defined by a loss tolerance. They write that random retraining is a weak probe and that an adversary aimed at score variation finds more (p. 9). They do **not** constrain the adversary by Bradley–Terry likelihood on stored pairs, do not rank episodes, and do not ask whether a reward is safe to freeze. Capacity is a channel capacity in \([1,c]\), not \(1-\tau\) on episode order. |
| **C** | **none** | Mitigation sketch is “dropout ensemble and model selection” in the related Chen et al. line they cite (broader impacts, p. 10), not a neutral policy constraint. |
| **Memorization** | **none** | No flipped labels. |

## What we must cite / not reinvent

Cite Rashomon Capacity if χ is motivated as “how much can equally good models move the score that the decision uses.” State the delta in one sentence: χ is the episode-ranking diameter of the *preference* gauge set along the *advantage*, at the freeze, not the channel capacity of class probabilities.
