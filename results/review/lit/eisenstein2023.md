# Eisenstein et al. 2023/2024 — Helping or Herding?

**Citation:** Jacob Eisenstein, Chirag Nagpal, Alekh Agarwal, Ahmad Beirami, Alex D’Amour, and coauthors. *Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking.* COLM 2024. arXiv:2312.09244v3 (16 Aug 2024).  
**PDF:** `pdfs/eisenstein2023.pdf` (full main text, 24 pages of content).  
**Quality:** trust. COLM; the herding claim is demonstrated on their own RLHF runs, with the limitation stated in the paper.

## Exact claims

1. “reward models are underspecified: reward models that perform similarly in-distribution can yield very different rewards when used in alignment, due to distribution shift” (Abstract, p. 1).
2. “alignment to one reward model does not improve reward as measured by another reward model trained on the same data” (Abstract, p. 1). They report three linked observations: similar in-distribution accuracy, policies that are tuned to the particular RM that trained them, and rising RM disagreement during alignment (p. 3).
3. Ensembles, especially those that differ in the *pretraining* seed rather than only the finetune seed, reduce overoptimization relative to a single RM, at training time (RL) and at inference time (reranking) (Abstract, p. 1; §4).
4. Ensembles do not eliminate hacking: “for many reward hacks, all members of the ensemble agree, making the ensemble as vulnerable as its constituents” (p. 10). Qualitative hacks that survive the ensemble include list-formatted answers, length, and numeral rate, which move far from the preference-data conditional statistics (Figure 7, p. 10).
5. They explicitly contrast with Coste et al. (2023), who argue ensembles effectively mitigate hacking. Eisenstein et al. say the shared-error case remains (p. 3).

## Setting and method

LLM RLHF. Reward models finetuned on dialogue helpfulness (Bai et al.), summarization quality (Stiennon et al.), and grounding/NLI. Ensemble reward is an aggregate (median and variants) of member scores. Evaluation is gold-RM or preference-label statistics on aligned outputs, plus qualitative hack features. Not PEBBLE, not Walker, not a freeze.

## Overlap with A, B, C, and memorization

| Question | Overlap | Quote / locus |
|----------|---------|----------------|
| **A** | **partial** | Same headline phenomenon: in-distribution RM agreement, divergent rewards once the policy moves. Their stated cause is “distribution shift” during alignment (Abstract, p. 1). Claim A’s pair was selected because visitation did *not* separate the seeds; the unidentified direction is the common mode of on-policy pairs. Eisenstein et al. do not analyze segment differences, Fisher information, or a progress direction. |
| **B** | **partial, and it argues against the obvious detector** | Cross-member disagreement is their signal that underspecification is being exploited (p. 3). Herding is the negative result: agreement is not evidence the reward is safe (p. 10). χ is built to look for the direction members need not disagree on. They do not define that search, and they do not score episode reorderings under a likelihood constraint. |
| **C** | **none** | The intervention is an ensemble aggregate, which is a cheap pessimistic/robust summary of several fits. It is not a constraint that a later policy update have zero expected change along one unidentified direction. |
| **Memorization** | **none** | No flipped-label analysis. Shared errors are discussed as lack of ensemble diversity under shift. |

## What we must cite / not reinvent

Cite for herding: an ensemble trained on one preference set can be wrong together, so ensemble variance is the wrong safety test. Do not cite them as having identified on-policy common-mode cancellation.
