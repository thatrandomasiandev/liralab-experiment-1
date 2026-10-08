# Verhoeven, Mishra & Shutova 2026 — What do Reward Models Memorize?

**Citation:** Ivo Verhoeven, Pushkar Mishra, Ekaterina Shutova. *What do Reward Models Memorize?* arXiv:2607.24484v1 (27 Jul 2026). ILLC, Amsterdam / Google DeepMind. No venue on the PDF.  
**PDF:** `pdfs/rm_memorize2026.pdf` (full main text).  
**Quality:** provisional. Counterfactual-memorization estimates on two human preference corpora are a real measurement; there is no downstream RL loop and no injected label flips.

## Exact claims

1. They measure **counterfactual memorization** of preference pairs: the change in the RM’s preference probability when a pair is included versus excluded from training (Figure 1 caption, p. 2; Feldman 2020 / Zhang et al. 2023 definition, cited p. 2).
2. Three patterns from discriminative RM training (Abstract, p. 1, and the discussion on p. 8):
   - misallocated memorization onto easy, high-margin pairs, rather than onto low-margin pairs where memorization might help;
   - memorization of dataset-construction artifacts (response-model identity in PRISM; user collection wave in COMMUNITY);
   - overgeneralization of simple heuristic differences (length, compliance) on unseen pairs.
3. They conclude these patterns “draw into question the utility of such RMs” for safer chat models while the patterns remain (p. 2). They also say memorization is not automatically harmful in deep learning (p. 8); their claim is that *this* memorization is of non-causal correlates.
4. They do not claim that memorizing a flipped label moves reward along a policy’s progress direction, and they do not run PPO or SAC on the memorizing RM.

## Setting and method

LLM reward models on human preference datasets (PRISM, COMMUNITY). Memorization is an inclusion/exclusion difference on held pairs, then correlated with hand-specified features. No B-Pref Mistake teacher, no environment, no seed-level collapse of a policy.

## Overlap with A, B, C, and memorization

| Question | Overlap | Quote / locus |
|----------|---------|----------------|
| **A** | **none** | No policy, no on-policy query window. |
| **B** | **none** | Memorization magnitude is not a gauge-set diameter and is not a freeze test. |
| **C** | **none** | |
| **Memorization question** | **partial** | This is the closest paper on *what an RM memorizes*. The object is human preference pairs and dataset artifacts, not a known flipped label, and not the projection of that flip onto the direction the policy is moving. They do not link memorization to seed-to-seed divergence of downstream return at matched accuracy. |

## What we must cite / not reinvent

Cite if Plan B says “reward models memorize.” Say immediately that their memorization is counterfactual inclusion of human pairs and shortcut features. The LIRALab question is narrower: whether reproduced Mistake flips lie on \(\hat m\), and whether that projection separates the collapsing seed from the others.

## Flip-claim audit (2026-10-07)

**URL:** https://arxiv.org/abs/2607.24484  
**Read:** 2026-10-07; full main text, abstract, Figure 1, and discussion.

The paper measures counterfactual memorization of ordinary human preference pairs. Memorization is concentrated on easy, high-margin pairs and dataset artifacts. It does not inject known flips, train a downstream policy, or compare noise geometries.

- **C1 — partial conceptual precedent only.** It establishes reward-model memorization, not reproduction of planted wrong comparisons.
- **C2 — partial contradiction to a simple story.** Memorization is not confined to near-tie examples.
- **C3 — does not touch.**
