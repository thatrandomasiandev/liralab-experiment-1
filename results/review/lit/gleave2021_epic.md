# Gleave et al. 2021 — EPIC

**Citation:** Adam Gleave, Michael Dennis, Shane Legg, Stuart Russell, Jan Leike. *Quantifying Differences in Reward Functions.* ICLR 2021. arXiv:2006.13900.  
**PDF:** `pdfs/gleave2021_epic.pdf` (main text; appendix proofs not re-derived).  
**Quality:** trust. ICLR; the pseudometric and the regret bound are the parts that matter here.

## Exact claims

1. EPIC (Equivalent-Policy Invariant Comparison) “canonicalizes the reward functions’ potential-based shaping, then takes the correlation between the canonical rewards over a coverage distribution \(D\)” (p. 2).
2. The canonically shaped reward (Definition 4.1, p. 4) is
   \(C_{D_S,D_A}(R)(s,a,s') = R(s,a,s') + \mathbb{E}[\gamma R(s',A,S') - R(s,A,S') - \gamma R(S,A,S')]\),
   which cancels potential shaping and centers the reward (Proposition 4.2, p. 4).
3. Pearson correlation of the canonical rewards is invariant to positive scale. Theorem 4.9 bounds the regret of acting under one reward when the other is the true reward, including under different transition dynamics (pp. 2 and 5).
4. They state the IRL non-uniqueness fact as background: “many different reward functions lead to the same demonstrations” (p. 2). EPIC is a distance between reward functions, not a characterization of which rewards the data cannot separate.

## Setting and method

Tabular and continuous-control reward functions, including learned rewards. The coverage distribution is chosen by the analyst (often random-policy rollouts). EPIC needs both reward functions in hand. It does not use preference labels at evaluation time, and it does not train a policy in order to compute the distance. Low EPIC distance to the *true* reward is what predicts low regret in their experiments (p. 2).

## Overlap with A, B, C, and memorization

| Question | Overlap | Quote / locus |
|----------|---------|----------------|
| **A** | **none** on the mechanism | Potential shaping is one invariance of optimal policies (Ng et al., which they remove). They do not claim that on-policy preference queries leave the progress direction unidentified. |
| **B** | **none** | EPIC compares two given rewards after canonicalization. χ does not have a second reward and does not have the true reward. A small EPIC distance to truth would be a validation metric we are not allowed to put inside the detector. Canonicalization removes shaping; it does not measure the diameter of the preference-likelihood set. |
| **C** | **none** | No policy-update constraint. Using EPIC inside training would require a reference reward. |
| **Memorization** | **none** | |

## What we must cite / not reinvent

Cite EPIC as the standard way to compare rewards up to shaping and scale, and as evidence that reward distance (when truth is available) tracks regret. Do not describe χ as a canonicalization, and do not claim a regret bound of EPIC’s type: χ is deliberately not a distance to the true reward.
