# Rezk et al. 2025/26 — The Reward Model Selection Crisis

**Citation:** Fady Rezk, Yuangang Pan, Chuan-Sheng Foo, Xun Xu, Nancy F. Chen, Henry Gouk, Timothy Hospedales. *The Reward Model Selection Crisis in Personalized Alignment.* arXiv:2512.23067v2 (7 Jan 2026). Edinburgh / A*STAR / Samsung. No venue on the PDF.  
**PDF:** `pdfs/rmcrisis2025.pdf` (full main text, 18 pages).  
**Quality:** provisional. The dissociation they measure is real inside their tables; the setting is personalized LLM alignment with reward-guided decoding, not online control.

## Exact claims

1. Personalized-alignment work “assume[s] that better reward models naturally translate to better policies.” They say that assumption breaks (p. 1).
2. “standard RM accuracy fails catastrophically as a selection criterion for deployment-ready personalized rewards” (p. 1).
3. They define **policy accuracy**: whether an LLM adapted by reward-guided decoding ranks the user’s preferred response above the dispreferred one. Upstream RM accuracy predicts policy accuracy only weakly, “Kendall’s \(\tau = 0.08\)–\(0.31\)” (p. 1), and on the TL;DR scale sweep Pearson \(r\) falls from 0.41 at 180M to 0.11 at 1.7B (table, p. 5 of the extracted text; printed with the TL;DR / SmolLM2 block).
4. A high-RM-accuracy personalized method can lose to a global RM or to in-context learning on the policy metric (p. 2 and the same table: LoRE RM accuracy 82.56 on TL;DR is not the policy-accuracy winner).
5. They treat this as a selection crisis for *which RM to deploy*, under pluralistic user preferences.

## Setting and method

Per-user preference data, personalized reward/ranking models, then reward-guided decoding rather than a long SAC run on a frozen RM. Datasets include TL;DR, PRISM, and Pref-LaMP. The policy metric still uses the user’s preference labels. It is not label-free, and it is not an episode-return ranking.

## Overlap with A, B, C, and memorization

| Question | Overlap | Quote / locus |
|----------|---------|----------------|
| **A** | **partial, phenomenon only** | “better preference ranking” does not select the RM that guides generation (p. 1). That is the same *kind* of dissociation as matched held-out accuracy with divergent returns. Their cause is personalization and reward-guided decoding of LLMs, not on-policy common-mode cancellation in a control loop. |
| **B** | **none** | Policy accuracy is a labeled check of the adapted LLM. χ is a label-free property of the reward model and the current episodes, computed before the long optimization. Using policy accuracy as the detector would spend the labels χ is designed not to need, and it would require the downstream adaptation χ is supposed to vet. |
| **C** | **none** | No policy-update constraint. The recommendation is to stop selecting RMs by accuracy. |
| **Memorization** | **none** | No flipped-label memorization. |

## What we must cite / not reinvent

Cite as concurrent evidence that preference accuracy is the wrong selection statistic for a reward model that will steer generation. Do not cite it as a mechanism for PEBBLE freezes, and do not treat policy accuracy as a substitute for χ.
