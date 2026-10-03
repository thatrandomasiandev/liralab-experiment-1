# Pappu, Porter, Shumailov & Hayes 2024 — Measuring memorization in RLHF for code completion

**Citation:** Aneesh Pappu, Billy Porter, Ilia Shumailov, Jamie Hayes. *Measuring memorization in RLHF for code completion.* arXiv:2406.11715v2 (17 Jun 2024). Authors from the arXiv abs page.  
**Read depth:** abstract only. The title matched the memorization search; the abstract shows a different object, so this is a screen, not a full-read note.  
**Quality:** unrated.

## What the abstract claims

RLHF, DPO, and \(\Psi\)PO can surface memorization of training data through the alignment pipeline. The stated risk is privacy: user data memorized during alignment and later regurgitated. The domain is code completion.

## Overlap

| Question | Overlap |
|----------|---------|
| **A, B, C** | **none** |
| **Memorization question** | **none** for flipped preference labels. Adjacent only in vocabulary. Their memorization is the policy repeating training strings. Plan B is the reward model reproducing a flipped comparison and placing that error on the policy’s progress direction. |

Do not hang a stronger claim on this paper until the PDF is read.
