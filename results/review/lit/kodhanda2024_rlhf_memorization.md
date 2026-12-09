# Kodhanda et al. 2024 — Measuring memorization in RLHF for code completion

**Citation:** From the arXiv abstract page for arXiv:2406.11715v2 (17 Jun 2024), *Measuring memorization in RLHF for code completion.* I did not download the PDF. This note is an abstract-level screen, marked as such, because the title matched the memorization search and the abstract was enough to see that it is a different object.  
**Quality:** not rated from a full read. Do not treat the abstract as a full note.

## What the abstract claims

RLHF, DPO, and \(\Psi\)PO can surface memorization of *training data* through the alignment pipeline. The stated risk is privacy: user data memorized during alignment and later regurgitated. The phases they discuss are the usual code-completion alignment stack, not a reward model’s fit to flipped pairwise labels.

## Overlap

| Question | Overlap |
|----------|---------|
| **A, B, C** | **none** |
| **Memorization question** | **none** for flipped preference labels. **Adjacent** only: the word “memorization” applied to RLHF. Their memorization is the policy repeating training strings. Plan B is the reward model reproducing a flipped comparison and placing that error on the policy’s progress direction. |

No further claim should be hung on this paper until the PDF is read.
