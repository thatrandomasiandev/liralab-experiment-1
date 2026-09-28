# Hwang et al. 2026 — ReCouPLe

**Citation:** Hwang, Korkmaz, Seita, Bıyık. *Causally Robust Reward Learning from Reason-Augmented Preference Feedback* (method: ReCouPLe). ICLR 2026. arXiv:2603.04861.  
**PDF:** `pdfs/hwang2026_recouple.pdf` (full-read).  
**Quality:** trust (ICLR; same lab — Bıyık).

## Setting

Pairwise preferences are information-poor → RMs latch onto **spurious correlating features** (Tien-style causal confusion). ReCouPLe adds **natural-language rationales** as causal projection axes in embedding space; loss aligns preference with the articulated reason; enables cross-task transfer when reasons share semantics.

## Exact claims

1. Preferences alone leave many causal explanations indistinguishable under distractors.
2. Short rationales supply the missing causal cue; ReCouPLe injects them as guiding axes.
3. Large gains vs baselines; transfer to novel tasks without new preferences when reasons reuse.

## Overlap with our C1 / C2 / C3

| Claim | Overlap | Notes |
|-------|---------|-------|
| **C1–C3** | **none** on query-coverage drift | Addresses **feature identity / causal confusion** via richer feedback modality, not unchecked subspace of on-policy BT differences. Complementary story: even with full coverage of differences, spurious features can remain; we study a different failure (coverage of the improvement direction). |

## Cite as

Same-lab / adjacent causal-confusion work; different axis (rationales vs coverage).
