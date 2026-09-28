# Lee et al. 2021 — PEBBLE

**Citation:** Lee, Smith, Abbeel. *PEBBLE: Feedback-Efficient Interactive Reinforcement Learning via Relabeling Experience and Unsupervised Pre-training.* ICML 2021. arXiv:2106.05091.  
**PDF:** `pdfs/lee2021_pebble.pdf` (full-read).  
**Quality:** trust. **Our base algorithm.**

## Setting

Off-policy SAC + Bradley–Terry reward model; unsupervised entropy pretraining; **relabel** replay with updated RM; query selection: uniform, ensemble disagreement, or entropy-based sampling from a buffer of recent trajectories.

## Exact claims

1. Unsupervised pretraining + experience relabeling yields large feedback-efficiency gains.
2. Ensemble disagreement / entropy sampling help select informative pairs among candidates.
3. Can mitigate some reward exploitation relative to non-pretrained baselines in their experiments.

## Overlap / implications for us

| Claim | Overlap | Notes |
|-------|---------|-------|
| **C1** | **implements the vulnerable loop** | PEBBLE’s `get_queries` from recent episodes is exactly the windowed on-policy query scheme our mechanism criticises. Paper does not analyse null space of segment differences. |
| **C2** | **none** | |
| **C3** | **baseline for O31** | `feed_type` disagreement/entropy = info-/uncertainty-oriented selection. Our steer must beat this at equal budget (O31 / method pilot). |

## Non-novelty

We do not claim PEBBLE; we diagnose a failure mode *of* PEBBLE-style query windows and propose a patch.
