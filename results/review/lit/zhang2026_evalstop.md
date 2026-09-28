# Zhang et al. 2026 — EvalStop

**Citation:** Zhang, Sun, Zhao, Chu, Sarkani, Fossaceca. *EvalStop: Using World Feedback to Detect and Correct Reward Overoptimization in Multi-Tenant RLHF Platforms.* ICML 2026 (PMLR 306); arXiv:2606.04145.  
**PDF:** `pdfs/zhang2026_evalstop.pdf` (full-read).  
**Quality:** provisional (systems/scheduling paper; solid for its claim).

## Setting

Multi-tenant LLM fine-tuning cluster. Detect reward overoptimisation by monitoring **downstream eval** (world feedback): stop a job after **k consecutive eval declines**, free GPUs, keep best checkpoint. Discrete-event simulator eval.

## Exact claims

1. Training loss / proxy reward are bad scheduler signals during hacking (mono-improving).
2. EvalStop: k-drop detector as composable scheduling primitive.
3. High precision/recall on simulated hacking vs healthy RLHF; JCT and wasted-compute gains.

## Overlap with our C1 / C2 / C3

| Claim | Overlap | Notes |
|-------|---------|-------|
| **C1–C3** | **none** | Detection via world eval after the fact; no preference-geometry mechanism, no κ, no query steering. |
| Practical | **detection baseline** | E4 / O33: compare κ lead-time vs EvalStop-style k-drop on true-return curves. |

## Cite as

Systems early-stopping baseline for overoptimisation detection — not a novelty competitor.
