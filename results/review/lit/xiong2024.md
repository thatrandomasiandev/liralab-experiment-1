# Xiong et al. 2024 — Iterative preference learning (online RLHF theory)

**Citation:** Xiong et al. *Iterative Preference Learning from Human Feedback: Bridging Theory and Practice for RLHF under KL-constraint.* ICML 2024. arXiv:2312.11456.  
**PDF:** `pdfs/xiong2024_online_rlhf.pdf` (full-read).  
**Quality:** trust. Logged as close hit (search Q7).

## Setting

Reverse-KL regularised contextual bandit for LLM RLHF. Offline (pessimism), online / hybrid (batch exploration with **optimistic enhancer** maximising uncertainty / information ratio).

## Exact claims

1. Offline RLHF needs pessimism + coverage of comparator.
2. Online iterative collection with exploration removes / weakens offline coverage assumptions.
3. Practical algorithms: iterative DPO-style online updates; multi-step rejection sampling offline.

## Overlap with our C1 / C2 / C3

| Claim | Overlap | Notes |
|-------|---------|-------|
| **C1** | **partial opposite framing** | They treat on-policy / online data as *fixing* coverage. We argue a *particular* on-policy scheme (within-window pairs) can *preserve* a coverage hole along \(m\). Compatible if “online” includes exploratory / cross-policy pairs; tension if online = only current-policy vs current-policy. |
| **C2** | **none** | |
| **C3** | **partial** | Optimism maximises uncertainty for exploration — closer to InfoGain than to \(Um\)-aligned steer. |

## Cite as

Optimism/pessimism + coverage theory for online RLHF. Distinguish our PbRL continuous-control window pathology.
