# Hu et al. 2024 — QPA (Query–Policy Misalignment)

**Citation:** Hu, Li, Zhan, Jia, Zhang. *Query-Policy Misalignment in Preference-Based Reinforcement Learning.* ICLR 2024. arXiv:2305.17400.  
**PDF:** `pdfs/hu2023_qpa.pdf` (full-read).  
**Quality:** trust. Built on PEBBLE/B-Pref stack.

## Setting

Online PbRL (SAC + preference RM). Critique of disagreement / entropy / mutual-information query selection that improves *global* RM quality but picks segments off the current policy’s visitation \(d^\pi\).

## Exact claims

1. **Query–policy misalignment:** Informative queries for global RM accuracy can be irrelevant to current policy learning → poor feedback efficiency.
2. **QPA fix:** Restrict queries to recent / near-on-policy segments + hybrid experience replay so Q updates concentrate where preferences were just labeled.
3. Large empirical gains on Meta-World / DMControl within PEBBLE-like code.

## Overlap with our C1 / C2 / C3

| Claim | Overlap | Notes |
|-------|---------|-------|
| **C1** | **partial — opposite diagnosis** | QPA says queries are *too off-policy* (global uncertainty). We say PEBBLE’s *windowed on-policy* queries create a blind spot along the policy’s travel direction (differences within the window cancel shared drift). Both are about query–policy geometry; mechanisms conflict. |
| **C2** | **none** | No κ / unchecked-gain diagnostic. |
| **C3** | **partial — conflicting prescription** | QPA steers queries *onto* \(d^\pi\). We deliberately add **cross-time / archive** pairs spanning \(m\) (current vs older), i.e. *breaking* pure within-window on-policy sampling. Must cite and contrast in intro. |

## Critical positioning sentence

QPA argues preference budget should hug the current policy; null-space drift argues that *only* hugging the current window leaves the improvement direction unchecked — so a fraction of budget must compare current vs past.
