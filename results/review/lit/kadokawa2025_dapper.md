# Kadokawa et al. — DAPPER (policy-to-policy preferences)

**Citation:** Kadokawa, Frey, Miki, Matsubara, Hutter. *DAPPER: Discriminability-Aware Policy-to-Policy Preference-Based Reinforcement Learning…* arXiv:2505.06357.  
**PDF:** `pdfs/kadokawa2025_dapper.pdf` (full-read).  
**Quality:** provisional (robotics venue / arXiv; strong empirics on legged robots).

## Setting

PbRL for quadruped skill acquisition. Single-policy within-trajectory comparisons suffer **policy bias** (low diversity → few discriminable queries). DAPPER trains **multiple policies from scratch** after each reward update and forms **policy-to-policy** queries scored by a learned **preference discriminability** model; jointly maximises preference reward and discriminability.

## Exact claims

1. Preference discriminability is a key metric for query efficiency.
2. Policy-to-policy queries from independently re-initialised policies increase diversity vs single-policy PEBBLE-style sampling.
3. Outperforms prior PbRL under hard discriminability conditions in sim + real.

## Overlap with our C1 / C2 / C3

| Claim | Overlap | Notes |
|-------|---------|-------|
| **C1** | **partial** | Recognises single-policy query pools are biased / low-diversity. Does **not** formalise unchecked subspace of BT differences or closed-loop drift into D⊥. |
| **C2** | **none** | Discriminability ≠ κ. |
| **C3** | **partial** | Same *query type family* (compare trajectories from different policies / generations). Selection score = discriminability for human ease, **not** \(|\langle\Delta g, Um\rangle|\) covering unchecked policy movement. |

## Cite as

Related policy-to-policy / cross-policy querying for efficiency. Distinguish: our Archive×current pairs are chosen to span the **unchecked gain direction**, not to maximise human discriminability alone.
