# Skalse et al. 2023 — Invariance / partial identifiability

**Citation:** Skalse, Farrugia-Roberts, Russell, Abate, Gleave. *Invariance in Policy Optimisation and Partial Identifiability in Reward Learning.* ICML 2023 (PMLR 202). arXiv:2203.07475.  
**PDF:** `pdfs/skalse2023.pdf` (PMLR proceedings; full-read).  
**Quality:** trust.

## Setting

Finite MDPs; reward learning from infinite-data limits of expert demonstrations, evaluative feedback, and **trajectory comparisons**. Characterizes *invariance partitions*: which reward transformations leave a data source unchanged, and which leave a downstream application (esp. policy optimisation) unchanged.

## Exact claims (paper’s)

1. Preferences / trajectory comparisons identify rewards only up to a stated invariance class (potential shaping and related transformations that preserve preference orderings over trajectories) — §3.3.
2. Policy optimisation applications tolerate some of those invariances (Ng et al.–style potential shaping) and fail under others — §3.1–3.2 and comparison framework §2.
3. Different data sources have different invariance partitions; combining sources can shrink ambiguity — §1 related work + framework.

Reusable theorems (by paper numbering; PMLR PDF):
- **Thm 3.1 / 3.2-class results:** optimal / Boltzmann / maxent policies determine R only up to stated transformations (S′-redistribution, potential shaping variants, positive scaling, etc.).
- **Trajectory comparison invariances (§3.3):** infinite preference data cannot distinguish rewards that induce identical pairwise preference distributions over trajectories.

## Overlap with our C1 / C2 / C3

| Claim | Overlap | Quote / locus |
|-------|---------|---------------|
| **C1** closed-loop drift into unchecked subspace under windowed on-policy queries | **partial** | Static partial identifiability of preferences is exactly their subject: “two reward functions may induce exactly the same preferences over trajectories; in that case, no amount of preference data can distinguish them” (p.1 / Abstract). They do **not** analyze the closed loop where the policy’s windowed queries shrink coverage along the improvement direction. |
| **C2** κ unchecked-gain share | **none** | No label-free diagnostic of unchecked proxy gain along policy movement. |
| **C3** query steering toward drift / unchecked direction | **none** | Data-source selection advice only; no online query acquisition tied to policy drift. |

## What we must cite / not reinvent

- Cite for **static** preference non-identifiability (supports T1 narrative).
- Do **not** claim the static lemma as novel relative to Skalse’s invariance catalogue.
- Their setting is infinite-data / fixed data sources — opposite of our finite, sliding-window, closed-loop PEBBLE dynamics.
