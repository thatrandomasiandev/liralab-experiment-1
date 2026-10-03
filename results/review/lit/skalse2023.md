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

## Overlap with gauge claims A / B / C / memorization (2026-10-03)

Re-read against `results/GAUGE_NEUTRAL_CASE.md`. Page cites are the PMLR/arXiv PDF in `pdfs/skalse2023.pdf`.

| Question | Overlap | Quote / locus |
|----------|---------|----------------|
| **A** progress direction weakly identified by on-policy pairs | **partial** | “two reward functions may induce exactly the same preferences over trajectories; in that case, no amount of preference data can distinguish them” (p. 1). Theorems 3.8–3.11 (pp. 7–8) give the invariances of noisy and noiseless trajectory comparisons (masks of impossible transitions, \(k\)-initial potential shaping, positive scaling). They explicitly do not characterize restricted comparisons, “such as, for example, a minimum and maximum length of the trajectories” (discussion, p. 9). A sliding window of one policy is that missing restriction. They never isolate the policy’s improvement direction. |
| **B** χ | **none** | Invariance partitions are not a scalar on one fitted reward and one policy’s episodes. |
| **C** neutral update | **partial as a target, none as a method** | Section 3.1–3.2 catalogue which reward transformations policy optimisation tolerates (potential shaping, \(S'\)-redistribution). They do not add a constraint that an update have zero change along the unidentified direction the data leave free. Tolerating shaping is not the same as refusing to climb an arbitrary completion of a flat direction. |
| **Memorization** | **none** | Infinite-data identifiability. No labels to memorize. |
