# Novelty verdict — null-space drift (C1 / C2 / C3)

**Date:** 2026-09-28  
**Agent:** Literature (B)  
**Sources:** full PDF reads in `results/review/lit/*.md`; search trail in `SEARCH_LOG.md`.  
**Rule:** lead with pre-emption; do not soften.

---

## (1) Full pre-emption — FIRST

**No contribution among C1–C3 is fully pre-empted by any single paper.**

| Ours | Fully pre-empted? | Closest owner |
|------|-------------------|---------------|
| **C1** mechanism (closed-loop drift into unchecked preference subspace under *windowed on-policy* queries) | **No** | Skalse (static ID); Zhu (Σ_D); Fluri (error–regret via shift); QPA (query–policy geometry, opposite prescription); Wolf (iterated LLM overopt empirics) — none state or prove the PEBBLE-window self-reinforcing D⊥ walk |
| **C2** label-free κ (unchecked-gain share) | **No** | Zhu’s \(\|v\|_{\Sigma_D^{-1}}\) is related *width*, not share of *proxy increase* along policy movement; Karwowski/EvalStop need true/proxy or world eval |
| **C3** query steering toward drift / unchecked direction | **No** | PreferenceEKF/PEBBLE = InfoGain/disagreement; QPA = on-policy hug; DAPPER/PBRR = policy-to-policy / proxy-vs-ref with different scores; SENIOR = motion distinction |

**However — partial pre-emption that kills a claimed lemma:**

- The **static** last-layer / linear fact in plan §3.1 (“preferences only constrain differences”; soft \(U\)) is **fully known** (Zhu Thm 1.1 / Lemma 3.1; Skalse preference invariances). Selling T1 as novel = desk-reject risk (O7).

---

## (2) What is still new

Ownable delta, if Phase 1 κ kill-test and theory/sim land:

1. **Dynamic claim (C1 / T2):** Under policy improvement on \(\hat r\) with *sliding-window same-policy* pairwise queries, the improvement direction \(m\) is systematically weakly checked (shared components cancel in \(\Delta g\)), so unchecked gain can self-reinforce — explaining matched held-out accuracy with divergent returns **without requiring large visitation shift**.
2. **Operational diagnostic (C2):** \(\kappa_t = (w^\top U m)/(w^\top m)\) as a **label-free, GT-free** early indicator from preference buffer + episode archive.
3. **Direction-targeted queries (C3):** Spend budget on pairs scored by \(|\langle\Delta g, Um\rangle|\) (current window × archive), distinct from InfoGain / disagreement / QPA on-policy sampling / DAPPER discriminability.

Package = mechanism + measure + matched fix. No prior paper owns the package.

---

## (3) What must be reworded

| Plan wording | Required rewrite |
|--------------|------------------|
| “Lemma (last-layer null space)” as contribution | **Cite Zhu (and Skalse).** Frame as *re-statement* for PEBBLE last layer / NTK features. Soft \(U=\tau(F+\tau I)^{-1}\) = Gaussian BT / Laplace **posterior variance** / \(\Sigma_D^{-1}\) confidence width — **not new**. |
| “Static fact is known in spirit” (plan §3.1) | Upgrade to: **static fact is established theory**; novelty starts at closed loop + κ + steer. |
| Checked-reward relabeling (§5.2) alone | **Least novel** (ensemble LCB / pessimism / Zhu pessimistic MLE). Keep as optional; do not lead. |
| “Null-space” branding | Soften to “unchecked / weakly covered preference directions” (O26); reserve exact nullity for linear toy. |

---

## (4) O30 — PreferenceEKF (Zhou & Bıyık 2026, same lab)

**Verdict: COMPLEMENT** (not conflict). Optional **implementation merge** only.

| Axis | PreferenceEKF | Ours |
|------|---------------|------|
| Loop | Offline pool active learning → IQL | Online PEBBLE SAC + windowed queries |
| Uncertainty use | InfoGain / disagreement acquisition | Soft \(U\) inside κ and drift score |
| Claim | Scalable subspace EKF for NN RM posteriors | Closed-loop unchecked-gain mechanism + diagnostic + steer |

**Actions:** Cite early; credit subspace Bayesian filtering; **do not** claim \(U\) or EKF inference; propose PreferenceEKF as drop-in posterior for \(U\) if collaborating. Do not merge paper titles/claims without PI OK.

Detail: `lit/zhou2026_preferenceekf.md`.

---

## (5) O31 — Steering vs info-gain / disagreement

**Verdict: steer is DISTINCT in objective; not yet distinct in proven empirics.**

| Method | Selection score |
|--------|-----------------|
| PEBBLE disagreement / entropy | Ensemble variance or trajectory entropy of candidate pairs |
| PreferenceEKF InfoGain | \(I(y; \theta \mid Q)\) via posterior samples |
| QPA | Restrict candidates to near-\(d^\pi\) (recency) |
| DAPPER | Preference discriminability across policies |
| **Our steer** | \(|\langle \Delta g, U m\rangle|\) — coverage of **policy movement’s unchecked component**, typically requiring **cross-time** archive pairs |

Info-gain maximises average uncertainty reduction; it need not prefer pairs that span \(m\). Disagreement can fire on irrelevant off-policy or within-window axes. **Equal-budget bake-off** (steer vs `feed_type=1` disagreement vs random vs audits-only) remains mandatory before claiming method gains (O9/O31).

---

## (6) Recommended intro positioning paragraph

> Pairwise preference losses identify a reward model only through segment *differences*, so estimation error is controlled in the semi-norm induced by the empirical covariance \(\Sigma_D\) of those differences (Zhu, Jordan & Jiao, 2023); equivalently, preferences leave a soft null space of weakly checked directions (Skalse et al., 2023). Separately, low preference error does not imply low regret once a policy is optimised (Fluri et al., 2025; Gao et al., 2023), and online PbRL work has debated whether queries should hug the current policy (Hu et al., 2024, QPA) or diversify across policies (Kadokawa et al., DAPPER). We study a failure mode that sits in the gap: when both segments of each query are drawn from a *sliding window of the same evolving policy*—as in PEBBLE—shared behavioral drift cancels in \(\Delta g\), so the direction of policy improvement can remain unchecked even while held-out pairwise accuracy stays high. We call the resulting self-reinforcing climb of proxy reward along that direction *null-space drift* (more precisely, unchecked-gain drift). Concurrent subspace Bayesian preference learning in our lab (Zhou & Bıyık, 2026, PreferenceEKF) supplies a scalable posterior for the soft uncheckedness operator; we do not claim that operator. Our contributions are (i) the closed-loop mechanism and a linear-model separation, (ii) a label-free diagnostic \(\kappa\) for the share of proxy gain attributable to unchecked directions, and (iii) query steering that spends budget on pairs spanning that direction—contrasted with information-gain and disagreement sampling.

---

## Delta table (quick)

| Paper | C1 | C2 | C3 |
|-------|----|----|-----|
| Skalse 2023 | partial (static) | none | none |
| Zhu 2023 | **full static / none dynamic** | partial (width≠κ) | partial (diff. score) |
| Wolf 2025 | partial (phenomenon) | none | none |
| Fluri 2024/25 | partial (error–regret) | none | none |
| Karwowski 2023 | partial (Goodhart) | none | none |
| QPA 2024 | partial (opposite Rx) | none | partial (conflict) |
| DAPPER | partial | none | partial |
| RIME 2024 | none | none | none |
| PBRR | none | none | partial (query type) |
| EvalStop | none | none | none |
| PreferenceEKF | none | none | partial (InfoGain) |
| ReCouPLe | none | none | none |
| PEBBLE / B-Pref | substrate | — | baseline |
| Xiong 2024 | partial (opp. framing) | none | partial |
| OCRM 2025 | partial | none | none |
| SENIOR 2025 | none | none | partial |

---

## Bottom line for Josh

**Ship the paper as mechanism + κ + drift-steer; demote static math to citation.** Same-lab PreferenceEKF is a complement, not a scoop. QPA is the narrative foil (on-policy hug vs cross-time cover). Nothing found fully owns C1–C3; the static lemma is not ours.
