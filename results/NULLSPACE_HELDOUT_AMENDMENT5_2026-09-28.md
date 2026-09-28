# Amendment 5: co-primary held-out diagnostics \(M_{\mathrm{abs}}\) and \(M_{\mathrm{gated}}\)

**Date:** 2026-09-28  
**Parent amendments (locked, not edited):**  
`results/NULLSPACE_HELDOUT_AMENDMENT_2026-09-28.md` (`30d8fb0`);  
`results/NULLSPACE_HELDOUT_AMENDMENT2_2026-09-28.md` (`4a688f1`);  
`results/NULLSPACE_HELDOUT_AMENDMENT3_2026-09-28.md` (`1b6a5e1`);  
`results/NULLSPACE_HELDOUT_AMENDMENT4_2026-09-28.md` (`17336df`)  
**κ / \(M\) lineage:** Phase 1 amendment per-member defs; held-out \(M\) := member-mean ratio κ at last archive ≤ freeze (AMENDMENT / AMENDMENT2).  
**Why an amendment (not an edit):** committed prereg / amendment files must not be edited. This file **adds** co-primary diagnostics beside existing \(M\); it does not redefine \(M\).

---

## Data / peeking declarations (hard)

- **No Phase 1 GPU outputs inspected** for this amendment. Local inventory: no `*nullspace_phase*` / `*nullspace_heldout*` run dirs synced; only prior smoke wiring under `BPref/exp/.../PEBBLE_nullspace_smoke_*`.
- **No held-out H1/H2 data for seeds 21081–21088** exists or has been seen locally (AMENDMENT3 empty-check on CARC stands). This amendment is committed **before** any Walker held-out κ / \(M_*\) numbers.
- Toy C5 Q10 numbers below are **not** Walker evidence; they motivate the co-primaries only.

---

## Rationale (toy only; under audit)

C5 Q10 (commit `6d64077`; `results/theory/SUMMARY.md`) reported ratio-κ AUROC **0.26** vs κ_abs AUROC **0.75** (κ_gated ≈ 0.73) on the toy MDP — ratio κ failed specificity; absolute / gated forms looked stronger but still below the toy PASS bar.

Those toy numbers are **under audit** in `results/theory/C6_AUDIT_PLAN.md` (solver / truncation / ridge artifacts). **This amendment is made regardless of C6 outcome**, and **before any Walker held-out data**, so the co-primary set is locked without peeking.

---

## Unchanged primary \(M\)

As locked in AMENDMENT / AMENDMENT2:

> **\(M\)** := member-mean ratio \(\kappa\) (`kappa_mean`) at the last archive step with \(t \le\) freeze (190 000),  
> \(\kappa_k = (w_k^\top U_k m_k)/(w_k^\top m_k)\), per-member \(F_k,U_k,m_k\), \(\tau\) scale 0.05, \(\Delta=40\,000\).

\(M\) remains a co-primary diagnostic. Seeds, protocol, experiment tag, and analysis gate on Phase 1 PASS are unchanged (AMENDMENT2/3/4).

---

## Co-primary diagnostics (exact definitions)

All quantities use the **same** freeze row as \(M\): last archive with \(t \le\) freeze, same \(\Delta\), \(\tau\) scale, per-member \(F_k,U_k,m_k,w_k\).

### \(M_{\mathrm{abs}}\)

For each ensemble member \(k\):

1. **Episode proxy return** on the **current** archive (archive at freeze row \(t\)): for episode \(i=1,\ldots,n\),
   \[
   R_{k,i} \;=\; \sum_{t\in\mathrm{ep}_i} \hat r_k(s_t,a_t)
   \]
   with \(\hat r_k = \tanh(z_k)\) from member \(k\)’s reward head (same convention as `mean_episode_proxy_return` in `probe_nullspace_drift.py`).
2. **Scale** \(s_k = \mathrm{std}(\{R_{k,i}\}_{i=1}^n)\) with **population** std (`numpy` default, `ddof=0`). If \(s_k < 10^{-8}\), set \(s_k = 10^{-8}\).
3. \(\kappa^{\mathrm{abs}}_k = (w_k^\top U_k m_k) / s_k\).

**\(M_{\mathrm{abs}} = \mathrm{mean}_k\, \kappa^{\mathrm{abs}}_k\).**

### \(M_{\mathrm{gated}}\)

For each member \(k\):

1. Proxy gain \(g_k = w_k^\top m_k\) (same \(m_k\) as ratio κ).
2. **Bootstrap SE** \(\mathrm{SE}_k\) of \(g_k\) over archive episodes:
   - Let \(\{g^{(t)}_{k,i}\}\) / \(\{g^{(\mathrm{prev})}_{k,j}\}\) be per-episode last-layer feature vectors on archive\(_t\) and archive\(_{t-\Delta}\) (same \(g\) as primary \(m\)).
   - For \(b=1,\ldots,B\) with \(B=200\), resample episodes **with replacement** independently from \(t\) and from prev; set \(m^{(b)}_k = \overline{g}^{(t,b)}_k - \overline{g}^{(\mathrm{prev},b)}_k\) and \(g^{(b)}_k = w_k^\top m^{(b)}_k\).
   - \(\mathrm{SE}_k = \mathrm{std}(\{g^{(b)}_k\}_{b=1}^B)\) (`ddof=0`). Floor \(\mathrm{SE}_k\) at \(10^{-12}\). Bootstrap RNG seed fixed at **0** for reproducibility.
3. **Gate:** if \(g_k > 2\cdot\mathrm{SE}_k\), then \(\kappa^{\mathrm{gated}}_k = \kappa_k\) (ratio); else \(\kappa^{\mathrm{gated}}_k\) is **undefined** (`nan`).

**\(M_{\mathrm{gated}} = \mathrm{nanmean}_k\, \kappa^{\mathrm{gated}}_k\)** if at least one member is defined; else **undefined**.

**Ranking rule:** when ranking seeds by \(M_{\mathrm{gated}}\) (Spearman vs final true return), **undefined ranks lowest** (tied undefineds share the lowest ranks).

---

## Multiple comparisons (held-out claim)

With three diagnostics \(M_x \in \{M,\, M_{\mathrm{abs}},\, M_{\mathrm{gated}}\}\), the held-out prediction claim requires:

> **Holm-corrected** significance that  
> \(\mathrm{Spearman}(M_x,\ \mathrm{final\ true\ return}) > \mathrm{Spearman}(\mathrm{held\text{-}out\ acc@freeze},\ \mathrm{final\ true\ return})\)  
> for **at least one** \(M_x\).

**Report all three** raw Spearman differences / tests and Holm-adjusted \(p\)-values. Do not pick a single \(M_x\) post hoc without the correction. Development seeds remain excluded (grid plan). Phase 1 PASS still gates any prediction claim (AMENDMENT).

---

## Implementation note

Probe columns: secondary CSV/JSON only (`kappa_abs_*`, `kappa_gated_*`, `s_proxy_*`, `wTm_boot_se_*`). Primary `nullspace_drift_{tag}.csv` columns and values must remain unchanged (smoke CSV hash check).

---

## Ready / Not evidence / To claim

1. **Ready:** Co-primaries \(M_{\mathrm{abs}}\), \(M_{\mathrm{gated}}\) named before Walker held-out data; \(M\) unchanged; Holm rule locked; no Phase 1 / held-out outputs inspected.
2. **Not evidence yet:** Any Walker Spearman, AUROC, or “\(M_*\) beats held-out acc”; C5 Q10 remains toy-only and under C6 audit.
3. **To claim** held-out prediction: Phase 1 PASS + H1+H2 on **21081–21088** with Holm-corrected win of ≥1 of \(\{M, M_{\mathrm{abs}}, M_{\mathrm{gated}}\}\) vs held-out acc, all three reported.
