# Theory package SUMMARY (T1–T4)

**Date:** 2026-09-28  
**Paths:** `results/theory/theory.tex` (+ `theory.pdf`), `sim_separation.py`, `figures/`, this file, `ATTACKS.md`  
**Novelty framing:** aligned with `results/review/NOVELTY_VERDICT.md` — T1 is Zhu reuse; novelty is T2/T3/κ.

---

## Proven vs UNVERIFIED

| Claim | Status |
|-------|--------|
| **T1** Zhu Lemma 3.1 confidence set + width \(\lvert\langle\hat\theta-\theta^\star,v\rangle\rvert\le R\|v\|_{\Sigma_D^{-1}}\) | **Cited reuse** (not re-proven). Mistake-ε under Zhu lemma: **UNVERIFIED**. |
| **T2** Explicit \(\mathcal{M}_{\mathrm{sep}}\): windowed queries ⇒ held-out acc = Bayes (gap δ=0) while BR regret \(=c=\alpha>0\) | **PROVEN** (construction + lemmas). |
| **T3** Steered archive–current pairs ⇒ \(\mathrm{Reg}\to 0\) as \(n_s\to\infty\) given Zhu | **PROVEN** (asymptotic). Finite-sample constants \(C_1,C_2\): **UNVERIFIED**. |
| **T3/O9** Steer \(\ge\) cross-random on \(\mathbb{E}[(\Sigma_D)_{22}]\) at equal \(N\) when \(p_{\mathrm{span}}<1\) | **PROVEN** (expectation ordering). Quantitative regret-gap constants: **UNVERIFIED** / sim. |
| **T4** \(\kappa=1\) for all τ in exact-null T2; \(\kappa=\tau/(\lambda_m+\tau)\) soft-null | **PROVEN**. |

A theorem with any UNVERIFIED step is **not** reported as fully proven in finite-sample constant form.

---

## Simulation numbers only (n_seeds=40, fixed seeds from 20260928)

Protocol: **single-shot** equal budget from drifted policy (matches T2/T3); BT labels; \(c=\alpha=0.3\), \(\beta=1.0\), \(\sigma=0.25\); gauge \(\theta_1=1\).

### Primary \(N=200\)

| Condition | Held-out acc (mean [95% CI]) | Acc−Bayes | Regret | κ |
|-----------|------------------------------|-----------|--------|---|
| windowed | 0.537 [0.532, 0.543] | 0.000 | **0.300 [0.300, 0.300]** | **1.000** |
| steer | 0.539 [0.534, 0.544] | 0.000 | **0.015 [0.000, 0.038]** | **0.016** |
| cross_rand | 0.544 [0.538, 0.550] | 0.000 | 0.008 [0.000, 0.023] | ≈0 |

### O9 low budget \(N=16\)

| Condition | Regret | κ |
|-----------|--------|---|
| windowed | **0.300 [0.300, 0.300]** | 1.000 |
| steer | 0.075 [0.038, 0.120] | 0.234 |
| cross_rand | 0.060 [0.030, 0.098] | ≈0 |

At \(N=16\), steer and cross_rand CIs **overlap**; both beat windowed. Do **not** claim finite-sample regret superiority of steer over cross_rand from this toy alone — theory claims \(\mathbb{E}[(\Sigma_D)_{22}]\) ordering; Walker pilot still required for O9.

Figures: `results/theory/figures/*.png`. Raw: `sim_separation_summary.json`.

---

## latexmk

- **Success:** yes — `theory.pdf` (8 pages).
- **Remaining warnings (honest):** occasional hyperref “Token not allowed in PDF string” on theorem titles containing math; no fatal errors.

---

## Ready / Not evidence / To claim

1. **Ready:** Linear separation construction T2; asymptotic T3; κ closed form in exact null; sim reproducing acc=Bayes + regret\(=c\) under windowed and regret↓ under steer/cross_rand.
2. **Not evidence yet:** Walker / PEBBLE neural claims; Mistake-ε under Zhu; finite-sample \(C_1,C_2\); steer≻cross_rand on regret (CIs overlap at low \(N\); both succeed at high \(N\)).
3. **To claim a finding (paper):** Phase 1 κ kill-test + method pilot equal-budget steer vs cross_random on Walker — this package alone is mechanism + toy figure.
