# C6 AUDIT PLAN — pre-registered numerics audit (2026-09-28)

**Status:** PRE-REGISTERED before any re-runs.  
**Do not edit criteria after this commit.**  
**Scope:** results/theory/ only (+ FIX_LOG + theory rows of OBJECTIONS). No GPU outputs.

---

## Diagnosed artifacts (review by reading code)

1. **Under-converged BT-MLE:** `fit_bt_mle` uses 40–60 warm-started SGD steps (`n_steps=60, lr=0.2` in sim_separation/c3/c4; `fit_fast` 40 in C5; ensemble 25). Under soft teachers the gradient along the drift coordinate scales ~β·δ, so an under-converged fit can leave \(\hat\theta_2\) near its warm start even when data are informative.
2. **Truncation (C5):** `MAX_FIT=400` (commit `411e6cc`) — fit and \(U\) use only the last ~4 rounds of pairs; information cannot accumulate.
3. **Mean loss + fixed ridge:** loss = mean NLL + λ‖θ‖² with λ=1e-3 does **not** wash out with \(n\); relative prior weight stays constant.

These could artifactually produce H1 (“soft teachers drift more”), C4/C5 “no fix works,” and Q10 κ specificity.

---

## Solver change (exact)

### `fit_bt_exact(deltas, labels, prior_precision=1.0)`

**Objective (SUM form):**
\[
L(\theta)=\sum_{i=1}^{n}\Big[\log(1+e^{m_i})-y_i m_i\Big]+\tfrac12\,\pi_0\,\lVert\theta\rVert_2^2,
\quad m_i=\theta^\top\Delta\phi_i.
\]
Fixed Gaussian prior precision \(\pi_0\) (washes out as \(n\to\infty\)).

**Default:** `prior_precision = 1.0`.  
**Sensitivity:** also report key cells at \(\pi_0\in\{0.1, 10\}\).

**Solver:** Newton with backtracking line search (Armijo), or L-BFGS-B fallback if Hessian is ill-conditioned.  
**Convergence:** \(\lVert\nabla L\rVert_2 < 10^{-8}\).  
**Data:** **ALL pairs** — no `MAX_FIT` truncation.  
**Logging:** iterations and final \(\lVert\nabla L\rVert\); **assert** convergence (raise if not reached within max_iter=200).

**Warm start:** may use previous θ̂, but converged optimum must not depend on it (test c).

### Legacy
Rename current `fit_bt_mle` → `fit_bt_mle_truncated_legacy` (reproduce old numbers only).  
All forward sims use `fit_bt_exact`.

---

## Unit tests (must pass before re-runs)

| # | Test |
|---|------|
| (a) | Match `sklearn.linear_model.LogisticRegression(fit_intercept=False, C=1/prior_precision, penalty='l2')` on random data to \(10^{-5}\) (θ̂). |
| (b) | Recover planted θ with enough informative pairs (err < 0.05). |
| (c) | Under **windowed-null** data (\(\Delta\phi_2\equiv 0\)), \(\hat\theta_2\to 0\) (prior mean), **not** the warm start (warm-start at 0.8; assert \(\lvert\hat\theta_2\rvert<0.05\)). |

---

## Re-runs (same seeds / settings as originals; **original pass criteria**)

| ID | What | Original criteria source |
|----|------|--------------------------|
| R1 | C2 closed loop: BT β=0.8, windowed vs cross_random vs steer | C2/SUMMARY drift_frac, regret |
| R2 | C3 H1 teacher sweep (drift_frac by teacher) | C3_PLAN H1 PASS (BT mono as β↓) |
| R3 | C4 Q5 selection table (windowed vs fixed_cross cut) | C4_PLAN eligible: drift≥0.5 AND cut≤0.5 |
| R4 | C4 Q7 / C5 Q11 MLP+Mistake (train MLP/head to convergence; report loss plateau) | Q7 descriptive; Q11 angles |
| R5 | C5 Q8 contrast/oldest/fixed, T∈{12,48}, **no truncation** | C5_PLAN: ≥50% cut in ≥2/4 cells |
| R6 | C5 Q9 checked_reward, ensemble_LCB (converged ensemble members) | C5_PLAN Q9 |
| R7 | C5 Q10 κ / κ_abs / κ_gated AUROC | C5_PLAN: AUROC≥0.8, CI excludes 0.5 |

Seeds: `RNG_MASTER=20260928`, n≥40 where original used 40.

---

## Verdict rule (locked)

For each re-run result:
- **SURVIVES** — converged verdict matches the original verdict (PASS/FAIL/numbers’ qualitative claim).
- **REVERSED** — converged verdict flips the original binary verdict (e.g. PASS→FAIL or FAIL→PASS), or the signed qualitative claim flips (e.g. “soft drifts more” → “soft does not”).
- **CHANGED** — not a clean flip, but materially different numbers/interpretation (e.g. drift_frac 0.75→0.20 but still “drifts”; or mechanism note that warm-start persistence was the driver).

Lead `C6_AUDIT.md` with any **REVERSED** conclusions.  
Paragraph: **which toy claims are safe to put in the paper.**

---

## Mechanism note (pre-stated)

With a converged fit and zero-mean prior, \(\hat\theta_2\) **without information reverts to 0**, not the warm start. If re-runs show little/no drift under windowed soft BT, the old toy drift was likely **warm-start persistence**. Then report what (if anything) still produces drift: biased early window, prior centered on an initial reward, or the learned-feature (MLP) route.

---

## Deliverables / commit

- `fit_bt_exact` + tests in `results/theory/`
- `sim_c6_audit.py` (or equivalent) producing `sim_c6_audit_summary.json` + figures `c6_*`
- `C6_AUDIT.md` table
- Update SUMMARY.md, ATTACKS.md, FIX_LOG.md, OBJECTIONS.md (O42; re-evaluate O36–O41)
- Commit: `Theory C6: converged-MLE audit of C2–C5 toy results.`

This file’s commit message: `Pre-register C6 numerics audit.`
