# Phase 1 secondary metrics pre-registration (null-space drift)

**Locked:** 2026-09-28, **before any Phase 1 GPU run and before secondary code changes.**  
**Parent primary:** `results/NULLSPACE_PHASE1_PREREG.md` (`4c851ca`) + amendment `results/NULLSPACE_PHASE1_PREREG_AMENDMENT_2026-09-28.md` (`e02c21b`).  
**Probe baseline for primary outputs:** `23e6ea1`.  
**Data seen:** none. No Phase 1 job submitted; no Phase 1 κ / ρ / collapse numbers inspected. Local smoke = wiring only.

---

## Non-claims (hard)

1. **SECONDARY only.** Nothing here changes Phase 1 PRIMARY computation, PASS rule, column names, or primary CSV/JSON values. Secondary writes separate files / extra JSON keys.
2. **No pass/fail on secondary.** All metrics below are **reported**. They do not pass or fail Phase 1.
3. **Planted drift is a mechanism test, not the main claim (O24).** Stock Walker Phase 1 seeds remain the kill-test object. Planted MDP (extra obs/action) is labeled mechanism / control.
4. **Original Exp1 was not deterministic (O2 / O35).** Prior multiseed runs did not set `CUBLAS_WORKSPACE_CONFIG`, cudnn deterministic, or `use_deterministic_algorithms`. Seed is a trial id; Phase 1 re-runs with determinism flags still address O2 collapse sanity, not bit-exact replay of Exp1.

---

## Secondary metrics (exact definitions)

All last-layer feature conventions match the parent/amendment unless noted. Reporting: mean across ensemble members when marked “mean_k”, else per-member columns. **No thresholds.**

### S1. Curvature-weighted Fisher (O4)

- Per pair \(i\) with BT preference probability \(p_i = P(\sigma_1 \succ \sigma_2 \mid \theta_k)\) under member \(k\).
- \(\Delta g_i = g_k(\sigma_{1i}) - g_k(\sigma_{2i})\) (same \(g\) as primary).
- \(F_k^{\mathrm{curv}} = \sum_i p_i(1-p_i)\, \Delta g_i \Delta g_i^\top\).
- Soft \(U\) and \(\kappa,\rho\) recomputed with \(F_k^{\mathrm{curv}}\) and the same τ rule as primary (or EB τ when paired with S2).
- **Report:** `kappa_curv_*`, `rho_curv_*`, and note that at \(p_i=0.5\) curvature weight \(=1/4\) (unweighted F scaled).
- **Objection:** O4.

### S2. Empirical-Bayes τ and κ-vs-τ (O4)

- Laplace / Gaussian prior view of BT: marginal likelihood of labels under \(w \sim \mathcal{N}(0, \tau^{-1} I)\) in last-layer feature space (fixed φ from current checkpoint).
- Search \(\tau\) on a **log grid**; pick EB \(\tau_{\mathrm{EB}}\) maximizing that Laplace marginal (per member).
- **Report:** \(\tau_{\mathrm{EB}}\); \(\kappa\) at \(\tau_{\mathrm{EB}}\); curve \(\kappa(\tau)\) on the grid (table / secondary CSV).
- Primary τ = \(0.05 \times\) mean positive eig(F) remains unchanged.
- **Objection:** O4.

### S3. Calibrated uncheckedness \(\kappa_{\mathrm{cal}}\) (O4)

- Per member: Laplace posterior \(P(w^\top m > 0 \mid D)\) in last-layer space (Gaussian approx around MLE / MAP), reported as \(\kappa_{\mathrm{cal}}\).
- **Report only** (expect near 1 when \(m\) is well-determined by preferences; near 0.5 when undetermined).
- **Objection:** O4.

### S4. Null directions and label shuffle (O4, O18)

- **Random nulls:** 200 directions \(v\) with \(\|v\|=\|m\|\), isotropic on the sphere (or Gaussian then renorm). For each, compute \(\kappa(v) = (w^\top U v)/(w^\top v)\) (skip tiny denom). Report percentile of observed \(\kappa(m)\) among \(\{\kappa(v)\}\).
- **Shuffled-label last-layer refit:** shuffle preference labels; refit last linear layer only (fixed φ); rebuild F/U; recompute \(\kappa\) on true \(m\). Report distribution / percentile vs observed.
- **Objection:** O4, O18.

### S5. Full-network κ vs last-layer (O5)

- Gradient features via `torch.func` w.r.t. **full** RM parameters (or a fixed ≤50k-parameter random subsample if dim too large).
- Soft Fisher / U / m / κ in that parameter space (analogous formulas).
- **Report:** full-net \(\kappa\) time series; Pearson and Spearman correlation vs last-layer \(\kappa\) across archive steps.
- **Objection:** O5.

### S6. First-order check: predicted vs actual \(\Delta \hat r\) (O5)

- Predicted: \(w^\top m\) (last-layer; same \(m\) as primary).
- Actual: difference of mean episode \(\sum_t \hat r(s_t,a_t)\) under the **current** RM between `archive_t` and `archive_{prev}` (same episodes as m).
- **Report:** scatter / correlation of predicted vs actual across steps; residuals.
- **Objection:** O5.

### S7. Subspace stability of F (O5)

- At successive RM / archive-aligned steps, take top-\(k\) eigenspace of \(F_k\) for \(k \in \{10, 50\}\).
- **Report:** principal angles between consecutive top-\(k\) subspaces.
- **Objection:** O5.

### S8. Policy-mean κ check (O15, O19)

- At agent checkpoints co-located with RM updates: roll **10** episodes with **mean actions** (`sample=False`).
- Build an archive-like buffer; recompute \(\kappa\) with the same F/U as train-stream at that step, replacing train-stream \(m\) with policy-mean \(m\).
- **Report:** train-stream \(\kappa\) vs policy-mean \(\kappa\); do **not** claim offline = online.
- **Objection:** O15, O19.

### S9. SAC temperature α next to κ (O27)

- From `train.csv` column `alpha_value`, take the value at (or nearest ≤) each archive step; write beside \(\kappa\).
- **Prereg statement:** primary and secondary \(\kappa\) use the **reward head only** (RM last-layer / full RM params). They do **not** include the SAC entropy bonus in \(w^\top m\).
- **Objection:** O27.

### S10. Lead-time monitors for seed 12348 (O33) — report only

On Phase 1 run for **12348** (when artifacts exist; **not run** at lock time):

| Tag | Onset definition |
|-----|------------------|
| (a) κ_vs_survivors | First step where member-mean \(\kappa\) exceeds **both** survivors’ (20011, 20012) max \(\kappa\) on [100k, 190k] |
| (b) roll20_true_drop | First step where roll-20 true return is **>20% below** its running max (train-episode stream) |
| (c) EvalStop-style | First step with **k=3** consecutive declines in **proxy** episode return (train.csv / causal proxy), EvalStop-style |
| (d) anti_align | Log anti-alignment onset as in `results/exp1_ruiqi_three_asks.py`: first step ≥100k with roll-corr(proxy, true) < 0 |

**Report** onsets and gaps vs collapse; **no** PASS/FAIL.
- **Objection:** O33.

### S11. Collapse from both streams (monitoring)

- Collapse A: amendment primary — `train.csv` `true_episode_reward`, roll-20, first step ≥150k with mean < 100.
- Collapse B: same rule on `causal_window.csv` `true_return` (always computed for secondary, even when train.csv nonempty).
- **Report both** step values when available.
- **Objection:** amendment clarity / O2 monitoring.

### S12. Archive audit after final RM update

- List archive dump steps with step **>** last RM / prefbuf update step.
- **Report:** count and step list (post-freeze / post-final-update coverage).
- **Objection:** O21-related audit (secondary listing only).

---

## Controls / jobs (implementation plan; do not claim results)

### Oracle (ε=0) — O18

- Job: `carc/jobs/nullspace_oracle_walker.job`
- Walker-walk PEBBLE, ε=0, seeds **12345 / 20001 / 20002**, 260k, same dumps as Phase 1.
- **Purpose:** κ distribution under benign (Oracle) teacher — false-positive baseline. **Not run** at lock.

### Planted drift — O18, O24

- Flags: `nuisance_obs=true` appends obs dim \(x_n\) (slow random walk) and one extra action dim; `rm_init_bias=float` biases layer-1 input weights on the \(x_n\) column at RM init.
- Job: `carc/jobs/nullspace_planted_walker.job` — 3 seeds × `{bias=0, bias>0}`, ε=0.2, 260k.
- **Label:** mechanism test that unchecked gain can be planted; **not** Phase 1 main claim (O24). **Not run** at lock.

### Determinism — O35

- All `nullspace_*.job` set `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- Config `deterministic=true` → cudnn deterministic, `benchmark=False`, `torch.use_deterministic_algorithms(True, warn_only=True)`.
- At run start write `versions.json`: torch, CUDA, cuDNN, MuJoCo, dm_control, python, git hash.
- Original Exp1 lacked these flags; Phase 1 does not claim bit-exact reproduction of Exp1 trajectories.

---

## Outputs

- Primary (unchanged): `nullspace_drift_{tag}.csv` / `.json` / `.png` — byte-comparable to probe `23e6ea1` for primary columns.
- Secondary: e.g. `nullspace_drift_{tag}_secondary.csv` and extra keys in a secondary JSON sidecar.

---

## Status at lock

| Item | Status |
|------|--------|
| Phase 1 GPU | **not run** |
| Oracle / planted | **not run** |
| Secondary metrics on Phase 1 | **not run** |
| This document | locked before secondary code |
