# Theory package SUMMARY (C4 — 2026-09-28)

**Prereg:** `C4_PLAN.md` @ `949fddb` (before runs). Fix loop ≤2 iters/question; criteria never loosened.  
**Artifacts:** `sim_c4.py`, `sim_c4_summary.json`, `figures/c4_*.png`, `results/review/FIX_LOG.md`.

---

## Q5–Q7 vs `C4_PLAN.md` (read first)

| Q | Verdict | One-line |
|---|---------|----------|
| **Q5** | **FAIL** | No (β,d) eligible after 2 fix iters. Best cut≈0.89 (d8 β=1); never ≤0.5 while drift≥0.5. STOP — no valid κ-triggered bake-off. |
| **Q6** | **FAIL** | κ* (β=∞ 95th)=1.0 → κ never fires; κ_pred lead ≈ −0.05 [−0.15,0] (original) / −0.025 [−0.075,0] (delayed-harm L=0.5). CI not above 0. |
| **Q7** | **PASS (descriptive)** | **MLP features make Mistake drift.** ε=0.2 mlp drift_frac=0.25–0.33; base/relabel/offpolicy alone stay 0. Ingredient that matters: (i) learned features (± combos). |

---

## Recommended method for Walker

**fixed cross-time queries (q≈0.3), not κ-triggered / κ_pred-triggered / steer.**

Evidence:
- Q5: cannot even find a high-d setting where fixed_cross halves windowed regret under the prereg rule → κ-trigger bake-off invalid (extends O39).
- Q6: κ_pred does not lead regret under prereg calibration.
- Prior C3/O9: steer ≁≻ cross_random.
- 2d BT history: cross-time recovers; windowed drifts.

Take to Walker: equal-budget **cross_random / fixed cross-time** pilot; treat κ as secondary diagnostic only until lead is shown on real runs.

---

## Q5 selection table (η=0.2, clean-frozen archive, N=100, T=12)

| cell | windowed drift | w regret | fx regret | cut | eligible |
|------|----------------|----------|-----------|-----|----------|
| d8 β=0.5 | 0.97 | 0.213 | 0.196 | 0.92 | no |
| d8 β=1 | 0.70 | 0.174 | 0.154 | 0.89 | no |
| d8 β=2 | 0.00 | 0.088 | 0.083 | 0.94 | no |
| d8 β=4 | 0.00 | 0.035 | 0.034 | 0.95 | no |
| d32 β=0.5 | 0.93 | 0.192 | 0.201 | 1.05 | no |
| d32 β=1 | 0.65 | 0.156 | 0.159 | 1.02 | no |
| d32 β=2 | 0.00 | 0.087 | 0.081 | 0.93 | no |
| d32 β=4 | 0.00 | 0.036 | 0.032 | 0.88 | no |

Fix iters: (1) freeze clean archive + gate ‖m‖; (2) gradual η=0.2. Still FAIL.

---

## Q6 lead (β=1, η=0.2, L=0.5 from Exp1 106k/229k)

| variant | lead κ | lead κ_pred [CI] | drift_frac |
|---------|--------|------------------|------------|
| original | n/a (κ never >1.0) | −0.05 [−0.15, 0.00] | 0.78 |
| delayed_harm | n/a | −0.025 [−0.075, 0.00] | 0.53 |

---

## Q7 Mistake drift by ingredient (ε=0.2 highlight)

| combo | drift_frac [CI] |
|-------|-----------------|
| base | 0.00 |
| mlp | **0.25 [0.12,0.38]** |
| relabel | 0.00 |
| offpolicy | 0.00 |
| mlp_relabel | **0.28** |
| mlp_offpolicy | **0.33** |
| relabel_offpolicy | 0.00 |
| all | **0.25** |

**Read:** linear known-φ Mistake stays safe; **learned MLP features** recreate Mistake drift (O36 softened for Walker-like featurization).

---

## Ready / Not evidence / To claim

1. **Ready:** Q5/Q6 honest FAIL; Q7 MLP⇒Mistake drift; method rec = fixed cross-time.
2. **Not evidence yet:** κ lead on Walker neural κ; κ-triggered budget win; steer.
3. **To claim κ-triggered method:** need a setting where fixed_cross actually helps (≥50% cut) *and* κ_pred lead CI>0 — neither holds in this toy under C4_PLAN.
