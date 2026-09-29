# C8 PLAN — scale-invariant HD policy / regret (2026-09-29)

**Status:** PRE-REGISTERED before any C8 code or runs.  
**Do not edit criteria after this commit.**  
**Does not amend** C4_PLAN / C5_PLAN / C6_AUDIT_PLAN / C7_PLAN (those stay frozen).  
**Solver:** `nsd.bt.fit_bt_exact` only. **Runner:** `nsd.toy.runner` + per-seed NPZ.  
**Forbidden:** Walker GPU; CARC submit; push; loosening any carried-over PASS rule.

---

## Diagnosis (locked before fix)

In `nsd/toy/env.py`, `hd_softmax_probs` uses logits `(means @ θ) / 0.2`. Softmax sharpness then depends on **‖θ‖**, not only direction. C7 (`d0fa6ed`) showed:

- `oracle_true_direction` cuts regret only ~7–27% because `softmax(θ★)` at temp 0.2 is still highly random.
- `oracle_zero_nuisance` changes nothing.
- Only `teacher_sharp` halves regret — hard labels inflate ‖θ̂‖, making softmax near-deterministic.
- Q2 fires at round 0 for the same reason (init ‖θ‖ + direction → high legacy regret).

**Therefore:** C4–C7 conclusions that rest on **regret magnitude / cut ratios / regret_fire timing** are confounded by scale. **Direction-based drift frequency** (e.g. estimate pointing into quirk) is not automatically confounded and will be re-checked under the corrected metric.

**Missing guard:** no sanity test that “knowing θ★ ⇒ ≈0 regret.” Class name for the fix log: **environment whose metric does not reward knowing the answer.**

---

## Corrected evaluation (preferred option)

### Policy (scale-invariant)

```
θ̂_dir = θ̂ / ‖θ̂‖₂   (if ‖θ̂‖ < 1e-12, use uniform / prior fallback)
π(a | θ̂) = softmax( (means @ θ̂_dir) / temp )    # temp = 0.2 unchanged
```

Only the **direction** of the estimate determines behavior. Justify: under BT-MLE with a Gaussian prior, overall scale is partially washed by π₀ and by soft labels; ranking of actions should not flip when θ̂ is rescaled. Softmax-on-raw-θ conflates identification quality with ‖θ̂‖.

### Regret (matched baseline)

Let `π★ = softmax( (means @ θ★_dir) / temp )` with the **same** normalization and temperature.

```
regret(π) = E_{a~π}[θ★ᵀ φ_a] wait — use action means:
regret(π) = (π★ − π) · (means @ θ★)
         = π★ᵀ V★ − πᵀ V★
```

where `V★ = means @ θ★`. Then **regret(π★) = 0 exactly** by construction.

**Secondary:** greedy (argmax) regret  
`regret_greedy = V★[a★] − V★[argmax_a means_a · θ̂_dir]`  
with `a★ = argmax V★`. Report alongside; PASS rules below still use the primary soft regret unless noted.

### Legacy (reproducible)

Keep old `hd_softmax_probs` / `hd_regret` under names:

- `hd_softmax_probs_legacy_scale_dependent`
- `hd_regret_legacy_vs_best_action`

Default HD closed loop (`run_hd`, `run_hd_c7`) uses the **corrected** metric. Legacy callable for regression tests that must fail on the old metric.

### Delayed harm

Same L=0.5 formula as C7, but ψ_q = 1 − π(clean) under the **corrected** policy. Label fire still at regret_fire = 0.15.

### Drift label

`drifted ⇔ final primary regret > 0.15` (same threshold as C4–C7; not loosened).

---

## Oracle sanity suite (permanent tests)

File: `tests/test_oracle_env_sanity.py`. Must **fail** on legacy metric and **pass** on corrected.

| # | Claim | Corrected PASS | Legacy expectation |
|---|-------|----------------|--------------------|
| S1 | π(θ★) regret ≈ 0 | \|R\| ≤ 1e-10 | FAIL (R ≫ 0, C7 ~0.15) |
| S2 | Uniform π regret near max | R ≥ 0.9 · R_max (R_max = regret of uniform vs π★) | may pass or fail; record |
| S3 | Scale invariance | regret(π(cθ̂)) = regret(π(θ̂)) for c∈{0.1,10} | FAIL (changes with c) |
| S4 | Oracle zero-nuisance helps when drift occurs | In a cell with windowed drift_frac≥0.5 under corrected metric, mean regret(oracle_zero) < mean regret(windowed) (bootstrap CI of difference excludes 0), **or** document no such cell | N/A for legacy gate |

Also a can-it-fail check: deliberately broken “always-uniform” oracle must fail S1.

---

## Re-derivation scope (corrected metric; criteria unchanged)

All via `nsd` parallel runner, ≥40 seeds/cell, bootstrap CIs, per-seed NPZ under `results/runs/c8_*`.

| Block | Source criteria | What to re-run |
|-------|-----------------|----------------|
| **C4 windowed** | C4 Q5: drift_frac; regret; cells (d,β)∈{(8,0.5),(8,1),(32,0.5),(32,1)} (+ note fixed_cross eligibility unchanged rule) | windowed drift_frac + mean regret |
| **C5 Q8** | cut ≥50% (mean_arm/mean_win ≤0.5 **and** CI of ratio excludes 1); PASS if some arm in {fixed,oldest,contrast} cuts in ≥2 cells at T=12 or T=48 | windowed + fixed_cross + oldest_cross + contrast_cross |
| **C5 Q9** | checked_reward / ensemble_LCB; λ∈{0.5,1,2}; + C7-style pessimism z∈{1,2,3} in posterior SD units; same cut rule; ≥2 drift cells; no-drift cost | pessimism arms |
| **C7 ceiling** | C7 reading rules 1–5; price of blind spot K∈{2,4,10,30} | full arm table |
| **C7 Q2** | within-teacher κ_abs; AUROC≥0.8 CI>0.5 in ≥2 cells + pooled average; immediate + delayed L=0.5 | may now have nonempty pre-event window |

**Tag each result:** `unchanged` / `changed` / `reversed` vs the confounded original (C4/C5/C6/C7 reported numbers), using the same SURVIVES/CHANGED/REVERSED spirit as C6 (PASS↔FAIL flip = reversed).

**Not loosened:** any numeric PASS threshold from C4/C5/C7.

---

## C6 gated-κ 0.945 root cause (analysis task)

Compare `sim_c6_audit.run_r7` / `sim_c5` gated path **line by line** to C5_PLAN κ_gated definition and to `nsd.kappa.kappa_gated`:

1. Gate threshold (2·SE)  
2. SE estimator + floor  
3. Treatment of undefined (prereg: −∞ / exclude; code: `use_nan_as_zero=True` → 0)  
4. Ranking / AUROC (midranks vs sequential ranks; dropping non-finite)

**Name the difference**, record in FIX_LOG with class + guard test, and state whether other C6 numbers shared that code path.

---

## Reading rules (before data)

1. If S1–S3 pass on corrected and fail on legacy → metric fix is validated; proceed to re-derivation.  
2. If C7 ceiling under corrected metric flips from soft_teacher_bottleneck to nuisance_cause or generic_estimation → prior C7 reading was confounded by scale; adopt new reading.  
3. If Q8/Q9 still FAIL under corrected metric → “no soft-BT fix” **survives** as a direction-based claim.  
4. If Q2 now PASSes within-teacher → detector claim becomes paper-eligible (diagnostic only). If still FAIL with nonempty windows → specificity fails honestly.  
5. Direction drift_frac that stays high under corrected metric is the durable high-d soft-BT fact.

---

## Deliverables

1. This plan — commit alone first.  
2. `nsd/toy/env.py` corrected + legacy aliases; closed_loop defaults to corrected.  
3. `tests/test_oracle_env_sanity.py` + FIX_LOG incident.  
4. `results/theory/sim_c8.py` orchestration; `results/runs/c8_*` records.  
5. C6 gated root-cause note in FIX_LOG + guard.  
6. `results/replication/c8/` independent recomputation.  
7. `C8_RESULTS.md`; update SUMMARY, ATTACKS, OBJECTIONS, FIX_LOG.  
8. Small commits, each passing `make check`.

---

## Seeds

RNG_MASTER = 20260928. C8 offsets: ceiling 400000+…; Q8 410000+…; Q9 420000+…; Q2 imm 430000+…; Q2 del 440000+…; C4 windowed 450000+… (deterministic; document in code).
