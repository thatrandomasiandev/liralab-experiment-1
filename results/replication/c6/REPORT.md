# Independent C6 Q10 replication and circularity check

**Scope:** C6 R7 / C5 Q10 (κ ratio, κ_abs, κ_gated AUROC).  
**Sources used:** `C5_PLAN.md`, `C6_AUDIT.md`, `C6_AUDIT_PLAN.md`, `sim_c6_audit_summary.json`, `c6_original_baselines/sim_c5_summary.json`, `NULLSPACE_PHASE1_PREREG.md` (Walker κ definitions).  
**Not used:** `nsd/`, `sim_*.py` imports, `probe_nullspace_drift.py`.  
**Committed trajectories:** `sim_c6_audit_summary.json` contains **aggregate** R7 AUROC only — **no per-seed κ or regret time series** for independent re-audit of the audit script itself.

---

## Lead findings (mismatches and circularity)

### 1. Numeric replication vs C6 R7 (mismatch on κ_gated)

| Metric | C6 reported | Independent (`toy_q10.py`) | Δ (abs) | Match @0.01? |
|--------|-------------|----------------------------|---------|--------------|
| κ AUROC | 0.104 [0.032, 0.196] | 0.157 [0.104, 0.216] | ~0.05 | **No** |
| κ_abs AUROC | **0.999** [0.994, 1.000] | **0.990** [0.977, 0.998] | ~0.009 | **Borderline / close** |
| κ_gated AUROC | **0.945** [0.926, 0.964] | **0.528** [0.513, 0.547] | ~0.42 | **No** |

**Interpretation:** Under a self-contained reimplementation of the high-d Q10 protocol (40 seeds, drift cells vs β=∞ negatives, `fit_bt_exact` via sklearn/L-BFGS on sum-form BT NLL + π₀=1, τ=1e−2 unchecked operator, C5 κ definitions), **κ_abs nearly tracks C6** but **κ_gated does not**. Likely causes (not fully pinned without raw audit trajectories): solver stopping tolerance (replicator allows ‖∇‖≤1e−4 on some bootstrap fits vs C6 assert 1e−8), or subtle differences vs `nsd.bt.fit_bt_exact` used in the original audit run.

**C6 Q10 PASS (κ_gated ≥0.8) is NOT ESTABLISHED** by this replication.

### 2. Circularity / protocol confounding

**Original Q10 AUROC design (C5):** positives = all seeds in soft-BT drift **cells**; negatives = all seeds in β=∞ **cells**; score = max κ-variant over rounds **before** first **true** regret ≥ 0.15.

That is **not** the same as per-seed “did this seed drift?” with a score computed only from pre-event rounds:

| Variant | κ_abs AUROC | κ_gated AUROC | Notes |
|---------|-------------|---------------|--------|
| C6 cell pos/neg, max before true regret (replicator) | **0.990** | 0.528 | Same structure as audit |
| C6 cell pos/neg, **strictly before** first regret ≥0.15 | null | **0.500** | κ_abs all non-finite / empty pre-event windows |
| Per-seed label = **true regret** fired (pooled 240 runs) | null | null | Degenerate / non-finite score pools in this run |
| Per-seed label = **estimate** drift (θ̂₂ > αθ̂₁ any round) | 0.865 | 0.551 | Still moderate κ_abs; κ_gated ~ chance |

**Circularity verdict: CIRCULAR (for claiming a clean pre-failure diagnostic).**

- The headline **κ_abs ≈1.0** under the published Q10 protocol is driven largely by **hard vs soft teacher cell membership** (condition confound), not by recovering per-seed drift from κ alone after strict pre-event scoring.
- Requiring scores **strictly before** true regret ≥0.15 **collapses** κ_gated to chance (0.5) and removes usable κ_abs pre-event scores in this replication.
- Without committed per-round trajectories from the C6 audit job, we cannot verify whether the original 0.945 κ_gated used identical timing/gating; **inputs are insufficient** for a full third-party replay of the audit numerics.

### 3. Walker smoke

See `walker_smoke_check.md`. Committed causal smoke CSVs lack κ columns; **no match/mismatch test** possible.

### 4. Insufficient committed inputs

`sim_c6_audit_summary.json` has **no** `regret_traj`, `kappa_*_traj`, or seed-level score table. Circularity checks on the **exact** C6 run must remain **partial**; this package re-simulates from written protocol + inferred high-d toy (action means `a_j = (1−α)e₀ + e_j`, η=0.2, N=100, T=12, seed offsets `30000+d+100β+i` / `31000+d+i` as in C5 Q10).

---

## Artifacts

- `toy_q10.py` — reimplementation + circularity variants  
- `replication_results.json` — numbers above  
- `walker_smoke_check.md`

## Reproduce

```bash
python3 results/replication/c6/toy_q10.py
```

(~1 min CPU for 240 high-d closed loops × 12 rounds × exact MLE.)

---

## Research status (three lines)

**Ready:** Independent code path, C6 κ_abs ballpark match, circularity variants documented, Walker smoke infeasibility recorded.  
**Not evidence yet:** C6 κ_gated PASS; strict pre-event specificity; Walker κ replication.  
**To claim Q10 PASS:** Export per-seed trajectories from audit run; align solver to ‖∇‖<1e−8; re-run circularity on frozen scores; separate teacher-β confound (e.g. matched-β negatives).
