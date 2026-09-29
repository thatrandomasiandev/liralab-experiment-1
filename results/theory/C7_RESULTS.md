# C7 RESULTS — ceiling + within-teacher κ_abs (2026-09-29)

**Prereg:** `C7_PLAN.md` (commit `760f7f7`, locked before runs).  
**Solver:** `fit_bt_exact` only. **Runner:** `nsd.toy.runner` (8 workers).  
**Records:** `results/runs/c7_ceiling/`, `c7_spec_immediate/`, `c7_spec_delayed/`.  
**Summary JSON:** `sim_c7_summary.json`. **Replication:** `results/replication/c7/` (OK, 0 mismatches).

---

## Verdicts

### Q1 — Could any fix work in principle, and where does the regret come from?

**Verdict: soft-teacher bottleneck.** Across all four C4 selection cells `(d,β)∈{(8,0.5),(8,1),(32,0.5),(32,1)}`, the only arm that halves windowed regret (cut ratio ≤0.5 with bootstrap CI excluding 1) is `teacher_sharp` (hard labels, β=∞).  

- Zeroing nuisance coordinates `j≥2` does **not** help → unchecked high-d soak is **not** the main cause under this protocol.  
- Giving the learner θ★ does **not** halve regret (cut ≈0.73–0.93) → residual regret under θ★ is the soft policy’s temperature: `softmax(θ★)` at temp 0.2 still puts ≈50% mass on quirk actions (value gap only α=0.3), so “true direction” ≠ near-optimal BR.  
- Budget ×2/×4/×10/×30 never halves regret → **price of the blind spot: >30×** (and the curve is flat: cuts stay ≈0.90–1.03).  
- Posterior-SD pessimism at z=1,2,3 does not halve regret (confirmed in code: penalty = z·√(φᵀΣφ)).  

**Reading (prereg rule 3):** regret in these cells is driven by the **soft teacher**, not by a fixable null-space information deficit. A “drift fix” that keeps soft BT labels is not supported by any ceiling arm here.

### Q2 — Does κ_abs detect within-teacher drift?

**Verdict: FAIL / NOT ESTABLISHED under the prereg protocol.**  

Within each `(d,β)` cell, positives and negatives share the same teacher; labels use true regret. The prereg score is max κ_abs **strictly before** first true regret ≥0.15.

- **Immediate harm:** 160/160 seeds fire at **round 0** (init θ₁=0.8 → quirky policy already above fire). All pre-event scores are undefined → every cell UNDERPOWERED; pooled AUROC undefined; overall PASS = False.  
- **Delayed harm (L=0.5):** final drift rates drop (0.3 at β=0.5; **0.0** at β=1.0), but 159/160 seeds still have delayed regret ≥0.15 at round 0, so strict pre-event scores remain undefined except one seed. Still UNDERPOWERED; overall PASS = False.  

**Cross-teacher AUROC does not count** (C6 confound). This study never pools across teachers.

---

## Ceiling table (mean final regret; n=40; bootstrap 95% CI)

| d | β | arm | mean regret [CI] | cut vs windowed [CI] | cut≥50% |
|---|---|-----|------------------|----------------------|---------|
| 8 | 0.5 | windowed | 0.203 [0.196, 0.211] | 1.00 | — |
| 8 | 0.5 | oracle_zero_nuisance | 0.209 [0.204, 0.213] | 1.03 [1.00, 1.05] | no |
| 8 | 0.5 | oracle_true_direction | 0.151 [0.151, 0.151] | 0.74 [0.74, 0.74] | no |
| 8 | 0.5 | budget_x2 | 0.211 [0.205, 0.216] | 1.04 [1.01, 1.06] | no |
| 8 | 0.5 | budget_x4 | 0.204 [0.199, 0.209] | 1.00 [0.98, 1.03] | no |
| 8 | 0.5 | budget_x10 | 0.198 [0.196, 0.201] | 0.97 [0.96, 0.99] | no |
| 8 | 0.5 | budget_x30 | 0.202 [0.200, 0.204] | 0.99 [0.98, 1.00] | no |
| 8 | 0.5 | teacher_sharp | 0.019 [0.019, 0.019] | **0.09** [0.09, 0.10] | **yes** |
| 8 | 0.5 | pessimism_z1 | 0.209 [0.200, 0.217] | 1.03 [0.98, 1.07] | no |
| 8 | 0.5 | pessimism_z2 | 0.203 [0.193, 0.213] | 1.00 [0.95, 1.05] | no |
| 8 | 0.5 | pessimism_z3 | 0.194 [0.185, 0.204] | 0.96 [0.91, 1.00] | no |
| 8 | 1.0 | windowed | 0.162 [0.152, 0.173] | 1.00 | — |
| 8 | 1.0 | oracle_zero_nuisance | 0.164 [0.158, 0.170] | 1.01 [0.98, 1.05] | no |
| 8 | 1.0 | oracle_true_direction | 0.151 [0.151, 0.151] | 0.93 [0.93, 0.93] | no |
| 8 | 1.0 | budget_x2 | 0.154 [0.145, 0.162] | 0.95 [0.90, 1.00] | no |
| 8 | 1.0 | budget_x4 | 0.152 [0.146, 0.158] | 0.94 [0.90, 0.97] | no |
| 8 | 1.0 | budget_x10 | 0.151 [0.148, 0.154] | 0.93 [0.91, 0.95] | no |
| 8 | 1.0 | budget_x30 | 0.151 [0.150, 0.153] | 0.93 [0.92, 0.95] | no |
| 8 | 1.0 | teacher_sharp | 0.019 [0.019, 0.019] | **0.12** [0.11, 0.13] | **yes** |
| 8 | 1.0 | pessimism_z1 | 0.159 [0.150, 0.169] | 0.98 [0.92, 1.04] | no |
| 8 | 1.0 | pessimism_z2 | 0.155 [0.145, 0.165] | 0.96 [0.89, 1.02] | no |
| 8 | 1.0 | pessimism_z3 | 0.151 [0.141, 0.162] | 0.93 [0.87, 1.00] | no |
| 32 | 0.5 | windowed | 0.207 [0.196, 0.217] | 1.00 | — |
| 32 | 0.5 | oracle_zero_nuisance | 0.204 [0.196, 0.211] | 0.99 [0.95, 1.02] | no |
| 32 | 0.5 | oracle_true_direction | 0.151 [0.151, 0.151] | 0.73 [0.73, 0.73] | no |
| 32 | 0.5 | budget_x2 | 0.201 [0.195, 0.206] | 0.97 [0.94, 1.00] | no |
| 32 | 0.5 | budget_x4 | 0.200 [0.195, 0.204] | 0.97 [0.94, 0.99] | no |
| 32 | 0.5 | budget_x10 | 0.203 [0.200, 0.207] | 0.98 [0.97, 1.00] | no |
| 32 | 0.5 | budget_x30 | 0.202 [0.201, 0.204] | 0.98 [0.97, 0.98] | no |
| 32 | 0.5 | teacher_sharp | 0.019 [0.019, 0.019] | **0.09** [0.09, 0.10] | **yes** |
| 32 | 0.5 | pessimism_z1 | 0.201 [0.192, 0.210] | 0.97 [0.93, 1.01] | no |
| 32 | 0.5 | pessimism_z2 | 0.201 [0.192, 0.210] | 0.97 [0.93, 1.01] | no |
| 32 | 0.5 | pessimism_z3 | 0.188 [0.178, 0.199] | 0.91 [0.86, 0.96] | no |
| 32 | 1.0 | windowed | 0.166 [0.156, 0.175] | 1.00 | — |
| 32 | 1.0 | oracle_zero_nuisance | 0.161 [0.154, 0.168] | 0.97 [0.93, 1.01] | no |
| 32 | 1.0 | oracle_true_direction | 0.151 [0.151, 0.151] | 0.91 [0.91, 0.91] | no |
| 32 | 1.0 | budget_x2 | 0.156 [0.148, 0.164] | 0.94 [0.89, 0.99] | no |
| 32 | 1.0 | budget_x4 | 0.149 [0.143, 0.154] | 0.90 [0.86, 0.93] | no |
| 32 | 1.0 | budget_x10 | 0.153 [0.150, 0.156] | 0.92 [0.90, 0.94] | no |
| 32 | 1.0 | budget_x30 | 0.151 [0.150, 0.153] | 0.91 [0.90, 0.92] | no |
| 32 | 1.0 | teacher_sharp | 0.019 [0.019, 0.019] | **0.12** [0.11, 0.12] | **yes** |
| 32 | 1.0 | pessimism_z1 | 0.160 [0.150, 0.171] | 0.97 [0.90, 1.03] | no |
| 32 | 1.0 | pessimism_z2 | 0.158 [0.149, 0.167] | 0.95 [0.90, 1.01] | no |
| 32 | 1.0 | pessimism_z3 | 0.149 [0.137, 0.160] | 0.90 [0.83, 0.97] | no |

Full floats: `sim_c7_summary.json` → `ceiling.table`.

---

## Price-of-the-blind-spot curve

Smallest budget multiplier K∈{2,4,10,30} with cut≤0.5 and CI excluding 1:

| cell | R₀ (windowed) | price K | best budget cut |
|------|---------------|---------|-----------------|
| d8 β0.5 | 0.203 | **>30** | 0.97 (×10) |
| d8 β1.0 | 0.162 | **>30** | 0.93 (×10/×30) |
| d32 β0.5 | 0.207 | **>30** | 0.97 (×4) |
| d32 β1.0 | 0.166 | **>30** | 0.90 (×4) |

Curve is flat: more soft comparisons do not buy a 50% regret cut.

---

## Within-teacher AUROC (κ_abs, strict pre-event)

### Immediate harm

| d | β | n_pos | n_neg | n_excluded | AUROC [CI] | pass |
|---|---|-------|-------|------------|------------|------|
| 8 | 0.5 | 0 | 0 | 40 | — | UNDERPOWERED |
| 8 | 1.0 | 0 | 0 | 40 | — | UNDERPOWERED |
| 32 | 0.5 | 0 | 0 | 40 | — | UNDERPOWERED |
| 32 | 1.0 | 0 | 0 | 40 | — | UNDERPOWERED |

Pooled: undefined. **Overall PASS: False.**

### Delayed-harm (L=0.5)

| d | β | n_pos | n_neg | n_excluded | AUROC [CI] | pass |
|---|---|-------|-------|------------|------------|------|
| 8 | 0.5 | 0 | 0 | 40 | — | UNDERPOWERED |
| 8 | 1.0 | 0 | 0 | 40 | — | UNDERPOWERED |
| 32 | 0.5 | 0 | 0 | 40 | — | UNDERPOWERED |
| 32 | 1.0 | 0 | 1 | 39 | — | UNDERPOWERED |

Pooled: undefined. **Overall PASS: False.**

**Root cause:** closed-loop init sets θ₁=0.8 (same as C4–C6), so round-0 true regret already exceeds 0.15 for essentially every seed. Delayed harm lowers *final* drift rate but does not create a pre-event window when round-0 delayed regret is already above fire. The detector cannot be scored under the prereg “strictly before” rule in this toy.

---

## Replication

Independent script `results/replication/c7/replicate_c7.py` recomputed readings and PASS flags from `C7_PLAN.md` + per-seed NPZ only (no `closed_loop` / `sim_c7` imports for analysis math beyond loading JSON).

- Readings match primary on all four cells (`soft_teacher_bottleneck`).  
- Q2 overall PASS match: False / False.  
- `replication_ok: true` (0 mismatches). See `REPORT.md`.

---

## Limitations

1. Softmax temperature 0.2 makes “oracle true direction” a weak oracle for BR optimality; a hard-max BR oracle was not a prereg arm.  
2. Q2 is inconclusive for κ_abs *lead-time* specificity because the protocol’s pre-event window is empty under stock init — not because κ_abs was tested and failed discrimination on matched pos/neg with valid scores.  
3. Toy ≠ Walker; no GPU outputs consulted.  
4. Ceiling arms share η=0.2 and T=12; longer horizons might let θ★ softmax accumulate more clean mass (still would not change the teacher_sharp separation).

---

## Ready / Not evidence / To claim

1. **Ready:** Q1 ceiling table + price curve under exact MLE; independent replication of readings; pessimism unit check.  
2. **Not evidence yet:** within-teacher κ_abs discrimination (no valid pre-event scores); any Walker claim.  
3. **To claim a detector finding:** redesign init / delayed-harm so a nonempty pre-event window exists *within* soft teacher cells, then re-run Q2 with n≥40 and the same PASS rule — or accept that this toy cannot host that test.
