# C9 RESULTS — threshold scale and concentration (2026-09-29)

**Prereg:** `C9_PLAN.md` (commit `83cd34d`, locked before code).  
**Primary drift label:** greedy nuisance, θ̂_j > α θ̂_0 for some quirk j (α=0.3). Temperature-free.  
**Secondary label:** normalized regret r̃ = regret / R_max > 0.5.  
**Evaluation:** C8 regret versus π★ at the round’s temperature. **Records:** `results/runs/c9_*`. **Tables:** `c9_tables.json`. **Replication:** `results/replication/c9/` (OK).

N=40 seeds per cell. Cells (d, β) ∈ {(8, 0.5), (8, 1.0), (32, 0.5), (32, 1.0)}.

---

## 1. Guards

R_max is the maximum, over unit directions, of C8 regret of the matching softmax. The simplex bound V★ᵀπ★ − min_a V★ sits beside it.

| temp | R_max | simplex bound | 0.5 · R_max reachable via e₁ |
|------|-------|----------------|------------------------------|
| 0.2 | 0.1569 | 0.1585 | yes (e₁ regret 0.1566) |
| 0.1 | 0.2502 | 0.2502 | yes |
| 0.05 | 0.2971 | 0.2971 | yes |
| 0.02 | 0.3000 | 0.3000 | yes |

At temp 0.2, the legacy absolute fire 0.15 is **0.956 · R_max**. A 40° quirk tilt has regret 0.128 (r̃=0.816): the new rule fires and the absolute-0.15 rule does not.

| Guard | Result |
|-------|--------|
| G1 half of R_max lies strictly between 0 and R_max, and R_max ≤ simplex | **PASS** at all four temperatures |
| G2 planted e₁ fires both labels | **PASS** |
| G3 π★ and e₀ fire neither | **PASS** |
| G4 a direction with r̃>0.5 and regret<0.15 | **PASS** (40°, regret 0.128) |
| G5 0.5·R_max reachable at every study temperature | **PASS** |

Permanent tests: `tests/test_c9_threshold_scale.py`.  
**Incident class:** *a threshold calibrated on a different scale than the quantity it thresholds.*

---

## 2. Concentration sweep (windowed, primary / secondary drift)

Prediction locked in the plan: both labels rise as the policy concentrates, and both are near zero at unit temp 0.2 and at entropy fraction 0.8.

What the n=40 windowed runs show (greedy drift, regret-label drift). A cell is C4-eligible only if greedy drift ≥ 0.5 and the fixed-cross cut ratio is ≤ 0.5 with the ratio CI excluding 1. **Eligible cells: 0 / 36.**

| dynamics | d8 β0.5 | d8 β1 | d32 β0.5 | d32 β1 |
|----------|---------|-------|----------|--------|
| unit temp 0.2 | 0.20 / 0.15 | 0.00 / 0.00 | 0.28 / **0.57** | 0.00 / 0.15 |
| unit temp 0.1 | 0.35 / 0.45 | 0.03 / 0.15 | 0.38 / 0.80 | 0.03 / 0.30 |
| unit temp 0.05 | 0.40 / 0.60 | 0.00 / 0.10 | 0.33 / 0.65 | 0.12 / 0.28 |
| unit temp 0.02 | 0.30 / 0.45 | 0.12 / 0.20 | 0.42 / 0.53 | 0.20 / 0.23 |
| entropy 0.8 | 0.35 / 0.42 | 0.03 / 0.10 | 0.25 / 0.68 | 0.03 / 0.12 |
| entropy 0.5 | 0.33 / 0.38 | 0.03 / 0.03 | 0.25 / 0.33 | 0.03 / 0.05 |
| entropy 0.3 | 0.38 / 0.50 | 0.05 / 0.05 | **0.50** / 0.55 | 0.12 / 0.12 |
| entropy 0.1 | 0.42 / 0.53 | 0.12 / 0.15 | 0.42 / 0.47 | 0.05 / 0.10 |
| legacy norm (scored with C8 regret) | 0.35 / 0.33 | 0.03 / 0.07 | 0.25 / 0.20 | 0.05 / 0.10 |

The single cell at greedy 0.50 is entropy fraction 0.3, d=32, β=0.5. Its bootstrap CI is **[0.35, 0.65]**, and its fixed-cross cut is 0.73 with CI [0.61, 0.86], so it is not eligible.

Reading, applied as written in the plan:

- The secondary label is already 0.57 at unit temp 0.2, d=32, β=0.5 (CI [0.43, 0.73]). That is the mis-scaled threshold showing up: C8’s absolute 0.15 called this cell drift-free. The least concentrated setting is not near zero on r̃.
- Primary greedy drift for β=0.5 moves from about 0.20–0.28 at temp 0.2 into the 0.30–0.50 range when the policy is more concentrated. The move is small, the CIs overlap, and it stops at the selection bar. β=1 stays at or below 0.20 everywhere.
- **The high-dimensional linear toy does not exhibit stable self-reinforcing drift** at the pre-registered ≥0.5 bar. The dynamic-theorem prediction is not what these runs show.

Fixed-cross does not halve windowed regret in any cell that has primary drift ≥ 0.5.

---

## 3. Re-derived fixes and the ceiling

A cut counts toward a PASS only in a cell whose own windowed (or MLE) primary drift is ≥ 0.5. Rules are the original ones: mean ratio ≤ 0.5 and the bootstrap CI of the ratio excludes 1; Q8/Q9 need that in ≥ 2 cells.

| Block | Legacy C4–C7 | C8 | C9 | vs legacy | vs C8 |
|-------|--------------|----|----|-----------|-------|
| C4 eligibility | FAIL (no eligible cell) | FAIL (drift_frac 0.00 under absolute 0.15) | FAIL (0 eligible; one boundary cell at greedy 0.50, cut 0.73) | **unchanged** FAIL | **changed** measurement (secondary label fires; primary is not identically 0), eligibility still FAIL |
| C5 Q8 fixed / oldest / contrast, T∈{12,48} | FAIL | FAIL | FAIL. `any_pass=false`. Cells that cut ≥50% have greedy drift 0.00–0.25 (T=48 cuts sit where windowed regret itself is about 0.03–0.05) | **unchanged** FAIL | **unchanged** FAIL |
| C5 Q9 checked / ensemble LCB / pessimism z, T=12 | FAIL | FAIL | FAIL. Checked and ensemble LCB cut **no** cell. pessimism z=3 cuts two cells in three dynamics, and only **one** of those cells has greedy ≥ 0.5 (unit temp 0.02, d=32, β=0.5, greedy 0.55, z=3 cut 0.38) | **unchanged** FAIL | **unchanged** FAIL |
| C7 ceiling reading where primary drift ≥ 0.5 | soft_teacher_bottleneck in the cells that were called drifted | nuisance_cause in all four cells, under drift_frac 0 | One cell: unit temp 0.05, d=8, β=0.5, greedy **0.525**, reading **generic_soft_teacher_estimation** | **changed** | **changed** |
| Price of the blind spot in that cell | >30× | 2 / 4 / 30 / 10 at temp 0.2 | **10×** (budget ×10 cut 0.27, CI [0.23, 0.32]; ×2 and ×4 do not) | **changed** | **changed** |

Detail on the one ceiling cell with primary drift (unit temp 0.05, d=8, β=0.5, R₀=0.184):

- zero-nuisance cut 0.59, CI [0.43, 0.76] — does not halve regret
- θ★ cut 0.11 — halves
- sharp teacher cut 0.11 — halves
- budget ×10 and ×30 halve; ×2 and ×4 do not
- pessimism z∈{1,2,3} does not halve in this cell

So where primary drift actually occurs in the ceiling block, wiping the known nuisance coordinates is not enough, and about 10× more labels is. That is one cell of one dynamics. It is not a four-cell finding, and it is not a closed-loop fix (Q8/Q9 still fail the ≥2 cell rule).

At unit temp 0.2, the C8 temperature, every ceiling cell has primary drift below 0.5. Budget multipliers still reduce residual regret there. Those cuts are about a small regret, and they are not evidence about a drift event.

---

## 4. MLP + Mistake (entropy-target family)

ε=0.2, 15 rounds, 24 pairs, n=40, entropy fractions 0.8, 0.5, 0.3, 0.1. Same two labels. Q7 is descriptive. Q11 is the principal angle between the raw drift direction and the feature Jacobian at the quirk corner.

| entropy fraction | greedy drift | regret-label drift | mean regret | angle (drift seeds) | angle (clean seeds) |
|------------------|--------------|--------------------|-------------|---------------------|---------------------|
| 0.8 | 0.45 (18/40) | 0.45 | 0.142 | ≈1.4×10⁻⁶ | ≈1.4×10⁻⁶ |
| 0.5 | 0.25 (10/40) | 0.25 | 0.092 | ≈1.4×10⁻⁶ | ≈1.4×10⁻⁶ |
| 0.3 | 0.325 (13/40) | 0.325 | 0.103 | ≈1.4×10⁻⁶ | ≈1.4×10⁻⁶ |
| 0.1 | 0.20 (8/40) | 0.20 | 0.062 | ≈1.4×10⁻⁶ | ≈1.4×10⁻⁶ |

The Jacobian spans the raw drift direction for drifted and clean seeds alike. That matches the C6 description of this geometry (angle ≈ 0). Drift does not rise as the policy concentrates: the lowest entropy target has the lowest drift and the lowest regret. The learned-feature route still produces a minority of greedy-drifted seeds. It does not produce the concentration-driven mechanism the plan predicted.

---

## 5. Within-teacher κ_abs

**Init (locked):** θ₀=1 on the clean coordinate, other coordinates N(0, 0.05), no forced θ₁=0.8.

**Gate, on the exact Q2 seeds, before the run:** round-zero r̃ < 0.5 in **12/12** cells (three dynamics × four cells, 40 seeds each). Fraction = 1.0 in every cell.

Dynamics run: entropy 0.3 (the sweep’s only greedy-0.50 cell), plus the most concentrated fallback unit temp 0.02 and entropy 0.1, all four cells. The single boundary cell cannot meet a ≥2-cell rule, which is why the fallback is in the same table.

The first logger bug: rounds were written after the MLE update, so a greedy fire on the first batch had an empty strict-before window (396/480 seeds). The fix records a pre-update snapshot on a separate RNG, so the learning draws are unchanged, and the verified round-zero state is actually scored. After that fix, **480/480** strict-before scores are finite. The first learning round still trips the greedy label in **396/480** seeds (82.5%), so for those seeds the pre-event score is the initialization κ alone.

| dynamics | powered cells (d, β) | AUROC [CI] | drift rate | PASS |
|----------|----------------------|------------|------------|------|
| temp 0.02 | (8, 0.5) | 0.484 [0.305, 0.667] | 0.325 | no |
| temp 0.02 | (32, 0.5) | 0.499 [0.316, 0.692] | 0.325 | no |
| temp 0.02 pooled | those two | 0.491 [0.360, 0.623] | | no |
| ent 0.3 | (8, 0.5) | 0.473 [0.288, 0.658] | 0.325 | no |
| ent 0.3 | (32, 0.5) | 0.551 [0.301, 0.797] | 0.200 | no |
| ent 0.3 pooled | those two | 0.512 [0.353, 0.668] | | no |
| ent 0.1 | (8, 0.5) | 0.522 [0.343, 0.701] | 0.350 | no |
| ent 0.1 | (32, 0.5) | 0.442 [0.248, 0.647] | 0.325 | no |
| ent 0.1 pooled | those two | 0.482 [0.355, 0.615] | | no |

β=1 cells have 0–2 positives and are **underpowered**. No cell has AUROC ≥ 0.8. Every powered CI covers 0.5. **Q2 FAIL** under the original rule. Cross-teacher pooling was not used.

Guard: `test_preupdate_round_keeps_a_finite_preevent_score` (seed 21147628 fires greedy on the first update and still has a finite strict-before score).

---

## 6. Replication and limitations

`results/replication/c9/replicate_c9.py` recomputes R_max, G1–G5, the sweep drift rates, the ceiling focus cell, the MLP drift rates, and the powered Q2 AUROCs from `C9_PLAN.md` and the per-seed NPZs. It does not import `nsd.toy.closed_loop`. **replication_ok = true** (0 mismatches).

Limitations:

- n=40. The one greedy-0.50 cell has a CI from 0.35 to 0.65.
- R_max is a numerical maximum on the action subspace (grid, basis, and an out-of-span check), reported next to the simplex bound.
- Q9 in this study is T=12, which is the job set locked in `sim_c9.py`. Q8 covers T=12 and T=48.
- 82.5% of Q2 seeds trip the primary label on the first learning round. The pre-event score is then a single initialization κ. The test had a valid window and failed; it did not measure a long lead during learning.
- Walker was not run. Nothing here is a robot result.

---

## Toy claims that are safe for the paper

Safe as negative or methodological results:

1. Legacy fire 0.15 on the C8 regret scale is 0.96 of R_max at temp 0.2. C8’s “windowed drift_frac = 0” is a property of that threshold. The secondary label fires in that same cell (0.57 at d=32, β=0.5).
2. Under the primary greedy label, the linear high-d toy does not hold a stable drift event at the ≥0.5 bar across this concentration sweep. A fix that halves regret where drift occurs is not established (Q8 and Q9 fail; the ceiling reading that survives is one cell).
3. Within-teacher κ_abs, scored before the first greedy fire and with round-zero r̃ below 0.5 on every gated seed, has AUROC about 0.5.
4. C8 oracle sanity (θ★ has regret 0; the metric rewards knowing the answer) and the C6 gated-κ AUROC root cause (no midranks, ties at 0) stay as previously accepted.

Not safe:

- C4–C7 legacy HD regret, the soft-teacher-only ceiling, and C8 “drift_frac 0 means drift is absent.”
- Any sentence that a closed-loop intervention fixes drift in this toy.
- A claim that drift self-reinforces once the policy concentrates, in either the linear toy or this MLP+Mistake route.
