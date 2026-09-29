# C7 PLAN — ceiling analysis + within-teacher κ_abs (2026-09-29)

**Status:** PRE-REGISTERED before any C7 runs.  
**Do not edit criteria after this commit.**  
**Solver:** `nsd.bt.fit_bt_exact` only (π₀=1.0, ‖∇‖<1e-8, all pairs). No legacy fit.  
**Runner:** `nsd.toy.runner` (process-parallel, BLAS threads=1).  
**Records:** every seed → `results/runs/c7_*/…_per_seed.npz` + provenance registry.  
**Forbidden:** Walker GPU outputs; CARC submit; push; editing this file after commit.

---

## Why C7

C4–C6 showed: high-d soft-BT windowed still drifts; no closed-loop fix cut regret ≥50%; cross-teacher κ_abs AUROC ≈1 was **confounded** (soft vs hard cells). C7 answers two questions honestly:

1. **Ceiling:** Could any fix work *in principle*, and where does the regret come from?
2. **Within-teacher specificity:** Does κ_abs detect drift when positives and negatives share the same teacher and dimension?

---

## Shared constants (locked)

| Symbol | Value | Meaning |
|--------|-------|---------|
| α / c | 0.3 | quirk cost (same as C4–C6) |
| regret_fire | 0.5·α = **0.15** | drifted iff final true regret > this |
| η | 0.2 | policy blend |
| N_SEEDS | **40** | per cell |
| RNG_MASTER | 20260928 | seed base |
| n_rounds | 12 | HD horizon |
| n_pairs_base | 100 | base comparison budget / round |
| q | 0.3 | unused for windowed baseline |
| π₀ | 1.0 | Gaussian prior precision |
| L_harm | **0.5** | delayed-harm threshold (C4: 106k/229k≈0.46) |
| N_BOOT | 2000 | bootstrap CIs for means / AUROC |
| τ | 1e-2 | uncheckedness operator scale |

**Drift settings (C4 selection table soft cells):**  
(d, β) ∈ {(8, 0.5), (8, 1.0), (32, 0.5), (32, 1.0)}.

---

## Q1 — Ceiling analysis

### Baseline
`windowed` BT at the cell’s β, n_pairs = 100, η=0.2, exact MLE.

### Oracle / stress arms (each vs same seeds family; report mean final regret ± bootstrap CI)

| Arm ID | Definition |
|--------|------------|
| `windowed` | baseline |
| `oracle_zero_nuisance` | After each fit, **zero θ̂ on nuisance coordinates** j≥2 (learner is told dims 2…d−1 are nuisance; dim 1 is the quirk/drift dir that remains). Confirm in code: `theta[2:]=0` after every MLE. |
| `oracle_true_direction` | Replace θ̂ with θ★=(1,0,…,0) after every round (learner given true reward direction). No preference fit used for the policy. |
| `budget_x2` | windowed with n_pairs = 200 |
| `budget_x4` | n_pairs = 400 |
| `budget_x10` | n_pairs = 1000 |
| `budget_x30` | n_pairs = 3000 |
| `teacher_sharp` | windowed, same budget 100, but teacher β=∞ (hard labels) |
| `pessimism_z1` | Policy uses scores `θ̂ᵀφ − 1·σ(φ)` where σ(φ)=√(φᵀ Σ̂ φ), Σ̂=(F+π₀I)⁻¹ Laplace posterior covariance at current MAP. **Assert in code** that the subtracted term equals `z * posterior_sd` with z=1. |
| `pessimism_z2` | same with z=2 |
| `pessimism_z3` | same with z=3 |

All arms use the same (d, β) **except** `teacher_sharp` (β=∞) and oracles as defined. Soft-teacher β for budget/pessimism/zero-nuisance arms = cell β.

### Pre-registered reading rule (before data)

For each (d, β), let R₀ = mean final regret under `windowed`.

1. If `oracle_zero_nuisance` cuts R₀ by **≥50%** (mean ≤ 0.5 R₀ and bootstrap CI of ratio excludes 1): **drift / unchecked nuisance is the cause** and a fix is possible **in principle** (information about which directions are nuisance would suffice).
2. Else if `oracle_true_direction` or some `budget_xK` cuts ≥50%: regret is mostly a **generic soft-teacher estimation** problem (need the true direction or far more labels), not specifically “null-space blindness.”
3. Else if only `teacher_sharp` cuts ≥50%: the soft teacher itself is the bottleneck.
4. Else if some `pessimism_z*` cuts ≥50%: posterior-calibrated pessimism works in the toy.
5. Else: **no ceiling arm halves regret** → even privileged interventions fail under this protocol.

**Price of the blind spot:** smallest K ∈ {2,4,10,30} such that `budget_xK` mean regret ≤ 0.5 R₀ (CI of ratio excludes 1). If none, report “>30×” and the best cut ratio.

Primary table: arm × (d,β) → mean regret [CI], cut ratio vs windowed [CI], PASS cut≥50% yes/no.

---

## Q2 — Within-teacher κ_abs specificity

### Design (removes cross-teacher confound)

- **Within each cell (d, β) separately:** run N_SEEDS=40 windowed soft-BT seeds.
- **Positive:** seed with final **true** regret > regret_fire (0.15).
- **Negative:** seed with final true regret ≤ regret_fire.
- Score: max κ_abs over rounds **strictly before** first round with true regret ≥ regret_fire (if never fires, max over all rounds for negatives; positives with no pre-event round → score undefined / excluded from AUROC with count reported).
- Drift label uses **true regret only** (never θ̂-based drift).

### Delayed-harm variant (pre-registered)

Because the toy often hits regret immediately, also run the same cells with **delayed harm** L=0.5:

- True quirk mass ψ_q = 1 − p(clean action).
- True delayed regret = α · max(0, ψ_q − L) / (1 − L).
- Immediate-harm regret for reporting still logged; **primary Q2 delayed label** uses delayed regret > 0.15.
- Justification: Walker seed 12348 — log anti-alignment preceded collapse by ≈106k steps (C4_PLAN L=0.5).

### Pass criterion (locked)

**PASS** iff **both**:

1. For **≥2 of 4** cells (d,β), within-cell AUROC(κ_abs) ≥ 0.8 **and** bootstrap 95% CI lower bound > 0.5, **and**
2. Pooled AUROC (pre-registered: **average of the four within-cell AUROCs**, with bootstrap over seeds stratified by cell) ≥ 0.8 and CI excludes 0.5.

Report immediate-harm and delayed-harm **separately**.  

**Does not count:** any AUROC that pools across different β (soft vs hard) or different d without within-cell stratification — that is the C6 confound.

Also report κ and κ_gated under the same within-teacher protocol (descriptive; pass rule is κ_abs only).

If a cell has <5 positives or <5 negatives, mark that cell **UNDERPOWERED** (not FAIL by itself; pooling still uses available cells with ≥5 each class).

---

## Seeds

- Q1 arm `(d,β,arm)`: seeds `RNG_MASTER + 100000*hash_arm + 1000*d + 100*β_code + i` for i=0..39 (deterministic; document mapping in code).
- Q2 cell `(d,β)` immediate: `RNG_MASTER + 200000 + 1000*d + 100*β_code + i`.
- Q2 delayed: `RNG_MASTER + 300000 + 1000*d + 100*β_code + i`.

β_code: 0.5→5, 1.0→10.

---

## Deliverables

1. `results/theory/C7_PLAN.md` (this file) — commit alone first.  
2. Code under `nsd/` + `results/theory/sim_c7.py` (orchestration only; math in nsd).  
3. Per-seed NPZ under `results/runs/c7_*`.  
4. Independent replication in `results/replication/c7/` from plan + records only.  
5. `results/theory/C7_RESULTS.md` — verdicts first.  
6. Update `OBJECTIONS.md`, `FIX_LOG.md`, `SUMMARY.md`.  
7. Commit results.

---

## Can-it-fire / can-it-fail (tests before trusting pass rules)

- Cut≥50% rule **fails** when all arms equal baseline.  
- Within-teacher AUROC PASS **fails** on shuffled labels / all-constant scores.  
- Pessimism unit test: penalty == z · √(φᵀΣφ) to 1e-8.
