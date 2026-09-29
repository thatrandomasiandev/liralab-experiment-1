# C8 RESULTS — scale-invariant HD metric (2026-09-29)

**Prereg:** `C8_PLAN.md` (commit `a98224f`, locked before code).  
**Metric:** unit-normalize θ̂ before softmax; regret vs π★ = softmax(θ★_dir) (regret(π★)=0). Legacy aliases retained.  
**Records:** `results/runs/c8_*`. **Summary:** `sim_c8_summary.json`. **Replication:** `results/replication/c8/` (OK).

---

## 1. Sanity suite (old vs new)

| Test | Corrected | Legacy |
|------|-----------|--------|
| S1 π(θ★) regret ≈ 0 | **PASS** (0.0) | **FAIL** (0.141 ≫ 0) |
| S2 uniform near-max | **PASS** (≥½ R_max) | (not required) |
| S3 scale invariance | **PASS** | **FAIL** (‖θ‖ changes regret) |
| S4 zero-nuisance helps junk quirk dir | **PASS** | n/a |

Permanent guards: `tests/test_oracle_env_sanity.py` (fail legacy / pass corrected).  
**Incident class:** *environment whose metric does not reward knowing the answer.*

---

## 2. Re-derivation table (vs confounded originals)

| Block | Original (confounded) | C8 corrected | Tag |
|-------|----------------------|--------------|-----|
| C4 windowed drift_frac (d,β)∈C4 soft cells | ≳0.6–1.0; regret≳0.16–0.21 | drift_frac **0.00** all four cells; mean regret **0.021–0.078** (all < fire 0.15) | **reversed** |
| Estimate-direction quirk (θ̂_dir[1]) | (not primary) | mean ≈ −0.03…0.03; est_drift_frac ≤0.15 | direction also recovers |
| C5 Q8 cross-time / contrast | FAIL (cuts ≲12%) | FAIL (T12/T48; 0 pass cells; cuts ≈0.67–1.07) | **unchanged** |
| C5 Q9 checked / ensemble / pessimism z | FAIL | FAIL (no λ / z with ≥2 cut cells) | **unchanged** |
| C7 ceiling reading | soft_teacher_bottleneck all cells | **nuisance_cause_fix_possible** all cells (zero-nuisance cuts ≥50%) | **reversed** |
| C7 price of blind spot | >30× | **2 / 4 / 30 / 10** (d8β0.5 / d8β1 / d32β0.5 / d32β1) | **changed** |
| C7 oracle_true_direction | cut ≈0.73–0.93 (no) | cut ≈0.11–0.28 (**yes**) | **reversed** |
| C7 teacher_sharp only fix | yes | still cuts; but **not** the only fix | **changed** |
| C7 Q2 within-teacher κ_abs | FAIL / empty pre-event | FAIL / underpowered (0 positives under fire; delayed still fire@0 from init) | **unchanged** (still FAIL) |

### C4 windowed (n=40)

| d | β | drift_frac [CI] | mean regret [CI] | tag |
|---|---|-----------------|------------------|-----|
| 8 | 0.5 | 0.00 | 0.061 | reversed |
| 8 | 1.0 | 0.00 | 0.021 | reversed |
| 32 | 0.5 | 0.00 | 0.078 | reversed |
| 32 | 1.0 | 0.00 | 0.059 | reversed |

### C7 ceiling (primary cuts; n=40)

Zero-nuisance and true-direction **PASS** cut≥50% in all four cells. Budget multipliers now buy ≥50% cuts (price K above). Pessimism z∈{1,2,3} still fails the cut rule. Full table in `sim_c8_summary.json` → `ceiling.table`.

Reading rule 1 fires: **knowing which directions are nuisance is enough in principle** under the corrected metric.

---

## 3. C6 gated-κ AUROC 0.945 — root cause

**Difference name:** `AUROC_without_midranks_under_gated_nan_as_zero_ties`

| Item | C5_PLAN | sim_c5 / C6 audit | nsd / replicator |
|------|---------|-------------------|------------------|
| Gate | θ̂ᵀm > 2·SE | same | same (SE floor **1e-12** vs sim_c5 **1e-6**) |
| Undefined | −∞ / exclude | `use_nan_as_zero=True` → **0** | nan then midrank / exclude |
| Ranking | Mann–Whitney | `auroc_scores`: **sequential arange ranks, no midranks** | `nsd.stats.auroc` **midranks** |

**Demo (many tied zeros + some high positives):** midrank AUROC ≈ **0.69**; broken sequential ≈ **0.96** (looks like PASS ≥0.8). This matches 0.945 vs ~0.53.

**Also affected by same AUROC helper:** C6 R7 κ and κ_abs AUROCs (κ_abs had few ties → midrank≈broken≈1.0 still). **Not affected:** Q8/Q9 cut ratios (no AUROC).

**Guard:** `tests/test_auroc_midranks_guard.py` (broken path can-fire ≥0.9; library midrank <0.75).

---

## 4. Replication

`results/replication/c8/replicate_c8.py` from plan + NPZ only.  
`replication_ok: true` (0 mismatches). Sanity corrected≈0 / legacy≫0 confirmed.

---

## 5. Limitations

1. Regret fire 0.15 was calibrated under the **legacy** scale-dependent metric; under corrected soft regret, windowed soft-BT never crosses it — so “no drift” is partly threshold+metric joint. Estimate-direction also recovers here.  
2. Q2 delayed still has empty pre-event windows because **init** θ₁=0.8 makes delayed regret high at round 0 even when finals recover.  
3. Slightly negative teacher_sharp regret (~−0.003) is a blend / soft-π★ gap (π★ ≠ greedy BR); secondary greedy regret is reported in round records.  
4. Toy ≠ Walker; no GPU outputs used.

---

## Paper-safe toy claims (post-C8)

**Safe:**

1. Legacy HD softmax was **scale-confounded**; oracle-θ★ sanity is mandatory (now guarded).  
2. Under **scale-invariant** policy+regret, C4 soft cells do **not** show regret_fire drift; C7’s soft-teacher-only ceiling reading is **withdrawn**.  
3. Under the corrected metric, **nuisance-zeroing and true-direction oracles** do cut residual soft regret ≥50% — a null-space-style fix is possible **in principle** in the toy.  
4. Cross-time (Q8) and pessimism (Q9) still do **not** meet the ≥50% cut rule.  
5. C6 κ_gated 0.945 is **not** a valid Mann–Whitney AUROC (midrank bug + nan→0 ties).

**Not safe / withdrawn:**

- C4–C7 claims that high-d soft-BT **windowed regret** drifts above fire (legacy metric).  
- C7 “only sharp teacher halves regret / soft-teacher bottleneck.”  
- C6 κ_gated AUROC PASS (0.945).

---

## Ready / Not evidence / To claim

1. **Ready:** corrected metric + sanity guards; C8 re-derivation tables; gated AUROC root cause + guard; replication.  
2. **Not evidence yet:** within-teacher κ_abs lead (still no pre-event window under init); Walker.  
3. **To claim a Walker method:** need Phase-1+ evidence under a metric that passes the oracle-θ★ sanity; do not cite legacy C4–C7 regret numbers.
