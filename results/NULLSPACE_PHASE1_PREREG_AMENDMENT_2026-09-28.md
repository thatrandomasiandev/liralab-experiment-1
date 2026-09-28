# Amendment to NULLSPACE_PHASE1_PREREG.md

**Date:** 2026-09-28  
**Parent prereg:** `results/NULLSPACE_PHASE1_PREREG.md` (committed in `4c851ca`, locked before any Phase 1 GPU run)  
**Data seen before this amendment:** none. No Phase 1 job submitted; CARC `squeue` empty; no `nullspace` under CARC `BPref/exp`. Local smoke only (wiring).  
**Why an amendment (not an edit):** the parent prereg is already committed. Repo rule: never edit a committed `*PREREG*.md`; amend with a dated file.

Revised 2026-09-28 before any Phase 1 run: fixed per-member computation and collapse source.

---

## What changed

### 1. Per-member Fisher / U / m (replaces “reference member 0”)

**Was (parent § Fisher / Primary scalars):** F and U from ensemble member 0; m from member 0’s features; κ_k used w_k against that shared m/U (feature-space mix). ρ_m* repeated member 0.

**Now:** for each member k independently:

- F_k from member k’s g on train preference pairs  
- τ_k = 0.05 × mean positive eigenvalue of F_k  
- U_k = τ_k (F_k + τ_k I)⁻¹  
- m_k = mean_ep g_k(archive_t) − mean_ep g_k(archive_{t−Δ})  
- κ_k = (w_kᵀ U_k m_k) / (w_kᵀ m_k)  
- ρ_k = ‖U_k m_k‖ / ‖m_k‖  

Primary aggregates unchanged in name:

- `kappa_mean` = mean_k κ_k  
- `rho_mean` = mean_k ρ_k  
- `ens_spread_wTm` = std_k(w_kᵀ m_k)  

Member-0 columns (`kappa_m0`, `rho_m0`, …) retained.

### 2. Collapse definition (replaces archive roll-20)

**Was:** rolling mean over 20 *archive* true-return means (20 × `num_interact` ≈ 400k steps at Phase 1 spacing) — never fills in a 260k run.

**Now (Exp1 / `exp1_ruiqi_three_asks.py`):** from the run’s training-episode log (`train.csv` column `true_episode_reward`; fallback `causal_window.csv` column `true_return` if `train.csv` empty):

> Collapse = first env step **≥ 150 000** where the rolling mean over the last **20 training episodes** of true episode return **< 100**.

Sanity expectation unchanged: 12348 meets collapse; 20011 and 20012 do not.

### 3. Nearest-archive lag rule (replaces exact `archive_{t−Δ}`)

**Was:** require exact file `archive_{t−Δ}.npz`; silently skip if missing.

**Now:** for lag Δ, use the archive whose step is **nearest to t−Δ within ± num_interact/2**. Log `prev_archive_step`, `target_prev_step`, and `actual_lag`. Rows without a match in that window are skipped. On a **full** run (max archive step ≥ Δ + num_interact), the probe **errors** if fewer than 5 primary rows remain.

Primary Δ = 40 000; sensitivity Δ = 20 000; τ scales unchanged.

---

## What did not change

- Seeds, env, budget, PASS rule structure (pre-collapse max κ separation; freeze κ inequality).  
- Soft U definition and τ scale 0.05 for primary.  
- “No Phase 1 claim of generality / method / proof.”

## Artifact

Probe: `results/probe_nullspace_drift.py` (post-fix commit). Parent prereg left untouched.
