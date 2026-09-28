# Phase 1 pre-registration: null-space drift kill test

**Locked:** 2026-09-28, before any Phase 1 GPU run.  
**Plan:** `results/NULLSPACE_DRIFT_PLAN.md` §4, §7 Phase 1.

---

## Runs

| Seed | Role | ε (Mistake) | Steps |
|------|------|-------------|-------|
| 12348 | development fail | 0.2 | 260000 |
| 20011 | development ok | 0.2 | 260000 |
| 20012 | development ok | 0.2 | 260000 |

Same Walker-walk PEBBLE protocol as `carc/jobs/causal_pebble_walker_multiseed.job` except `num_train_steps=260000`, `dump_nullspace=true`, `experiment=PEBBLE_nullspace_phase1_m0.2`.

---

## Artifacts (from Phase 0 hooks)

- `checkpoints/prefbuf_{step}.npz` — train/val preference segments at each RM update.
- `checkpoints/archive_{step}.npz` — last 20 **complete** episodes (true rewards in `r_flat`) every `num_interact` env steps, including after RM freeze.
- `checkpoints/reward_model_{step}_{k}.pt` — ensemble RM (existing `save_rm_every_update`).

Analysis script: `results/probe_nullspace_drift.py`.

---

## RM and features (per checkpoint)

- Ensemble: 3 members, MLP 3×256 LeakyReLU, tanh output (BPref `gen_net`).
- Penultimate φ ∈ ℝ²⁵⁶; pre-tanh logit z = wᵀφ + b.
- Per-segment gradient feature: g(σ) = Σₜ tanh′(zₜ) φ(sₜ, aₜ).
- Per-episode feature: g(ep) = g(full episode trajectory) (same formula on all steps in episode).

All φ, z, g computed with the **current** RM weights at the loaded checkpoint (not a frozen feature map).

---

## Fisher and unchecked operator

- Train pairs only: rows of `prefbuf` (`buffer_seg1`, `buffer_seg2`), excluding val.
- Δgᵢ = g(σ₁ᵢ) − g(σ₂ᵢ).
- F = Σᵢ Δgᵢ Δgᵢᵀ ∈ ℝ²⁵⁶ˣ²⁵⁶.
- Regularization: τ = **0.05 × mean eigenvalue of F** (positive eigenvalues only).
- Unchecked operator: **U = τ (F + τI)⁻¹** (soft uncheckedness, plan §3.4).

Reference member for F and U: **ensemble member 0** (primary). Metrics reported per member and as unweighted mean across members.

---

## Policy movement m

- Lag **Δ = 40 000** env steps (primary).
- At archive step t, load `archive_{t}.npz` and `archive_{t−Δ}.npz` if present.
- m = mean_{ep ∈ archive(t)} g(ep) − mean_{ep ∈ archive(t−Δ)} g(ep), using the **same** RM at step t for both archives.

If `archive_{t−Δ}` is missing (early training), skip row t for primary analysis.

---

## Primary scalars (per archive step t, RM step ≤ t)

- **Drift fraction:** ρ = ‖U m‖ / ‖m‖ (skip if ‖m‖ < 1e−12).
- **Unchecked-gain share:** κ = (wᵀ U m) / (wᵀ m) (skip if |wᵀ m| < 1e−12).
- **Ensemble spread:** std_k(w_kᵀ m) across k ∈ {0,1,2}.
- **True return (monitoring only):** mean per-episode Σ true reward in `archive_{t}`; **change** vs archive at t−Δ.

Sensitivity (reported, not used for PASS): τ scale ∈ {0.01, 0.20} × mean eig(F); Δ = 20 000.

---

## Collapse definition (monitoring)

First env step **≥ 150 000** where the **rolling mean of true episode return** (window 20, from archive means) **< 100**.

Sanity expectation on development seeds: **12348** meets collapse definition; **20011** and **20012** do not.

---

## PASS rule (primary)

On **member-mean κ** (`kappa_mean` in probe CSV, primary Δ=40k, τ scale 0.05):

1. **Pre-collapse separation:** max κ on **12348** over steps **[100 000, 190 000]** exceeds max κ on **both** 20011 and 20012 over the same interval.
2. **Freeze separation:** κ at the last archive step with t ≤ **190 000** (or closest RM checkpoint before freeze) is **higher on 12348 than on 20011** by a margin we will report (no single threshold pre-specified beyond strict inequality).

If either condition fails → **FAIL** Phase 1; do not launch Phase 4 method pilot without redesign (plan §9).

---

## Predictions (qualitative, locked)

- 12348: κ rises before collapse (~229k), ideally aligned with log anti-alignment onset (~123k).
- 20011 / 20012: κ stays lower in [100k, 190k]; unchecked gain not dominant.
- Held-out accuracy at freeze may still tie; κ is not required to correlate with held-out acc on these three seeds.

---

## What we will not claim from Phase 1 alone

- Generalization to held-out seeds (Phase 3 / Fork A grid).
- Causal proof of mechanism (Phase 2 theory).
- Method improvement (Phase 4).
