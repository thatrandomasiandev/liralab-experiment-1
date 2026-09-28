# Locked plan: Fork A held-out freeze-RM grid (Walker Mistake)

**Status:** Locked for CARC submission (2026-09-22).  
**Claim under test:** A freeze-time RM usefulness score \(M\) ranks / predicts post-freeze true return better than held-out pairwise preference accuracy — on seeds **never used to develop \(M\)**.  
**Falsifier:** On the held-out grid, Spearman(\(M\), final true return) ≤ Spearman(acc_heldout@freeze, final true return) within noise (or \(M\) fails to separate fail vs ok when held-out ties).

Do **not** tune thresholds, feature choices, or metric definitions on these seeds. Development stays on the six listed below.

---

## 0. Seed partitions (hard lock)

### Development (metric design / autopsy only — **never** test metric eval)

| ε | seeds | local role |
|---|-------|------------|
| 0.2 | **12348** (fail), **20011**, **20012** | pair + freeze predictors |
| 0.0 | **12345**, **20001**, **20002** | Oracle control |

Also **not** held-out for ε=0.2 Fork A (different ε, prior sweep): 12346 (ε=0.05), 12347 (ε=0.1).

### Held-out test (ε=0.2 Walker Mistake) — **default if CARC inventory empty**

| Phase | n | seeds | purpose |
|-------|---|-------|---------|
| **H1 diagnostic** | 3 | **21021, 21022, 21023** | wire scoring + directional check only |
| **H2 paper-scale** | +5 → **n=8** | **21024, 21025, 21026, 21027, 21028** | prediction claim floor |
| **H3 optional expand** | +2 → n=10 | **21029, 21030** | if H2 underpowered / mixed |

Disjoint from all development and sweep seeds above. Block `2102x` = held-out Walker ε=0.2.

### Optional ε=0 held-out control (defer unless H1 needs Oracle contrast)

| Phase | seeds |
|-------|-------|
| C1 (n=3) | **21101, 21102, 21103** |

Submit only after H1 finishes and only if the metric claim needs an Oracle held-out arm (not required to kill “held-out acc is enough” on Mistake).

---

## 1. Inventory: what exists vs must train

### Known on local sync (treat as **development artifacts**, not held-out)

Under `results/raw/multiseed/.../label_smooth_0.0/schedule_0/`:

- ε=0.2 multiseed: seeds **12348, 20011, 20012** — each has  
  `checkpoints/actor_190000.pt`, `reward_model_190000_{0,1,2}.pt`,  
  `reward_update_metrics.csv`, `causal_window.csv`, `train.csv`, `eval.csv`, final `*_500000.pt`.
- ε=0.0 multiseed: **12345, 20001, 20002** — same protocol.

### CARC inventory (required before claiming “already trained”)

We do **not** have live CARC listing from this session. **Default assumption: no held-out `2102x` / `2110x` runs exist.**

On Discovery, before / after submit:

```bash
ROOT=/project2/biyik_1165/jjt_373/LIRALab-Experiment-1
find "$ROOT/BPref/exp/walker_walk" -type d -name '*seed2102*' 2>/dev/null
find "$ROOT/BPref/exp/walker_walk" -type d -name '*_seed2*' 2>/dev/null | sort
# Confirm freeze files for each candidate:
#   checkpoints/reward_model_190000_{0,1,2}.pt
#   checkpoints/actor_190000.pt
#   reward_update_metrics.csv
```

If any `2102x` already completed with full 500k + freeze RMs → **reuse**; do not retrain. If partial (missing 190k ensemble or metrics) → **retrain that seed** under this job (same Hydra overrides).

**Must newly train (default):** all H1 seeds **21021–21023** (and later H2/H3 as scheduled).

---

## 2. Protocol (identical to multiseed)

Copy of `carc/jobs/causal_pebble_walker_multiseed.job` Hydra block; only seed list / experiment tag change.

| Knob | Value |
|------|-------|
| env | `walker_walk` |
| teacher | Mistake, `teacher_eps_mistake=0.2` (H1/H2); optional `0.0` for C1 |
| `teacher_beta=-1`, `teacher_gamma=1`, skip/equal = 0 | |
| `num_train_steps` | 500000 |
| `num_unsup_steps` | 9000 |
| `num_interact` | 20000 |
| `max_feedback` | 1000 |
| `reward_batch` | 100 |
| `reward_update` | 50 |
| `feed_type` | 0 |
| actor/critic lr | 0.0005 |
| `activation` | tanh |
| `enable_causal_metrics` | true |
| `val_fraction` | 0.2 |
| `fixed_ref_size` | 256 |
| `onpolicy_acc_pairs` | 64 |
| `onpolicy_acc_episodes` | 3 |
| `save_rm_every_update` | true |
| `eval_frequency` | 20000 |
| **freeze_step** | **190000** (last RM update; feedback budget exhausted) |
| experiment tag | `PEBBLE_causal_heldout_m0.2` (ε=0: `..._m0`) |

Job: `carc/jobs/causal_pebble_walker_heldout.job`  
Submit H1: `#SBATCH --array=0-2` (seeds 21021–21023).  
Submit H2: expand array / seed list to 21024–21028.

Walltime: **48h / V100** per seed (same as multiseed). H1 ≈ **3 GPU-days**; H2 add-on ≈ **5 GPU-days**.

---

## 3. Minimum n

| Scale | n (ε=0.2 held-out) | What it supports |
|-------|--------------------|------------------|
| **Diagnostic** | **3** (H1) | Wiring; whether \(M\) and held-out disagree in the same direction as on development; **not** a finding |
| **Paper-scale prediction** | **≥8** (H1+H2) | Primary: Spearman / rank of freeze \(M\) vs final true return, vs held-out acc baseline; report mean±variability only with this floor |
| **Strong paper / mixed fail rate** | **10** (add H3) | If H2 has 0 fails or all fails, expand so the grid has outcome diversity |

**Rule:** Never pool development six into the test Spearman. Optional: report development as *exploratory* in appendix only.

Collapse definition (same as prior writeups): post-150k roll20 true mean &lt; 100 → fail; else success. Final true return from eval/train logs at end of 500k.

---

## 4. Second task (quadruped) — **defer**

| Option | Recommendation |
|--------|----------------|
| **quadruped-walk**, Mistake ε=0.2, n=3 | **Defer** until Walker H1 shows \(M\) beats held-out (or clearly fails) |

**Why defer:** Bank TAC already failed offline; Fork A needs a clean Walker held-out grid first. Quadruped doubles cost (~+3×48h V100) without fixing the eval split.  
**When to include:** After H1 analysis is written; then lock seeds **22021, 22022, 22023**, same Hydra, `env=quadruped_walk`, experiment `PEBBLE_causal_heldout_quad_m0.2`. That is Fork C narrow, not a substitute for H1.

---

## 5. Exact CARC deliverables (scoring inputs)

### Run root (Hydra)

```
$ROOT/BPref/exp/walker_walk/H1024_L2_lr0.0005/teacher_b-1_g1_m0.2_s0_e0/label_smooth_0.0/schedule_0/
  PEBBLE_causal_heldout_m0.2_init1000_unsup9000_inter20000_maxfeed1000_seg50_acttanh_Rlr0.0003_Rbatch100_Rupdate50_en3_sample0_large_batch10_seed{SEED}/
```

Local mirror after sync:  
`results/raw/multiseed/.../schedule_0/` (or dedicated `results/raw/heldout/` if sync script remaps — keep seed id in dirname).

### Required files per seed (accept run only if all present)

| File | Role |
|------|------|
| `checkpoints/reward_model_190000_0.pt` | freeze RM ensemble member 0 |
| `checkpoints/reward_model_190000_1.pt` | freeze RM ensemble member 1 |
| `checkpoints/reward_model_190000_2.pt` | freeze RM ensemble member 2 |
| `checkpoints/actor_190000.pt` | freeze actor (on-policy / probe rollouts) |
| `checkpoints/critic_190000.pt` | optional for probes; keep |
| `reward_update_metrics.csv` | freeze row: `acc_heldout`, `acc_onpolicy`, `acc_fixed_ref`, `acc_train` at step≈190000 |
| `causal_window.csv` | episode Σˆr↔Σr / Goodhart windows |
| `train.csv` / `eval.csv` | final true return label |
| `checkpoints/actor_500000.pt` (or final eval) | confirms full runway after freeze |

### Freeze scoring row

From `reward_update_metrics.csv`, take the row with `step == 190000` (or last update ≤190000). Columns used as **baselines**, not as \(M\): `acc_heldout`, `acc_onpolicy`, `acc_fixed_ref`.

Primary outcome label: final true episode return (same aggregation as `multiseed_summary.json`).

### Sync back (after H1)

```bash
# from laptop, after CARC jobs finish
./carc/scripts/sync_to_carc.sh   # or reverse rsync of heldout run dirs + carc/logs
```

---

## 6. Analysis gate (after H1 completes)

1. Confirm disjoint seeds and complete freeze file checklist.  
2. Compute for each held-out seed: freeze held-out acc, candidate \(M\) (pre-registered on development only), final true return, fail/success.  
3. **Diagnostic only:** does rank(\(M\)) match rank(return) better than rank(held-out)? n=3 → yes/no directional, **not** publishable.  
4. If directional yes → submit H2 (n→8). If no → kill or redesign \(M\) on development only; do not farm more held-out seeds until a new pre-reg.

---

## 7. Submit commands

```bash
ssh <NETID>@discovery.usc.edu
cd /project2/biyik_1165/jjt_373/LIRALab-Experiment-1
# sync latest job file first from laptop
sbatch carc/jobs/causal_pebble_walker_heldout.job   # array 0-2 = H1
squeue -u $USER
```

H2: edit `SEED_LIST` / `#SBATCH --array` in the job (or second job file) to **21024–21028** only after H1 gate.

---

## Ready / Not evidence / To claim

1. **Ready:** Development six + freeze RMs; locked held-out seed IDs; identical Hydra protocol; CARC job for H1.  
2. **Not evidence yet:** Any Spearman or “\(M\) beats held-out” from H1 n=3; quadruped; TAC bank.  
3. **To claim a finding:** Pre-registered \(M\) + **n≥8** held-out ε=0.2 Walker Mistake (H1+H2), development excluded from test, mean±variability / Spearman vs held-out baseline.
