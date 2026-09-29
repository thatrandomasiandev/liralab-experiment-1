# LIRALab Experiment 1 — PEBBLE reward accuracy vs overoptimization

Preference-based RL on top of [B-Pref](https://github.com/rll-research/BPref) / [PEBBLE](https://arxiv.org/abs/2106.05091).  
Repo: [github.com/thatrandomasiandev/liralab-experiment-1](https://github.com/thatrandomasiandev/liralab-experiment-1)

**Observation:** pairwise preference accuracy can hide poor trajectory-level reward ordering, and downstream RL may amplify that mismatch.

**Goal now:** turn that into a general principle or a concrete method (not another single failure autopsy). See [results/RESEARCH_NEXT.md](results/RESEARCH_NEXT.md).

---

## Start here

| What you want | Link |
|---------------|------|
| Live results site (plots + readout) | https://liralab-pebble-results.vercel.app |
| First sweep readout (ε ∈ {0, 0.05, 0.1, 0.2}) | [results/POSTDOC_READOUT.md](results/POSTDOC_READOUT.md) |
| Multi-seed follow-up (ε=0 vs 0.2) | [results/POSTDOC_FOLLOWUP.md](results/POSTDOC_FOLLOWUP.md) |
| Pair autopsy (fail 12348 vs ok 20011) | [results/POSTDOC_PAIR_ANALYSIS.md](results/POSTDOC_PAIR_ANALYSIS.md) |
| Timing + predictors + next steps | [results/POSTDOC_PAIR_FOLLOWUP2.md](results/POSTDOC_PAIR_FOLLOWUP2.md) |
| Checkpoint timing diagnostic | [results/CHECKPOINT_TIMING_READOUT.md](results/CHECKPOINT_TIMING_READOUT.md) |
| Lit notes (RM eval for RL) | [results/LIT_NOTES_RM_FOR_RL.md](results/LIT_NOTES_RM_FOR_RL.md) |
| Early insights note | [results/INSIGHTS.md](results/INSIGHTS.md) |

Suggested reading order: **readout → follow-up → pair analysis → pair follow-up 2 → checkpoint timing → lit notes**.

---

## Figures (click through GitHub)

### First Mistake sweep
- [overview_sweep.png](results/figures/overview_sweep.png)
- [final_accuracies.png](results/figures/final_accuracies.png)
- [heldout_vs_return.png](results/figures/heldout_vs_return.png)
- [final_heldout_vs_return.png](results/figures/final_heldout_vs_return.png)
- [within_window_last.png](results/figures/within_window_last.png)
- [acc_vs_return_correlation.png](results/figures/acc_vs_return_correlation.png)
- [acc_metrics_vs_return_late.png](results/figures/acc_metrics_vs_return_late.png)

### Multi-seed (ε=0 and ε=0.2)
- [multiseed_overview.png](results/figures/multiseed_overview.png)
- [multiseed_true_return_curves.png](results/figures/multiseed_true_return_curves.png)
- [multiseed_final_return_by_eps.png](results/figures/multiseed_final_return_by_eps.png)
- [multiseed_heldout_curves.png](results/figures/multiseed_heldout_curves.png)
- [multiseed_heldout_vs_return.png](results/figures/multiseed_heldout_vs_return.png)
- [multiseed_success_vs_fail_factors.png](results/figures/multiseed_success_vs_fail_factors.png)

### Pair 12348 (fail) vs 20011 (ok)
- [pair_12348_vs_20011_overview.png](results/figures/pair_12348_vs_20011_overview.png)
- [pair_12348_vs_20011_factors.png](results/figures/pair_12348_vs_20011_factors.png)
- [pair_12348_vs_20011_windows.png](results/figures/pair_12348_vs_20011_windows.png)
- [pair_freeze_probe_overview.png](results/figures/pair_freeze_probe_overview.png)
- [pair_alignment_timeline_from_logs.png](results/figures/pair_alignment_timeline_from_logs.png)
- [pair_alignment_timeline.png](results/figures/pair_alignment_timeline.png)
- [pair_freeze_alignment_vs_final.png](results/figures/pair_freeze_alignment_vs_final.png)
- [pair_checkpoint_timing.png](results/figures/pair_checkpoint_timing.png)

All figures: [results/figures/](results/figures/)

---

## Numbers / JSON summaries

| Summary | File |
|---------|------|
| First sweep | [results/summary.json](results/summary.json) |
| Q1 accuracy↔return correlations | [results/q1_correlation_summary.json](results/q1_correlation_summary.json) |
| Multi-seed | [results/multiseed_summary.json](results/multiseed_summary.json) |
| Pair log autopsy | [results/pair_12348_vs_20011_summary.json](results/pair_12348_vs_20011_summary.json) |
| Freeze probe | [results/pair_freeze_probe_summary.json](results/pair_freeze_probe_summary.json) |
| Log alignment timeline | [results/pair_followup_log_timeline.json](results/pair_followup_log_timeline.json) |
| Offline timeline + freeze predictors | [results/pair_followup_timeline_summary.json](results/pair_followup_timeline_summary.json) |
| Checkpoint timing | [results/pair_checkpoint_timing.json](results/pair_checkpoint_timing.json) |

Raw CSVs (train / eval / reward updates / causal windows): [results/raw/](results/raw/)

---

## Analysis scripts

| Script | What it does |
|--------|----------------|
| [results/analyze_pair_12348_vs_20011.py](results/analyze_pair_12348_vs_20011.py) | Log autopsy + pair figures |
| [results/probe_freeze_pair.py](results/probe_freeze_pair.py) | Freeze-checkpoint rollouts + cross-scoring |
| [results/probe_pair_followup.py](results/probe_pair_followup.py) | Multi-checkpoint timeline + 3-seed freeze predictors |
| [results/probe_checkpoint_timing.py](results/probe_checkpoint_timing.py) | Alignment-before-collapse diagnostic |

---

## Research design (short)

PEBBLE updates the reward model only at discrete events (`num_interact`), then relabels the replay buffer. **Between updates the RM is frozen.**

Within each frozen window we log true return vs proxy return (`r_hat`). At each RM update we log preference accuracy on train, held-out, on-policy, and a fixed early reference set. Training still uses the teacher (Oracle / Mistake ε); metric labels use a clean oracle path.

If proxy climbs while true drops inside a frozen window, that points at RL amplification of a fixed proxy. If held-out / fixed-ref accuracy are already bad, that points at RM quality under noise. Multi-seed and pair work showed the harder case: similar pairwise accuracy, different scalar reward landscapes, then different RL outcomes after freeze.

---

## Repo layout

| Path | Contents |
|------|----------|
| [BPref/](BPref/) | Patched B-Pref (PEBBLE + causal instrumentation) |
| [carc/](carc/) | USC Discovery jobs, sync, local queue dashboard — see [carc/README.md](carc/README.md) |
| [results/](results/) | Writeups, figures, JSON, raw CSVs, website |
| [results/website/](results/website/) | Source for the Vercel site |
| [SETUP.md](SETUP.md) | Environment / cluster pointers |
| [third_party/](third_party/) | Patched gym 0.21 |

Per Hydra run directory: `reward_update_metrics.csv`, `causal_window.csv`, `checkpoints/`, `train.csv`, `eval.csv`.

---

## Run experiments (CARC)

Primary compute: USC Discovery. Details: [carc/README.md](carc/README.md).

```bash
export CARC_NETID=<your_netid>
./carc/scripts/sync_to_carc.sh

ssh discovery
cd /project2/biyik_1165/$USER/LIRALab-Experiment-1   # adjust if needed

sbatch carc/jobs/smoke_causal_pebble_debug.job
sbatch carc/jobs/causal_pebble_walker_oracle.job
sbatch carc/jobs/causal_pebble_walker_mistake_sweep.job   # ε ∈ {0, 0.05, 0.1, 0.2}
sbatch carc/jobs/causal_pebble_walker_multiseed.job       # multi-seed ε=0 / 0.2
```

Local results site preview:

```bash
cd results/website && python3 -m http.server 8766
# http://127.0.0.1:8766
```

Key Hydra flags: `enable_causal_metrics=true`, `val_fraction=0.2`, `fixed_ref_size=256`, `onpolicy_acc_pairs=64`, `save_rm_every_update=true`, `teacher_eps_mistake={0,0.05,0.1,0.2}`.

---

## How to reproduce every number

```bash
# Install library + dev tools (does not touch requirements-lock.txt)
pip install -e .
pip install -r requirements-dev.txt

# Full trust gate
make check

# Theory / C6 (legacy scripts still regenerate old numbers)
python results/theory/legacy/sim_c6_audit.py   # slow; uses nsd via wrappers when migrated
python results/theory/sim_c6_audit.py          # current path

# Walker smoke probe (primary CSV golden hash must stay cf3115da…)
python results/probe_nullspace_drift.py \
  BPref/exp/.../PEBBLE_nullspace_smoke_..._seed99999 --extra-delta 2000

# Parallel toy microbench
python tools/bench_parallel.py

# Paper macros
python tools/export_macros.py --export
```

Engineering architecture: [docs/ENGINEERING.md](docs/ENGINEERING.md).  
C6 audit: [results/theory/C6_AUDIT.md](results/theory/C6_AUDIT.md).

---

## Upstream

- B-Pref: Lee et al., NeurIPS 2021 Datasets & Benchmarks — https://github.com/rll-research/BPref  
- PEBBLE: Lee, Smith & Abbeel, ICML 2021 — https://arxiv.org/abs/2106.05091
