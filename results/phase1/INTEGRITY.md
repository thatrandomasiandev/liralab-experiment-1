# Phase 1 integrity (in-scope runs only)

Recorded with the sanity-gate commit, before the primary κ verdict. Machine-readable copy: `results/phase1/integrity.json`, produced by `results/phase1_integrity.py`. The probe row counts below are from `results/probe_nullspace_drift.py` (`run_probe`, secondary off) on each run. κ columns were not read for this inventory.

Rule applied, amendment §3 (nearest archive): “for lag Δ, use the archive whose step is nearest to t−Δ within ± num_interact/2. … On a full run (max archive step ≥ Δ + num_interact), the probe errors if fewer than 5 primary rows remain.” Primary Δ = 40 000.

## What was opened

Twelve directories, and no others: Phase 1 `PEBBLE_nullspace_phase1_m0.2` seeds 12348, 20011, 20012; oracle `PEBBLE_nullspace_oracle_m0.0` seeds 12345, 20001, 20002; planted `PEBBLE_nullspace_planted_m0.2_bias0` and `_bias1` seeds 30001, 30002, 30003. No run in that set is missing.

## Config, seed, determinism, bias

`.hydra/config.yaml` is absent on every one of the twelve copies. ε and `dump_nullspace` are therefore not confirmed from a config file. That is a copy gap, not a contradictory field. The runs are not excluded for it. What is confirmed from `versions.json`: `seed` matches the directory name on all twelve; `deterministic_cfg` is true; `cubLAS_workspace` is `:4096:8`. `nuisance_obs` is false on Phase 1 and oracle, and true on both planted arms. `rm_init_bias` is 0.0 on Phase 1, oracle, and planted bias 0, and 1.0 on planted bias 1. ε is the `m0.2` or `m0.0` token in the run directory (0.2 except the oracle arm, which is 0). `dump_nullspace` is inferred only from the presence of `checkpoints/archive_*.npz` and `prefbuf_*.npz`, which `BPref/train_PEBBLE.py` writes only when that flag is set.

`versions.json` has no node field and no GPU field on any of these runs. Those fields are absent. This inventory does not claim, from the run files, that a run avoided e21-16 or that it used a P100. The retry job record in `results/seed_registry.yaml` (job 12476328, tasks 0 and 1, nodes e22-02 and e22-03) is the sacct note supplied with the analysis, not a field in `versions.json`.

## Step count

Configured length is 260 000. `train.csv` max `step` is 259 000 on every run (258 logged rows; episode spacing 1 000). `eval.csv` max `step` is 240 000 (12 rows). The training loop is `while self.step < num_train_steps`, and the episode that ends at 260 000 is not logged because the loop exits first. After the loop, `reward_model.save(self.work_dir, self.step)` writes `reward_model_260000_{0,1,2}.pt` in the run directory. Those three files exist on every run. The runs are treated as having reached 260 000. They are not excluded as truncated. The unlogged terminal episode is the logging gap above, not a short run.

## Dumps, per run

Every run has the same checkpoint steps. Listed once because the twelve lists were compared and are identical.

Reward-model steps (checkpoints): 10000, 30000, 50000, 70000, 90000, 110000, 130000, 150000, 170000, 190000.

Preference-buffer steps: the same list.

Archive steps: 30000, 50000, 70000, 90000, 110000, 130000, 150000, 170000, 190000, 210000, 230000, 250000.

`num_interact` inferred from the archive spacing is 20 000. The last reward-model update is 190 000. Archive steps strictly after that update are 210000, 230000, and 250000. Those three dumps are the post-freeze archives.

## Lag and primary rows

Under the nearest-archive rule with Δ = 40 000 and tolerance ±10 000, archives at 30 000 and 50 000 have no match and are skipped. The other ten archives match exactly, so `actual_lag` is 40 000 on every retained row. The distribution is a point mass: ten rows at lag 40 000, on each of the twelve runs. The probe wrote `nullspace_drift_primary.csv` with 10 rows for each run (also 10 rows for τ scales 0.01 and 0.20; 11 rows for Δ = 20 000, all at lag 20 000). Ten is at least five. The probe did not error. No run is excluded.

## Exclusions

None.
