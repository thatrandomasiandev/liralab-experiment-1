# Walker smoke fixture (seed 99999, Δ=2000)

Committed inputs + probe output for the golden hash check and independent κ recompute.

## Contents

| File | Role |
|------|------|
| `nullspace_drift_smoke_delta2k.csv` | Probe primary output (golden SHA-256) |
| `versions.json` | Hashes, steps used, smoke config |
| `prefbuf_4000.npz` | Preference buffer at RM step 4000 |
| `archive_4000.npz` | Episode archive at step 4000 (prev) |
| `archive_6000.npz` | Episode archive at step 6000 (current) |
| `reward_model_4000_{0,1,2}.pt` | Ensemble RM checkpoints at step 4000 |

Actor/critic weights are omitted (not needed for the probe).

## How produced

1. Local PEBBLE smoke on Walker-walk, seed **99999**, `num_train_steps=6000`,
   `num_unsup_steps=1000`, `num_interact=2000`, `max_feedback=40`, ensemble 3,
   Mistake ε=0 (deterministic teacher for smoke wiring).
2. Run directory (untracked under `BPref/exp/...`):
   `PEBBLE_nullspace_smoke_init1000_unsup1000_inter2000_maxfeed40_seg50_..._seed99999`.
3. Probe:
   ```bash
   python3 results/probe_nullspace_drift.py \
     --run_dir <that_dir> --tag smoke_delta2k --delta 2000 --tau_scale 0.05
   ```
4. This fixture keeps only the artifacts needed for the single primary CSV row
   (`rm_step=4000`, `pref_step=4000`, archives `4000→6000`).

## Golden check

```
SHA-256(nullspace_drift_smoke_delta2k.csv) =
  cf3115da0b4397237e95e23432c8c01ca8fa6ec4d44b1e03a1ae53a743896d06
```

`tests/test_nsd_foundation.py::test_golden_smoke_csv_hash` reads **only** this
directory (never `BPref/exp/`). It checks that this file was not edited.
It does not check that a new training run reproduces it.

## Reproduction attempt (2026-10-02)

The README recipe above, on CPU, at `4d5ba58` and at HEAD with `rime=false`,
both produced probe SHA-256
`b1d2e5e212655351b5160d9ea45fc664ec391756910cfc8cfdbdc3e4d35f37d7`.
That row is aligned at reward-model step 2000, because the yaml default
`reward_batch` is 128 and `max_feedback` is 40. The committed row is aligned
at step 4000. Replacing the probe tag with `smoke_delta2k` still does not
match `cf3115da…`. This golden was made non-deterministically. The guard that
`rime=false` leaves PEBBLE unchanged is
`tools/rime_false_differential.py` (see `results/review/FIX_LOG.md`).

## Size

≈ 2.9 MB total — small enough to commit without a reduced smoke re-run.
If this ever grows past ~10 MB, re-run smoke with fewer feedback pairs / shorter
archives and refresh `versions.json`.
