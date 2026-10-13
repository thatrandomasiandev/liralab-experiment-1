# Phase 2 blinding log

No phase-2 CARC log or outcome file has been opened.

Runtime checks may read only step and duration fields, for example:

```bash
grep -o "S: [0-9]*\|D: [0-9.]* s"
```

## 2026-10-13

The paragraph above is the record before the determinism copy. On 2026-10-13 Josh ran `tools/phase2_determinism_copy.sh` at commit `c00c4c6`. It printed that it copied and verified 16 phase-2 determinism files: `train.csv` and `versions.json` for `PEBBLE_phase2_determinism_histenv_m0.2_fb1000` (job 12862554, primary, no `PYTHONHASHSEED`) and `PEBBLE_phase2_determinism_m0.2_fb1000` (job 12862555, `PYTHONHASHSEED=0`), seeds 21051, 21052, 21053, and 21055.

Those determinism files were opened, together with the already-opened original Stoc Mistake `train.csv` files for the same four seeds (`PEBBLE_nullspace_stoc_mistake_m0.2_fb1000`), to score `results/PHASE2_DETERMINISM_RESULTS.md`. The copy and that scoring did not list, open, or copy any `PEBBLE_phase2_control*`, `PEBBLE_phase2_rime*`, `PEBBLE_phase2_oracle*`, or `PEBBLE_phase2_btmatched*` path. `make check` then ran `tools/check_prereg.py`, which walks `versions.json` under `BPref/exp`. That walk saw a local control `versions.json` for seed 21207. No arm `train.csv` was opened for this score.
