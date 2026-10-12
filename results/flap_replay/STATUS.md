# FLAP replay pause

Paused on `flap-replay` at the worktree `/Users/joshuaterranova/Desktop/Coding Projects/exp1-flap-replay`. `results/flap_replay/PLAN.md` is still commit `260c4ef` and was not edited. Every file below is labeled EXPLORATORY in its JSON. Do not commit the untracked symlink `BPref/exp`.

The driver writes `results/flap_replay/runs/<family>_seed<seed>.json` only after `run_seed` returns. A killed process therefore leaves no partial JSON.

## Completed

| Family | Seed | File | Commit | `seconds` |
| --- | --- | --- | --- | --- |
| stoc_mistake | 21051 | `results/flap_replay/runs/stoc_mistake_seed21051.json` | `6386cfb` | 483.8460861670319 |
| stoc_mistake | 21052 | `results/flap_replay/runs/stoc_mistake_seed21052.json` | `0296143` | 2074.8882092919666 |
| stoc_mistake | 21053 | `results/flap_replay/runs/stoc_mistake_seed21053.json` | `634c18a` | 2076.7759719159803 |
| stoc_mistake | 21054 | `results/flap_replay/runs/stoc_mistake_seed21054.json` | `4648244` | 2038.3809362499742 |

Each process exited 0 and the JSON parses. Seed 21051 ran alone with `--threads 8`. Seeds 21052, 21053, and 21054 ran together with `--threads 2`.

## Stopped before a file existed

Stoc Mistake seeds 21055 and 21056 were killed while archive scoring was still printing. `write_json` had not run. No replay partial was on disk. They are remaining runs, not completed runs.

## Remaining

Family (a), still required. One command per seed, from the worktree root, after `BPref/exp` points at the data checkout:

```bash
cd "/Users/joshuaterranova/Desktop/Coding Projects/exp1-flap-replay"
ln -sfn "/Users/joshuaterranova/Desktop/Coding Projects/LIRALab Experiment 1/BPref/exp" BPref/exp

python3 tools/flap_replay.py run --family stoc_mistake --seed 21055 --threads 8 --out results/flap_replay/runs/stoc_mistake_seed21055.json
python3 tools/flap_replay.py run --family stoc_mistake --seed 21056 --threads 8 --out results/flap_replay/runs/stoc_mistake_seed21056.json
python3 tools/flap_replay.py run --family stoc_mistake --seed 21057 --threads 8 --out results/flap_replay/runs/stoc_mistake_seed21057.json
python3 tools/flap_replay.py run --family stoc_mistake --seed 21058 --threads 8 --out results/flap_replay/runs/stoc_mistake_seed21058.json
python3 tools/flap_replay.py run --family stoc_mistake --seed 21059 --threads 8 --out results/flap_replay/runs/stoc_mistake_seed21059.json
python3 tools/flap_replay.py run --family stoc_mistake --seed 21060 --threads 8 --out results/flap_replay/runs/stoc_mistake_seed21060.json

python3 tools/flap_replay.py run --family phase1 --seed 12348 --threads 8 --out results/flap_replay/runs/phase1_seed12348.json
python3 tools/flap_replay.py run --family phase1 --seed 20011 --threads 8 --out results/flap_replay/runs/phase1_seed20011.json
python3 tools/flap_replay.py run --family phase1 --seed 20012 --threads 8 --out results/flap_replay/runs/phase1_seed20012.json
```

Run one seed at a time. Commit each JSON on `flap-replay` before starting the next seed. Do not edit `PLAN.md`. Do not run `aggregate` or `report` until seeds 21051–21060 all have committed JSON. A missing Stoc Mistake seed makes the Q1 clause false.

Families (b) and (c) stay unstarted. Start them only after (a) is committed and only if the pass rule can still be met.

```bash
python3 tools/flap_replay.py run --family btmatched --seed SEED --threads 8 --out results/flap_replay/runs/btmatched_seedSEED.json
python3 tools/flap_replay.py run --family beta025 --seed SEED --threads 8 --out results/flap_replay/runs/beta025_seedSEED.json
python3 tools/flap_replay.py run --family oracle --seed SEED --threads 8 --out results/flap_replay/runs/oracle_seedSEED.json
python3 tools/flap_replay.py run --family planb_control --seed SEED --threads 8 --out results/flap_replay/runs/planb_control_seedSEED.json
python3 tools/flap_replay.py run --family planb_rime --seed SEED --threads 8 --out results/flap_replay/runs/planb_rime_seedSEED.json
```

Replace `SEED` with one seed from the locked lists: btmatched 21061–21070, beta025 21071–21080, oracle 12345 20001 20002, planb_control 21104–21153, planb_rime 21154–21203. Plan B and RIME read the step-190000 file only. A seed that does not finish is a gap. It is not filled in.

After the ten Stoc Mistake JSON files are committed:

```bash
python3 tools/flap_replay.py aggregate --run-dir results/flap_replay/runs --out-dir results/flap_replay
python3 tools/flap_replay.py report --summary results/flap_replay/summary.json --out results/flap_replay/REPORT.md
```
