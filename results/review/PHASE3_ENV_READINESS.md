# Phase-3 environment readiness

Wiring only. The 2000-step numbers below are from `results/review/phase3_cpu_smoke.json`. They are not RIME session returns, and they are not a comparison of the new flags.

The smoke forces `qpa=false`, `enslcb=false`, `mcp=false`, `flap=false`, `rime=false`, and `oracle_filter=false`. Its reward-model budget is `num_unsup_steps=100`, `num_interact=400`, `max_feedback=20`, `reward_batch=8`, `segment=16`. That budget is not the RIME budget in the table.

`train.csv` is written when an episode ends, at the start of the next loop in `BPref/train_PEBBLE.py`. The loop stops once `step` reaches `num_train_steps`. The episode that lands on step 2000 is therefore not flushed. Each DeepMind Control row records `last_train_step` 1000, which is the first episode boundary, while `steps` is the 2000 the process was asked to run. The reward-model print after the `S: 1000` line is the second episode. `seconds_per_step` is the whole process wall clock divided by 2000, including import and the first environment construction.

## DeepMind Control

`dmc2gym.make` defaults `episode_length=1000` (`BPref/custom_dmc2gym/dmc2gym/__init__.py`). The wrapper adds `time_step.reward` with no extra multiplier (`BPref/custom_dmc2gym/dmc2gym/wrappers.py`). The paper does not state a separate reward scale. The probe columns are the min and max of 20 uniform random actions on a fresh env, seed 1, recorded in the JSON.

RIME budgets are the `ε ≥ 0.2` rows. `docs/RIME_SPEC.md` Section 5, and `run_parallel.sh` at https://github.com/CJReinforce/RIME_ICML2024 commit `4ad03f4944e9e4a770bb4d8d7b0e07ea960b77f2` (the file at that commit matches the copy that was read). Segment length 50 is the spec's citation of `config/RIME.py`; the shell does not pass `segment`.

| Task | Env id | Episode length | 20-step reward min, max | Feedback total / per session | Segment | Unsupervised steps | Interact | Smoke |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Walker | `walker_walk` | 1000 | 0.03013081442285502, 0.2976185054904104 | 1000 / 100 | 50 | 9000 | 20000 | ran, 42.3861374160042 s, 0.0211930687080021 s/step |
| Cheetah | `cheetah_run` | 1000 | 0.0, 0.00020923263597150132 | 1000 / 100 | 50 | 2000 | 20000 | ran, 36.46040987496963 s, 0.018230204937484815 s/step |
| Quadruped | `quadruped_walk` | 1000 | 0.0, 0.47562257611282194 | 4000 / 400 | 50 | 9000 | 30000 | ran, 41.647368584002834 s, 0.020823684292001418 s/step |

Cheetah's 2000 unsupervised steps are the shell comment on line 15 (`2000 for cheetah_run otherwise 9000`) and `docs/RIME_SPEC.md` line 336. The active shell variable is 9000 until that line is edited, and the Meta-World branch of the same script hardcodes `--unsup_steps=9000`. Table 9 lists Cheetah's SAC learning rate as 0.001; the commented Cheetah block sets 0.0005 (discrepancy D12). SAC learning rates in the shell: Walker 0.0005, Quadruped 0.0001.

The task reward itself, with no extra scale, is `walker.py` `get_reward` (stand reward times a move tolerance), `cheetah.py` `get_reward` (a speed tolerance), and `quadruped.py` `Move.get_reward` (upright times a forward-speed tolerance).

## Meta-World

RIME README at the same commit, line 59, pins `git+https://github.com/rlworkgroup/metaworld.git@04be337a12305e393c0caf0cbf5ec7755c7c8feb`. That package is not installed here (`import metaworld` raises `No module named 'metaworld'`). Episode length and reward scale were not measured. `BPref/utils.py` `make_metaworld_env` wraps `TimeLimit(..., env.max_path_length)` once the package imports. Do not treat the commands below as completed runs.

The shell's commented Meta-World blocks, with the Meta-World branch hardcoding unsupervised steps at 9000:

| Task | Env id | Commented in the RIME shell | Feedback / batch | Interact | SAC lr | Smoke |
| --- | --- | --- | --- | --- | --- | --- |
| Button-press | `metaworld_button-press-v2` | yes | 20000 / 100 | 5000 | 0.0003 | blocked |
| Sweep-into | `metaworld_sweep-into-v2` | yes | 20000 / 100 | 5000 | 0.0003 | blocked |
| Door-open | `metaworld_door-open-v2` | no | not in the RIME shell | not in the RIME shell | not in the RIME shell | blocked |

The same shell comments `metaworld_hammer-v2` (feedback 80000, reward batch 400, interact 5000), not door-open. Door-open is the id in AIR-DI/QPA `run_QPA.sh` (`max_reward_buffer_size=60`). RIME's feedback budget, segment length, and unsupervised steps for door-open are UNKNOWN. Search: `run_parallel.sh` at `4ad03f4944e9e4a770bb4d8d7b0e07ea960b77f2`, and `docs/RIME_SPEC.md` for "door".

Segment length for the two RIME manipulation tasks is the same spec citation as locomotion, 50. The shell does not pass it.

Commands that did not run, copied from the JSON:

```
python3 -u train_PEBBLE.py env=metaworld_button-press-v2 device=cpu seed=1 num_train_steps=2000 num_seed_steps=100 num_unsup_steps=100 num_interact=400 max_feedback=20 reward_batch=8 reward_update=2 ensemble_size=3 segment=16 eval_frequency=100000 log_frequency=100000 deterministic=true enable_causal_metrics=false save_video=false log_save_tb=false agent.params.batch_size=64 qpa=false enslcb=false mcp=false flap=false rime=false oracle_filter=false
```

Same overrides with `env=metaworld_sweep-into-v2` and `env=metaworld_door-open-v2`. Run them from `BPref/` after installing the pinned Meta-World commit. `python3 tools/phase3_cpu_smoke.py` is the same check.

## GPU

`tools/phase3_gpu_throughput.py` was not executed. On a machine that already has the GPU, once per type:

```
python3 tools/phase3_gpu_throughput.py --gpu-type P100 --device cuda
python3 tools/phase3_gpu_throughput.py --gpu-type A40 --device cuda
python3 tools/phase3_gpu_throughput.py --gpu-type L40S --device cuda
```

It writes `results/review/phase3_gpu_<type>.json`. It does not call ssh, scp, or sbatch. If CUDA is missing it exits and does not write a file.
