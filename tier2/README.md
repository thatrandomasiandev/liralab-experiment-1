# Tier 2: offline preference labels and IQL

Setup only. Nothing here was submitted to CARC, and no D4RL trajectory file was downloaded.

`nsd.flap.flap_reward` takes `(model, x, v, m, z=1.64)` and has no `bound` argument. `precompute` returns `(H, v, M)`. This checkout therefore scores `bernstein_cs` in `tier2/bound.py`. `bernstein_cs_reward` is the only function that computes the radius. When `nsd.flap` accepts `bound` or exports `bernstein_cs` and `B_max`, `score_bernstein_cs` calls that instead.

The radius uses the natural log. `L = log(1/0.05)`. `B_max` is the maximum of `||Δ_i||_{H^{-1}}` over labels with `p_i ≥ 1e-3`, or 0 if none qualify. `B(x) = ||g||_{H^{-1}} B_max`, `σ² = gᵀ M g`, and `t = (B/3) L + sqrt((B L / 3)² + 2 σ² L)`. The corrected reward is `r̂ + gᵀ v − t`. `||v||_{H^{-1}}` is computed in that same function and checked for finiteness. ZHU, SANDWICH, and ENSLCB still use `z = 1.64` from `nsd.flap`.

## Labels

Yuan, Hao, Ma, Dong, Liang, Liu, Feng, Zhao, and Zheng, Uni-RLHF, ICLR 2024. PDF opened: https://arxiv.org/pdf/2402.02423. Code: https://github.com/pickxiguapi/Clean-Offline-RLHF. GitHub classifies the repo as MIT. The `LICENSE` blob on `main` is the MIT text whose copyright line names Ilya Kostrikov, Ashvin Nair, and Sergey Levine, 2021.

Appendix I says the crowdsourced sets contain more than 15 million steps across 30 popular tasks. Table 13 lists queries and query length. The project page abstract says 32 tasks; the PDF abstract and Appendix I say 30. Table 13 is the count used here. Kitchen is not a row in Table 13 and there is no Kitchen directory under `crowdsource_human_labels` on `main`.

The processed crowd labels are the pickles in `crowdsource_human_labels/`. The README also points a raw bundle at https://drive.google.com/drive/folders/1JMWyl0iAm2JJ5pOBW5M9kTOj6pJn8H3N?usp=drive_link and describes it as about 15 million steps. That folder's license is not stated in the README. It was not downloaded.

Each opened human-label pickle is an `int64` vector of shape `(2000,)`. Values are `-1` (tie), `0`, and `1`. There is no annotator id. The paper says the collection used a team of about 100 workers. The released files that were opened do not record which worker produced which label, so a per-annotator prior cannot be fit from this release. Counts for the six tasks are in `tier2/label_census.json`. Pair starts are `indices_1` and `indices_2`. For `antmaze-umaze-v2` those index arrays are `int32` and still length 2000. An index maximum is not an offline dataset size. Transition counts were not measured because the D4RL files were not downloaded.

The Clean-Offline-RLHF trainer (`rlhf/train_reward_model.py`, opened) loads those three pickles, builds segments of `concat(observation, action)`, and trains an MLP ensemble. `construct_ensemble` uses hidden width 256, three hidden layers, LeakyReLU, a final Tanh, learning rate `3e-4`, and the script `rlhf/scripts/train_mujoco.sh` sets `ensemble_size=3` and `n_epochs=50`. This pipeline calls `nsd.flap.fit_preference_module` for the BT fit. That fitter's minibatch is `nsd.flap.FOLD_BATCH` (128) once a pass has more than 256 hard labels. The Uni-RLHF yaml `batch_size` is 64. The difference is that we use the public fitter rather than a second trainer.

## Tasks

Six tasks, all in Table 13 with 2000 queries of length 200:

1. `walker2d-medium-replay-v2`
2. `walker2d-medium-expert-v2`
3. `hopper-medium-replay-v2`
4. `hopper-medium-expert-v2`
5. `halfcheetah-medium-replay-v2`
6. `antmaze-umaze-v2`

Walker and hopper are included at both medium-replay and medium-expert so the same body is seen under a mixed replay dataset and a medium/expert mixture. HalfCheetah medium-replay adds a third body on the replay regime. HalfCheetah medium-expert is in the release and is not one of the six, because the sixth slot is navigation. Kitchen labels are absent. `antmaze-umaze-v2` is the navigation task that uses the same query count and length as the locomotion rows. IQL's Appendix B uses a different expectile and temperature for Ant Maze than for MuJoCo locomotion, so the run has to switch those two numbers rather than reuse the locomotion pair.

## Methods

Reward models train on preference labels only. `r_flat`, `r_seg1`, and `r_seg2` are not read. The D4RL `rewards` array is the offline dataset reward and is an IQL input only for the `--reward-source dataset` comparator. Preference-trained rewards are the method arms.

`relabel_transitions` writes six arrays:

- `r_hat`: mean of `forward_reward`
- `flap`: `bernstein_cs` when the correction is on
- `zhu`, `sandwich`, `enslcb`: `nsd.flap.ensemble_corrected_reward`
- `rime_offline`: `nsd.rime` trust/flip masks during training, then plain mean `r̂`

`kfold_flip_posterior` is called with `mode="full"`. The opened label files have no annotator ids, so `annotator_ids` is left as `None`. With the correction off, or with `p = 0`, the FLAP column equals `r_hat`.

## Noise

Primary condition: the crowd labels as released.

Secondary: extra flips of non-tie labels at rates `+0.1` and `+0.2`, same index set for every method (`tier2/noise.py`, seed argument).

PrefMoE, arXiv 2605.00384, was opened at https://arxiv.org/html/2605.00384v1. The noise section says additional synthetic flips are injected at `Δp ∈ {+0.1, +0.2, +0.3}` on top of the natural labels in the 100-annotator pool, and that the same fraction of non-tie labels is corrupted for every method. `+0.3` is in that paper and is not a Tier 2 condition. The HTML was readable, so this is not an unread-protocol placeholder. The released pickles still do not contain annotator ids, which is a gap relative to PrefMoE's 100-annotator pool.

## IQL

Kostrikov, Nair, and Levine, arXiv 2110.06169, PDF opened. Appendix B states, for MuJoCo locomotion, `τ = 0.7` and `β = 3.0`. For Ant Maze, `τ = 0.9` and `β = 10.0`. For Franka Kitchen and Adroit, `τ = 0.7`, `β = 0.5`, and policy dropout 0.1. Shared settings in that appendix: Adam at `3 · 10^{-4}`, a 2-layer MLP with ReLU and 256 hidden units, a cosine schedule on the actor learning rate, a Gaussian policy with state-independent standard deviation, target soft updates with `α = 0.005`, and exponentiated advantages clipped to `(-∞, 100]`. Locomotion rewards are divided by the gap between the best and worst trajectory returns. Ant Maze rewards are shifted by subtracting 1. The PDF's sentence is "subtract 1", not 11.

Appendix B does not state a numeric discount, a batch size, or Adam's betas. Discount `0.99` is `configs/mujoco_config.py` in https://github.com/ikostrikov/implicit_q_learning. Batch size 256 and `max_steps = int(1e6)` are the defaults in that repo's `train_offline.py`. Appendix C says the finetuning experiments first run offline RL for 1M gradient steps. The losses implemented are Eq. (5), Eq. (6), and Eq. (7), with the minimum of two target Q functions on the value and policy updates (Section 4.3). The cosine floor is not stated; the trainer uses PyTorch's default floor of 0. The initial log standard deviation is 0, which Appendix B also does not state.

`d4rl_normalized_score` is Fu, Kumar, Nachum, Tucker, and Levine, arXiv 2004.07219: `100 * (score − random score) / (expert score − random score)`. Reference returns for each task were not copied out of the D4RL tables. The helper is not a measured score.

## Commands for Josh

Labels, small pickles, MIT repo:

```bash
git clone https://github.com/pickxiguapi/Clean-Offline-RLHF.git
```

D4RL transitions were not fetched. The code license for those files was not opened. After that license is read:

```bash
pip install 'gym==0.23.1'
pip install git+https://github.com/Farama-Foundation/D4RL.git
```

Write one npz per task with `observations`, `actions`, `next_observations`, `rewards`, and `terminals`. Then:

```bash
python tools/make_job.py --spec tools/tier2_flap_a40.yaml --write
python tools/make_job.py --spec tools/tier2_flap_l40s.yaml --write
```

Render one GPU type. Do not sbatch until P5 passes. Export `TIER2_SEED` only after P9. The array is 18 tasks: slots 0–5 are natural labels, 6–11 are `+0.1`, and 12–17 are `+0.2`. The `08:00:00` walltime is `tools/make_job.py`'s placeholder for a GPU that is not V100 or P100. It is not a measurement. On a GPU node:

```bash
python -m tier2.throughput
```

CPU check, no data download:

```bash
python3 -m pytest tests/test_tier2.py -q
```
