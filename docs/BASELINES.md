# Tier-1 baselines

Reproduction of published methods on the PEBBLE loop. Nothing in this file is a new algorithm, and nothing here is a return.

The flags live in `BPref/config/train_PEBBLE.yaml`. Each one defaults off. With all of them off, a 30-step Walker run matches commit `31cf60288fa9f39edbda58bb1a635c76e023578b` on `train.csv` except the `duration` column (`results/review/phase3_flag_off.txt`, `tools/baselines_false_differential.py --short`). That check uses `SHORT_OVERRIDES` from `tools/rime_false_differential.py`. It is a wiring check, not a 2000-step smoke.

| Flag | Default | What turns on |
| --- | --- | --- |
| `qpa` | `false` | FIFO of the last `qpa_n` episodes for queries, and hybrid SAC replay at `qpa_omega` while feedback is still being collected |
| `qpa_n` | `10` | Policy-aligned buffer size. Used only when `qpa=true` |
| `qpa_omega` | `0.5` | Fraction of the SAC batch drawn from the recent window. Used only when `qpa=true` |
| `enslcb` | `false` | `r_hat` becomes ensemble mean minus `flap_z` times the population standard deviation. No FLAP precompute |
| `mcp` | `false` | Reward-model update mixes segments and soft targets. Ignored when `rime=true`, because RIME keeps its own update |
| `mcp_alpha` | `8` | Beta(α, α) concentration for the mixup weight |
| `mcp_original_concat` | `true` | Loss includes the original rows and the mixed rows |
| `flap` | `false` | Existing FLAP wrapper. Not rewritten here |
| `flap_comparator` | `none` | `zhu`, `sandwich`, or `enslcb` select the existing comparators in `nsd/flap.py` |
| `flap_z` | `1.64` | The `z` in FLAP and in the prompt's ENSLCB |
| `rime` | `false` | Existing label filter. Not rewritten here |

`flap_bound` is not a key in this branch.

## QPA

Hu, Li, Zhan, Jia, and Zhang, *Query-Policy Misalignment in Preference-Based Reinforcement Learning*, ICLR 2024. arXiv:2305.17400. Proceedings PDF: https://proceedings.iclr.cc/paper_files/paper/2024/file/c703e3320a0d0f1ed2e2b95964249c17-Paper-Conference.pdf

Code read and cloned: https://github.com/AIR-DI/QPA commit `20297eb0b25952a099cf5cc2bcb785dc2b225a50` (2024-04-08, message `readme`). The paper text points at https://github.com/huxiao09/QPA. That repository's HEAD at the time of this note was `7e9e49e4291b0af4aaded913a02c15dcd13cce1e`. The implementation follows the AIR-DI tree that was cloned, not the later huxiao09 HEAD.

Paper defaults, Table 4 and the paragraph in Section 6 that sets the same values for the plotted tasks:

- Policy-aligned buffer `N = 10` on tasks other than Drawer-open (`N = 30`), Door-unlock (`N = 30`), and Door-open (`N = 60`).
- Hybrid sample ratio `ω = 0.5`. Section 5.2: half the transitions come from the replay buffer and half from the policy-aligned buffer.
- Data-augmentation ratio `τ = 20`, with subsampled snippets of length in `[35, 45]`.

`run_QPA.sh` in that commit passes `max_reward_buffer_size=10`, `her_ratio=0.5`, and `data_aug_ratio=20` on Walker, Cheetah, and Quadruped. It also passes `explore=false` and `ensemble_size=1`. `explore=false` makes query selection uniform over the FIFO trajectory buffer (`reward_model.py` `uniform_sampling`). The FIFO itself is the policy-aligned query: `add_data` drops the oldest episode once `len(inputs)` exceeds `max_size`. Hybrid replay is `agent/sac.py` `update_onpolicy_sample`: `int(batch * (1 - her_ratio))` rows from `ReplayBuffer.sample`, then `int(batch * her_ratio)` rows from `sample_onpolicy` on the last `size * max_episode_len` transitions, concatenated in that order. The training loop calls the hybrid update only while `total_feedback < max_feedback`.

What this tree does when `qpa=true`:

- Sets the existing trajectory FIFO (`RewardModel.max_size`, already in `add_data`) to `qpa_n` (default 10).
- While feedback remains, SAC takes the same integer split at `qpa_omega` (default 0.5). The recent window is `n_episodes *` the environment time limit, with the low index clamped at 0. Upstream `sample_onpolicy` does not clamp; a short buffer would pass a negative index.
- Does not change `ensemble_size`. The PEBBLE yaml stays at 3. Appendix C.2 of the paper says QPA uses one reward model and samples segments at random from the policy-aligned buffer, while PEBBLE and SURF use an ensemble of three. `run_QPA.sh` and `config/train_QPA.yaml` set `ensemble_size=1`. This flag does not rewrite the ensemble.
- Does not change `max_feedback`, `num_unsup_steps`, or `feed_type`. QPA's own Walker launch uses `max_feedback=100`. That budget is not applied by the flag.
- Does not implement temporal augmentation. Section 6.3 says the combination of policy-aligned query and hybrid replay is indispensable, and that data augmentation does not always improve the return. The prompt for this work says to leave temporal augmentation out unless the paper shows it is required. It is not required for those two pieces, so `τ = 20` is not in the code.

Fidelity test: `tests/test_tier1_baselines.py::test_qpa_fifo_drops_episodes_older_than_n` and `test_qpa_hybrid_split_matches_the_upstream_ints`. The FIFO test drives `add_data`. The split test checks `int(1024 * 0.5) = 512` and `int(7 * 0.5) = 3`, which is the upstream cast.

## QPA + RIME

`qpa=true` and `rime=true` together. RIME still owns `train_reward` (the label filter in `_train_reward_rime`). QPA still owns the trajectory FIFO and the hybrid replay. The test `test_qpa_and_rime_compose_on_the_same_model` checks that one model can hold `max_size=10` and take the empty-buffer RIME path.

## FLAP compositions

FLAP on PEBBLE is the existing `flap=true` path. This branch does not rewrite it.

FLAP on QPA is `flap=true` and `qpa=true`. The FIFO still shrinks to `qpa_n`. The reward wrapper still waits for a FLAP precompute. `test_flap_on_qpa_keeps_both_switches` checks both switches on one model.

RIME + FLAP is `rime=true` and `flap=true`. RIME filters inside the reward-model update. FLAP wraps `r_hat` only after `refresh_flap` has stored a state. `test_rime_and_flap_compose_filter_then_wrap` checks that an empty buffer takes the RIME return and does not invent a FLAP state. `flap_comparator` may be `none`, `zhu`, `sandwich`, or `enslcb` on that same model.

## ENSLCB

The prompt's definition, and `nsd/flap.py` `enslcb_reward`, is the ensemble mean minus `z` times the population standard deviation (`ddof = 0`). One member has standard deviation 0. `z` is `flap_z` (default 1.64). `enslcb=true` calls that function from `r_hat` and `r_hat_batch` and does not build the K-fold state. `flap=true` with `flap_comparator=enslcb` is the other switch: it still builds the FLAP state, then `ensemble_corrected_reward` returns `enslcb_reward` and ignores the state. If both `enslcb=true` and a ready FLAP state are set, the FLAP branch runs first.

This is not Coste et al. Coste, Anwar, Kirk, and Krueger, *Reward Model Ensembles Help Mitigate Overoptimization*, ICLR 2024 (arXiv:2310.02743), Equation (5), uncertainty-weighted optimization:

```text
R_UWO(q, a) = (1/k) sum_i R_i(q, a)  -  λ * (1/k) sum_i (R_i(q, a) - mean)^2
```

The second term is the intra-ensemble variance, not the standard deviation. They report `λ = 0.5` as the best-of-n setting they found most performant (Section 5.1). Do not relabel that variance penalty as the prompt's `z * std`.

Fidelity test: `test_enslcb_flag_is_mean_minus_z_times_population_std`. The same formula is already checked on the bare function in `tests/test_flap.py`.

## ZHU and SANDWICH

Both are reward wrappers selected by `flap_comparator` (`zhu` or `sandwich`) with `flap=true`. The formulas are in `docs/FLAP_SPEC.md` and `nsd/flap.py` (`zhu_reward`, `sandwich_reward`). This branch does not copy that math. `test_zhu_and_sandwich_comparators_reach_the_reward_call` checks that the flag string is the comparator passed into `ensemble_corrected_reward`. `tests/test_flap.py` already checks the numeric formulas.

## MCP

Two different methods use this acronym. The search was: "MCP preference-based reinforcement learning official code", plus the repository named by the QPA README's neighbours.

- JongKook Heo, *Mixing Corrupted Preferences*, official code https://github.com/JongKook-Heo/MCP, commit `b1cd9c522a9e19d981723162f1ba56982251c42f` (2024-12-13). The README calls it the official implementation. `config/train_PEBBLE_mixup.yaml` sets `mixup_alpha: 8` and `original_concat: true`. One README launch line for sweep-into overrides `mixup_alpha=0.5`. The flag default is the yaml value, 8. `mixup_batch` draws `λ ~ Beta(α, α)` and one permutation, then `x' = λ x + (1-λ) x[perm]` on both segments and the soft target. The loss sees the concatenated original and mixed rows when `original_concat` is true, and only the mixed rows otherwise. Accuracy is counted on the original rows. That is the path behind `mcp`.
- A different paper, Model-based Conservative Planning, lists code at https://github.com/Rshias/MCP. That method is offline planning. It is not wired.

Fidelity test: `test_mcp_mixup_is_one_lambda_on_segments_and_soft_labels` checks the convex combination at `λ = 0.25`. `test_mcp_train_step_runs_the_mixup_loss` runs one update on two stored pairs.

`mcp=true` does not run when `rime=true`. RIME's update returns first.

## Noise

`BPref/config/phase3_noise.yaml` is not on the Hydra defaults list. `train_PEBBLE.yaml` stays at `teacher_beta: -1` and `teacher_eps_mistake: 0`.

Mistake rates for this study: `0`, `0.1`, `0.2`, `0.3`, with `teacher_beta: -1`. The B-Pref README's Mistake teacher uses `teacher_eps_mistake=0.1` and the same other switches; the grid replaces that single rate.

Stochastic teacher: B-Pref README, "Noisy teacher", `teacher_beta=1`, `teacher_gamma=1`, and the three epsilons at 0. Lee et al., B-Pref, NeurIPS 2021, Section 3.2, the Stoc bullet is the same rationality constant: `β = 1`, `γ = 1`. Equation (1) in that section is the Bradley-Terry probability. `tests/test_phase3_noise.py` checks the file and that the training yaml was not switched over to it.

## Tasks

Environment ids, episode length, the 20-step reward probe, and which 2000-step smokes ran are in `results/review/PHASE3_ENV_READINESS.md`. RIME's feedback budgets are quoted there from `docs/RIME_SPEC.md` and from `run_parallel.sh` in https://github.com/CJReinforce/RIME_ICML2024 at `4ad03f4944e9e4a770bb4d8d7b0e07ea960b77f2`. Meta-World in that README is pinned to `rlworkgroup/metaworld` commit `04be337a12305e393c0caf0cbf5ec7755c7c8feb` (verified by fetching that commit; 2023-03-24, "Specify dtype for action, obs, and hand spaces").

GPU timing is `tools/phase3_gpu_throughput.py`. It is not a job script. Josh runs it once per GPU type (`P100`, `A40`, `L40S`) on a machine that already has that GPU.
