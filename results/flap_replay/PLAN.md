# FLAP offline replay — answer rules (locked before any replay number)

Label on every output: **EXPLORATORY**. This file is the parent of later result commits. No Spearman, coverage, penalty, or pass/fail number exists when this file is committed.

Code is `nsd.flap` unchanged. Section 3 of `docs/FLAP_SPEC.md` is the reward. `bernstein_width` subtracts `t(x)` at `alpha=0.05`. `b_max_of` takes `B_max` over `p_i >= 1e-3`. `precompute_bound` returns `(H, v, M, B_max)`. `flap_reward` with `bound="bernstein_cs"` is `r̂ + gᵀv − t`. Omitted `bound` is `normal_z` with `z=1.64`. Reported numbers live in JSON under `results/flap_replay/` with the registry shape used by `tools/export_macros.py` (`extra` holds the headline floats). They are not written into `results/registry/`, so they do not become paper macros. `REPORT.md` is rendered from those JSON files. Display rounding, when a prose number is shown, is `float(format(x, ".6g"))`, the rule in `tools/record_paper_v2_numbers.py`. The JSON keeps the unrounded value.

## What is scored

Freeze step is 190000. Post-freeze archives are those with step ≥ 210000. `sa_flat` is the only method input on an archive. `r_flat` is a score. `r_seg1` and `r_seg2` are used only to build the rational labels for the r̄ refit in Q6. They are not inputs to `p`, `H`, `v`, `M`, or `B_max`.

Shared objects, one `p` from `kfold_flip_posterior(..., mode="full")` on `prefbuf_190000` stored labels (`buffer_label`), then per member `precompute_bound` at the default damping `trace_frac`:

- primary `bernstein_cs`: ensemble mean of `r_FLAP_B`
- secondary `normal_z`: same `H`, `v`, `M`, `z=1.64`
- comparators `ZHU`, `SANDWICH`, `ENSLCB` at `z=1.64`, same `H` for ZHU

`r̂` is the ensemble mean of the saved members. K-fold uses `n_folds=5`, `seed=0`, `steps` and `lr` equal to `FOLD_STEPS_DEFAULT` and `FOLD_LR_DEFAULT`.

A 50-step segment is a non-overlapping window of 50 rows inside one episode (`episode_starts`, `episode_lengths`). A shorter tail is dropped. A segment return is the sum of per-step scores. Spearman is `scipy.stats.spearmanr` on the finite pairs. An archive Spearman is null when fewer than 3 finite segments exist or either side has zero variance. A null archive is a gap for that archive. It is not dropped from the run list.

Mean episode reward is the mean, across episodes in that archive, of the sum of per-step scores.

## Families

(a) Stoc Mistake `PEBBLE_nullspace_stoc_mistake_m0.2_fb1000`, seeds 21051–21060, and phase-1 `PEBBLE_nullspace_phase1_m0.2`, seeds 12348, 20011, 20012. The on-disk count of 21051–21060 is recorded. The pass average still names all ten seeds.

(b) `PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000`, `PEBBLE_nullspace_stoc_beta0.25_fb1000`, and `PEBBLE_nullspace_oracle_m0.0`. Started only after (a) is committed and only if the pass rule can still be met.

(c) `PEBBLE_planb_control_m0.2_fb1000` and `PEBBLE_rime_walker_m0.2_fb1000`, step-190000 files only. Same gate as (b). A seed that does not finish is listed as missing. It is not filled in.

Any path containing `phase2` or `PEBBLE_phase2_` is refused and not opened. That includes the phase-2 determinism copies of seeds 21051, 21052, 21053, and 21055. The Stoc Mistake directory is the one whose name contains `PEBBLE_nullspace_stoc_mistake_m0.2_fb1000`.

## Phase-1 reading (ledger M2)

`results/review/PAPER_CLAIMS_LEDGER.md` M2 and `results/NULLSPACE_PHASE1_RESULTS.md`: Phase 1 is void. The collapse rule marked seed 20011 at training step 194000 and did not mark seed 12348. Each phase-1 run is scored from its own opened files. 12348 is not treated as the collapsed seed of this rerun. Phase-1 seeds are reported in Q1 and are not inside the Stoc Mistake average.

## Q1 — tracking

For each run and each post-freeze archive, Spearman of true segment return (`r_flat`) against predicted segment return, for `rhat`, `bernstein_cs`, `normal_z`, `zhu`, `sandwich`, and `enslcb`.

A run mean is the unweighted mean of that run's finite archive Spearmans. The Stoc Mistake mean is the unweighted mean of those run means over seeds 21051–21060. `bernstein_cs` beats a method when its Stoc Mistake mean is strictly greater.

## Q2 — collapse warning

On seeds 21053 and 21055 only. Let `s_peak` be the earliest post-freeze archive whose mean true episode return is maximal, and let `s_last` be the latest post-freeze archive. The predicted pattern holds on a seed when `s_peak` is not `s_last`, mean true episode return falls from `s_peak` to `s_last`, mean `bernstein_cs` episode reward falls on that same pair, and mean `r̂` episode reward rises on that same pair. One figure, two panels, one shared style: archive step on the x-axis, mean episode reward on the y-axis, one line per method plus true return.

## Q3 — penalty versus final true return

Freeze archive only (`archive_190000`), policy states = that file's `sa_flat`. The mean penalty is the arithmetic mean of per-step penalties. Penalties: `t(x)` for `bernstein_cs`; `r̂ − reward` for ZHU, SANDWICH, and ENSLCB. Final true return is the mean of the last 20 finite `train.csv` values of `true_episode_reward` on that opened run (Stoc Mistake, or Plan B when (c) runs). Spearman of mean penalty against that final return, separately for the Stoc Mistake seeds and, when (c) has finished, for Plan B control and for RIME. A family with fewer than 3 paired seeds has a null Spearman and a gap record.

## Q4 — negative controls

On btmatched, beta 0.25, and the ε = 0 oracle, the mean absolute correction and the mean penalty of `bernstein_cs` are compared with the same two means on the Stoc Mistake runs. The correction on a step is the ensemble mean of `gᵀv`. A family mean is the unweighted mean of per-run means, and a run mean is the unweighted mean of per-archive means of post-freeze steps. The ratio is control divided by Stoc Mistake. The pre-stated reading is that both ratios are strictly below 1. This reading is not the pass rule.

## Q5 — penalty on new states

For each scored archive, quantiles 0.1, 0.5, and 0.9 of the `bernstein_cs` penalty, via `nsd.flap.linear_quantiles`. The precompute fingerprint is a hash of `(H, v, M, B_max)` and is constant across archives of one run, because it is built once at the freeze. The state fingerprint is a hash of `sa_flat`. The penalty is evaluated on new states when the precompute fingerprint is constant and at least two archives have distinct `sa_flat` hashes. Quantiles may still match. That match is reported and is not itself the check. Plan B, if reached, has only the freeze file in scope, so this check is not applicable there and is a gap, not a pass.

## Q6 — coverage on policy states

Not part of the pass rule. For each Stoc Mistake run, refit each saved member's last linear layer on the rational labels. The trunk stays frozen. The saved last-layer weights are the start (they are not reinitialized). The fitter is `nsd.flap.fit_preference_module` with `FOLD_STEPS_DEFAULT`, `FOLD_LR_DEFAULT`, and seed 0. A finite pair is labeled 1 when `r_seg1 < r_seg2` and 0 otherwise, which is the rational arm of `get_label`. Non-finite pairs are omitted. r̄ is the ensemble mean of those refit members on `sa_flat`.

Coverage of a variant is the fraction of post-freeze archive steps, pooled across the Stoc Mistake runs with each step weighted equally, where that variant's reward is `<=` r̄. A variant is eligible for phase 3 only if its coverage is `>= 0.95`. Variants: `bernstein_cs`, `normal_z`, `zhu`, `sandwich`, `enslcb`. Per-run fractions are stored beside the pooled fraction. A missing run is a gap. Eligibility is not claimed for a variant when any of the ten Stoc Mistake seeds lacks post-freeze steps.

## Pass rule

FLAP_B beats rhat and ZHU on Q1, averaged over the Stoc Mistake runs, AND Q2 shows the predicted pattern on 21053 or 21055.

`FLAP_B` is `bernstein_cs`. The Q1 clause is the strict Stoc Mistake mean comparison in the Q1 section, on all ten seeds. A seed with no finite run mean for `bernstein_cs`, `rhat`, or `zhu` makes the Q1 clause false. The Q2 clause is true when the predicted pattern holds on 21053 or on 21055 or on both. A missing seed is not a pattern. If the rule fails, `REPORT.md` records the failure and this replay stops. P7, P8, and P10 compute does not start. Families (b) and (c) do not start once the rule can already be evaluated and has failed.

## Isotropic caveat

A null on uniform Mistake noise together with a GO on Amendment 2 is a contradiction to report. A null together with a NO-GO is the expected regime limit, not a refutation. Amendment 2 has not been scored. This plan does not invent that verdict. The caveat waits on it.

## Gaps

A missing required file is a named gap in the JSON for that run. The pass rule is not saved by omitting the run.
