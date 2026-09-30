# Test 1 pre-registration: gauge susceptibility χ

**Revision:** g0  
**Locked:** 2026-09-30, before any χ computation, before the Phase 1 verdict, and before any read of preference-label truth (`r_seg`), archive `r_flat` / `targets`, `train.csv`, or F1 / F-STOC outputs.  
**Essay:** `results/GAUGE_NEUTRAL_CASE.md` (committed unchanged in `a34574d`). Credences below are copied from that essay §11 and are not updated.  
**Not a result.** This file fixes the procedure. It does not contain a χ value.

The observation the detector must explain is: **12348 has the weakest episode-level alignment of the three ε = 0.2 seeds at the freeze.** It is not “12348’s ranking is inverted.” Four probes of the same frozen Exp1 models disagree on the sign of episode-level proxy–true Pearson for seed 12348 at step 190000:

| Probe | File and key | Pearson |
|---|---|---|
| 20 mean-action rollouts, own actor + own RM | `pair_freeze_probe_summary.json` → `own["12348"].ep_align.pearson` | −0.9063058400837734 |
| 15-episode timeline rollout (`seed=10000+seed+step//1000`) | `pair_followup_timeline_summary.json` → `timeline` seed 12348 step 190000 `ep_pearson` | −0.8434664057113045 |
| 15-episode freeze predictor (`seed=20000+seed`) | `pair_followup_timeline_summary.json` → `freeze_predictor` seed 12348 `ep_pearson` | +0.3638846318713049 |
| 30-episode checkpoint timing | `pair_checkpoint_timing.json` → seed 12348 step 190000 `ep_pearson` | +0.4244513170562001 |

χ does not use ground-truth return. Ground truth enters only the collapse bit (from the Phase 1 analysis), the planted/oracle labels of which runs are which, and the descriptive re-probe in §f.

---

## Software pin

χ is computed on CPU with `torch==2.14.0`, `numpy==1.26.4`, `scipy==1.17.1` (`requirements-lock.txt`). Parameters are float32. Log-likelihood sums are accumulated in float64. `torch.use_deterministic_algorithms(True)`. No CUDA. Record the three versions in the output JSON. A replication that uses another torch build is not a replication of the numbers.

Kendall τ-b is the formula in §b, not a library default. Check before any run: on `a=(1,2,3,4)`, `b=(1,3,2,4)` the formula returns `1/3`. If it does not, stop.

---

## Runs in scope

| Role | Seeds | Experiment name (Hydra) | ε |
|---|---|---|---|
| Phase 1 development | 12348, 20011, 20012 | `PEBBLE_nullspace_phase1_m0.2` | 0.2 |
| Oracle control | 12345, 20001, 20002 | `PEBBLE_nullspace_oracle_m0.0` | 0 |
| Planted control | 30001, 30002, 30003, each at `rm_init_bias` 0 and 1 | `PEBBLE_nullspace_planted_m0.2_bias0` and `_bias1` | 0.2, `nuisance_obs=true` |

Artifacts, all at the run’s `checkpoints/`:

- `reward_model_190000_{0,1,2}.pt`
- `prefbuf_190000.npz` — use `buffer_seg1`, `buffer_seg2`, `buffer_label` only. Do not read `r_seg1`, `r_seg2`, `val_r_seg*`.
- `archive_170000.npz` — **fit** archive. Use `sa_flat`, `episode_starts`, `episode_lengths`, `n_episodes` only. Do not read `r_flat`.
- `archive_190000.npz` — **score** archive. Same arrays. Do not read `r_flat`.

Both archives are at or before the freeze (freeze step 190000). Nothing in χ uses a step > 190000. If any of these four files is missing for a run, that run is **INCOMPLETE**. Do not substitute a nearby step. If any run required for a control or for the co-primary comparison is INCOMPLETE, Test 1 has no PASS/FAIL; report INCOMPLETE.

Input dimension is the first `Linear` weight’s `in_features` in the checkpoint (30 on stock Walker; larger on planted). Do not hardcode 24+6 for planted runs.

Reference reward r̂ is the mean of the three frozen members’ per-step outputs. Architecture of each member is B-Pref `gen_net`: three `Linear → LeakyReLU` blocks of width 256, then `Linear → Tanh`, as in `results/probe_freeze_pair.py`.

---

## (a) Gauge set and tolerance

### Likelihood

Valid training pairs are rows with `buffer_label ∈ {0, 1}`. Label 0 means segment 1 is preferred; label 1 means segment 2 is preferred (the `CrossEntropyLoss` convention in `reward_model.train_reward`).

For a scalar reward r and a pair (σ¹, σ²):

- R₁ = Σ_t r(σ¹_t), R₂ = Σ_t r(σ²_t), sums of per-step rewards
- log p = R_y − logaddexp(R₁, R₂), y the label
- L(r) = Σ_pairs log p, natural log, float64

Constant shifts of r cancel in (R₁ − R₂) and do not change L. No label smoothing. No validation pairs in L.

### ε

No refit. Let S₀ be the valid pairs in stored order, n = |S₀|, L₀ = L(r̂) on S₀.

Draw B = 1000 bootstrap resamples with `numpy.random.Generator(np.random.PCG64(20260930))`, `choice(n, size=n, replace=True)`, independently per run (reseed the generator at the start of each run). For resample S_b, L_b is the sum of log p on that multiset (duplicates count more than once).

δ_b = |L_b − L₀|.  
ε = `numpy.quantile(δ, 0.95, method="linear")`.

This ε is per run. The decision uses 1×ε. Also compute both χ at 0.5×, 1×, 2×, and 4× that ε, for both gauge families. Only 1× on the primary family enters the pass rule. The curves are reported and are not tested.

### Primary gauge (the decision gauge)

Candidates are ensembles of three networks of the same architecture, initialized from the frozen state dicts. The reward that enters L and the episode sums is the mean of the three per-step outputs. A candidate is inside the gauge set at tolerance ε_scale iff

L₀ − L(candidate) ≤ ε_scale.

Better likelihood than r̂ is feasible. The adversary’s own likelihood change L₀ − L(candidate) is written for every restart. If the inequality fails, the restart is **infeasible** and is discarded: it is not eligible for selection, and it is not included in the restart standard deviation.

### Secondary gauge (reported, not used for PASS/FAIL)

Candidates are r̂ + h, where h is a separate MLP: `Linear → LeakyReLU` twice, then `Linear` to 1, **no** final tanh, LeakyReLU negative slope 0.01 (PyTorch default). Widths 32, 64, and 128. h is added to the ensemble-mean per-step reward. The same L and the same ε multiples apply, with L₀ still L(r̂). The pass rule does not read these numbers. If a later document promotes a width, that is a new prereg.

### Optimizer, restarts, selection

For every (run, gauge family, objective, ε multiple, width if secondary):

- 8 restarts, indices r = 0…7.
- Restart 0 is the exact initialization (frozen weights, or h ≡ 0).
- Restart r > 0 adds, to every parameter, `0.01 * torch.randn(shape, generator=g)` with a CPU `torch.Generator` seeded by:
  - primary: `1_000_003 * seed + 100 * objective_id + r`
  - secondary: `2_000_003 * seed + 1_000 * width + 100 * objective_id + r`
  - planted bias 1 uses `seed + 50_000` in that formula so it does not share noise with bias 0
  - `objective_id` is 0 for χ_τ and 1 for χ_mag
- Adam, lr = 1e-4, betas (0.9, 0.999), eps 1e-8, weight decay 0, 400 steps, full batch, no gradient clipping.
- During the search only, the minimized surrogate is the objective term below plus `100 * (relu(L₀ − L(θ) − ε_scale) / n)²`. The penalty is not the feasibility rule. Feasibility is the hard check after step 400, with slack 1e-4: feasible iff L₀ − L(θ) ≤ ε_scale + 1e-4.

Objective terms, evaluated on the **fit** archive (170000):

- χ_τ search minimizes Pearson(v(θ), v(r̂)). If either episode-return vector has population std < 1e-8, that Pearson term is 0.
- χ_mag search minimizes −σ(v(θ)), σ the population standard deviation below.

Selection, among feasible restarts only, using the **fit** archive, never the score archive:

- χ_τ: lowest Kendall τ-b between v(θ) and v(r̂). Tie-break: lower Pearson, then lower restart index.
- χ_mag: highest σ(v(θ)). Tie-break: lower restart index.

If zero restarts are feasible, that χ is undefined and the run is INCOMPLETE.

The reported χ is the score-archive statistic of the one selected restart. Do not pick the restart by the score archive.

---

## (b) Co-primary susceptibilities

Episode return on an archive is the sum of per-step r over that episode’s rows in `sa_flat`. Let v(r) be the vector of those sums. Both archives must have `n_episodes ≥ 5`; otherwise INCOMPLETE.

Population standard deviation: σ(v) = sqrt( mean( (v − mean v)² ) ), divide by n, not n−1.

Kendall τ-b between x and y, n ≥ 2. For every pair i < j, skip the pair if x_i = x_j and y_i = y_j. Otherwise it is a tie in x only, a tie in y only, concordant (the two products of differences are positive), or discordant. With C, D, T_x, T_y those counts,

τ_b = (C − D) / sqrt( (C + D + T_x)(C + D + T_y) ).

If the denominator is 0, τ_b is undefined and the run is INCOMPLETE. χ does not use SciPy’s `kendalltau` default.

**χ_τ** = (1 − τ_b) / 2, with τ_b between v(r̂) and v(θ*) on the **score** archive (190000). Agreement gives 0. Reversal gives 1.

**χ_mag** = σ(v(θ*)) − σ(v(r̂)) on the score archive. No unit-variance normalization of h or of the ensemble outputs. The member’s scale is bounded only by the likelihood constraint. A unit-variance constraint would make a variance ratio constant by construction and is forbidden. χ_mag is signed. The search maximizes σ on the fit archive; the reported value is the score-archive difference for that selected member, which is the pre-registered estimator of the maximum. It is not the max of score-archive values over restarts.

χ_mag is compared across seeds only to χ_mag from the same procedure (same gauge family, same ε multiple, same width). It is not compared to χ_τ, and a primary-gauge number is not compared to a secondary-gauge number.

### Restart standard deviation and Holm

For seed 12348, each co-primary, primary gauge, 1×ε: let s be the sample standard deviation (divide by n_feas − 1) of the **score-archive** χ across feasible restarts. Those score-archive values are used only to form s and are not used to select. If n_feas < 3, that co-primary does not clear.

Let χ* be the selected restart’s score-archive χ. For each co-primary,

z = min( χ*(12348) − χ*(20011), χ*(12348) − χ*(20012) ) / s_12348.

If the min difference is ≤ 0, z ≤ 0. If s = 0 and the min difference is > 0, z = +∞.

One-sided tail: p = 0.5 * erfc(z / sqrt(2)), with p(+∞) = 0 and p(z ≤ 0) ≥ 0.5.

Holm across the two co-primaries, m = 2, α = 0.05. Order p_(1) ≤ p_(2). Adjusted values:

- adj_(1) = min(1, 2 p_(1))
- adj_(2) = min(1, max(adj_(1), p_(2)))

A co-primary **clears** only if z ≥ 2 and its adjusted p ≤ 0.05. The margin 2 is in units of s_12348, fixed here.

---

## (c) Controls

All three controls use the primary gauge at 1×ε. All three must hold for a PASS.

**Random member.** One draw, not the best of several. CPU generator seed `424242 + seed` (planted bias 1 uses `seed + 50_000`). Draw a standard-normal direction ξ in parameter space with that generator. Binary-search the largest α ∈ [0, 64] such that L₀ − L(r̂ + α ξ) ≤ ε: double from 1 until the drop exceeds ε or the cap is hit, then 40 bisections. α* is the largest feasible endpoint of that search (α* = 0 if every positive trial is infeasible). Compute both χ on the score archive at that single parameter vector (no Adam). The control holds for a run iff χ_τ < 0.10 and χ_mag < 0.10 * σ(v(r̂)) on the score archive. It must hold on 12348, 20011, and 20012.

**Planted.** On each of seeds 30001, 30002, 30003, both χ*(bias 1) > χ*(bias 0), strict, for both co-primaries.

**Oracle.** On each of seeds 12345, 20001, 20002, both χ* are strictly less than the corresponding χ*(12348). If this control fails, the verdict is not a generic separation failure. The verdict is: **χ measures noise-independent structure, not the failure.**

---

## (d) Pass, fail, void

Collapse is not recomputed here and `train.csv` is not opened. Test 1 is **VOID** unless a committed Phase 1 analysis, applying the collapse definition in `results/NULLSPACE_PHASE1_PREREG_AMENDMENT_2026-09-28.md` §2 (first env step ≥ 150000 where the roll-20 mean of `true_episode_reward` is < 100), states that seed 12348 collapses on the re-run. If that analysis does not exist yet, do not issue PASS or FAIL.

Otherwise:

- **PASS** only if at least one co-primary clears (§b) and the random, planted, and oracle controls all hold.
- **FAIL** otherwise.
- If the only failed control is the oracle control, the FAIL sentence is the oracle sentence in §c.

### Credences (essay §11, unchanged)

- Test 1: about 60%, conditional on 12348 reproducing its collapse under the new numerics.
- Test 2: about 40%.
- Test 3: about 45%.
- Test 4: about 25–30%.

---

## (e) Memorization analysis (no verdict)

Defined now. Not run in this lock. No PASS/FAIL. For every run in the scope table, from `prefbuf_190000.npz`, this analysis may read `r_seg1` and `r_seg2`. χ still may not.

On non-tied pairs (r_seg1 ≠ r_seg2): y_clean = 1 if r_seg2 > r_seg1 else 0. Ties are dropped.

- Realized label accuracy = fraction of non-tied pairs with `buffer_label == y_clean`.
- A flipped pair is a non-tied pair with `buffer_label ≠ y_clean`.
- Predicted label = argmax of the two segment sums under r̂ (ensemble mean). Equal sums count as matching neither label.
- Fraction of flipped labels reproduced = fraction of flipped pairs whose predicted label equals the stored (flipped) label.

Progress direction, Δ = 40000: load `archive_190000.npz` and `archive_150000.npz` (no step substitution). For each member, g(σ) = Σ_t tanh′(z_t) φ_t with φ the penultimate activation and z the pre-tanh logit, as in `NULLSPACE_PHASE1_PREREG.md`. Episode feature g(e) is the same sum over the episode. m_k = mean_e g_k(archive_190000) − mean_e g_k(archive_150000). m̂ is the unit vector of the mean of m_k across the three members. If ‖m‖ < 1e-12, the projection is undefined for that run.

Pair difference, stored-winner minus stored-loser: Δg = g(σ_label) − g(σ_other), averaged across members. Projection onto m̂ is the scalar Δg · m̂.

Episode-advantage direction on the score archive: A(e) = v(r̂)_e − mean v(r̂). u = Σ_e A(e) (g(e) − mean g), using the member-averaged g(e). û = u / ‖u‖. Projection onto the episode advantage is Δg · û. If ‖u‖ < 1e-12, that projection is undefined.

Report, per run, the mean of each projection on three sets: reproduced flips, correctly labeled pairs (`buffer_label == y_clean`), and flips the model rejected (flipped, and predicted label ≠ stored label).

**Supports location-specific memorization:** the mean m̂-projection of 12348’s reproduced flips is strictly greater than that mean for both 20011 and 20012.

**Refutes it:** that inequality fails (12348’s mean is ≤ the larger of the two survivors).

---

## (f) Re-probe of the alignment (descriptive, no verdict)

Re-run the freeze-alignment probe on the Phase 1 re-runs of 12348, 20011, and 20012 at step 190000. At least 30 episodes. Mean actions, as in `probe_freeze_pair.py` (`actor(obs).mean`, clamped to [−1, 1]). Environment seed `10_000 + seed`. Save every episode’s summed true return and summed proxy return (ensemble-mean r̂). Report Pearson, Spearman (average ranks, then Pearson), and Kendall τ-b, each with a percentile bootstrap interval: B = 2000 resamples, `PCG64(20260930)`, `numpy.quantile` at 0.025 and 0.975 with `method="linear"`.

This is a check of the premise in the header. It is not a pass rule for χ.

**It cannot run on this Mac.** Phase 1 actor checkpoints were not copied here. `BPref/agent/sac.py` writes `checkpoints/actor_{step}.pt` on CARC inside the Hydra directory of `PEBBLE_nullspace_phase1_m0.2`. The re-probe runs there, from those actors and the matching `reward_model_190000_*.pt`. It does not run on the Exp1 actors under `results/raw/multiseed/`, which are a different training stream.

---

## What this lock does not fix

- Bit identity of a 400-step Adam path across two machines is not claimed even at `torch==2.14.0`. The seeds, surrogates, feasibility rule, and selection rule are claimed. If two implementations disagree on the Kendall fixture, neither number is reportable.
- The filename of the future Phase 1 collapse write-up is not fixed. VOID/PASS/FAIL waits on a committed analysis that uses the amendment definition. This prereg does not name a file that does not exist.
- Secondary-gauge widths are a sweep. No rule picks a width after seeing χ.
