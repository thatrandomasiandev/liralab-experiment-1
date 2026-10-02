# Replica ambiguities for Test 1P Stage A

**Written:** 2026-10-01, with the independent replica in `replica_test1p/`.  
**Not a result.** This file records readings of the pre-registration. It contains no population χ.

The hypothesis these readings are not allowed to favor is: high χ predicts persistent collapse. Where a choice would raise that χ, or would turn an infeasible search into a finite high score, the replica takes the other reading. Where the effect on χ cannot be known without the outcomes, the reading is the literal one and is not tuned.

## Kendall fixture

Test 1 §b displays

τ_b = (C − D) / sqrt( (C + D + T_x)(C + D + T_y) )

and then says that on a = (1, 2, 3, 4), b = (1, 3, 2, 4) the formula returns 1/3. It does not. That pair has C = 5, D = 1, T_x = T_y = 0, so the displayed formula returns 2/3. `scipy.stats.kendalltau(..., variant="b")` on this machine (SciPy 1.14.1) returns the same 2/3. The software pin names SciPy 1.17.1; χ does not call SciPy, and the JSON records the version that actually ran.

The replica follows the displayed formula. It does not change the formula to hit 1/3. A constant episode-return vector makes the denominator 0, so τ_b is undefined and that χ is undefined. SciPy returns NaN on the same input. The replica does not substitute 0.

Concordance is the product of the two differences being positive. A pair that falls in both coordinates is concordant. That is the count that matches the formula and SciPy. Reading the parenthetical “two products of differences” as “both differences must be positive” would drop those pairs and would not match SciPy.

## What is trained

“Restart 0 is the exact initialization” is the starting point: no 0.01 noise. The same paragraph then specifies 400 Adam steps for every restart. All eight restarts, including 0, are trained. An untrained restart 0 would be feasible with χ = 0 and would be selected whenever every trained restart left the feasible set, which replaces INCOMPLETE with a zero. The replica does not do that.

## Selection when a statistic is undefined

A restart with an undefined fit-archive τ_b is not eligible for χ_τ selection. A non-finite likelihood drop is infeasible. If no eligible restart remains, that χ is null and the run is `incomplete`. The other co-primary is still stored if it is finite. `incomplete` is true if either co-primary is missing or the random-member χ is missing, so the run cannot be treated as a finished score.

## Archives

Episode bounds are the stored `episode_starts` and `episode_lengths`, and they must agree with `n_episodes` and with the length of `sa_flat` (starts are the cumulative sums of the lengths). If they disagree, the run is INCOMPLETE. Inventing a slice could create a ranking.

A Stage A path that is absent from the manifest, whose SHA-256 disagrees with the manifest, or that is not on disk, exits 93 and writes no JSON. The pre-registration’s INCOMPLETE label is for a verified run that cannot be scored. An unverified file is not given a record.

## Parameter order and the random direction

The pre-registration does not say the order in which parameter tensors consume the generator. The replica walks member 0, then 1, then 2, and within a member `parameters()` order. The same order is used for restart noise and for ξ. It was not chosen by trying orders.

ξ is an independent standard normal coordinate on each parameter, not a unit vector. “Standard-normal direction” is that draw. α absorbs the scale along the same ray, up to the bisection grid.

The random-member search doubles from 1 through the cap 64. α* is the largest feasible endpoint of that search, with feasible meaning L_0 − L ≤ ε and with no 1e-4 slack. The slack is only the hard check after Adam. If 64 is feasible there is no infeasible end, so the 40 bisections are not run and α* = 64. If every positive trial is infeasible, α* = 0.

## Numerics that the text does not name

The ensemble mean of the three per-step outputs is computed in float32. Segment sums, episode sums, and the log-likelihood sum are accumulated in float64. The pre-registration requires float64 for the log-likelihood sums and does not name the episode-sum dtype. Float64 sums avoid float32 rounding that would manufacture a rank change.

Adam is the single-tensor update (`foreach=False`, `fused=False`), with the stated lr, betas, eps, and zero weight decay. The foreach kernel is a different numeric path. The choice is so that two calls on this machine match. It was not tuned to χ.

Task ids follow the Population table from top to bottom. Inside a row, seeds are expanded in the order written. The planted row names bias 0 before bias 1, so tasks 36–38 are bias 0 seeds 30001–30003 and tasks 39–41 are bias 1 with the same seeds. That index order does not change a χ.

The original software pin says CPU and no CUDA. This replica accepts `--device cuda` with TF32 off, cuDNN deterministic, benchmark off, and `torch.use_deterministic_algorithms(True)`, and it accepts CPU. It refuses MPS. The JSON records the device. Bit identity with the CPU pin is not claimed; the replication rule already says it is not.

## Amendment 3

`results/GAUGE_TEST1P_AMENDMENT3_2026-10-01.md` replaces the un-normalized reading above. ξ is the unit vector of the N(0, I) draw in member 0, 1, 2 `parameters()` order. α is still searched in [0, 64] with no Adam slack. The record stores α* · ‖ξ‖ and whether α* = 64.
