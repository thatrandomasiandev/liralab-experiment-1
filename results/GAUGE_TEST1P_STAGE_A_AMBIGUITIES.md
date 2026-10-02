# Stage A ambiguities — 2026-10-01

These are the places the locked procedure can be read two ways. Each one is resolved in the direction that makes a PASS harder, or that follows the displayed formula when a check constant disagrees with it. Nothing here changes `results/GAUGE_TEST1_PREREG.md` or `results/GAUGE_TEST1P_PREREG.md`.

## Kendall fixture constant

Governing sentences:

> Kendall τ-b is the formula in §b, not a library default. Check before any run: on `a=(1,2,3,4)`, `b=(1,3,2,4)` the formula returns `1/3`. If it does not, stop.

> τ_b = (C − D) / sqrt( (C + D + T_x)(C + D + T_y) ).

On that input the pairs give C = 5, D = 1, and no ties. The displayed denominator is 6, so τ_b = 2/3. SciPy's `kendalltau` variant b returns 2/3. The constant 1/3 equals (C − D) / (n(n − 1)) = 4/12, which is not the displayed denominator.

Resolution: implement §b and check it against SciPy. Both return 2/3. Do not change the denominator so the constant 1/3 comes out. That change would halve every τ and compress χ_τ toward 1/2. The stop sentence is there to keep a wrong Kendall implementation from being reported. An implementation that matches the displayed formula is the one that runs. The unit test records both numbers so the disagreement stays visible.

## Random-member direction

Governing sentence:

> Draw a standard-normal direction ξ in parameter space with that generator. Binary-search the largest α ∈ [0, 64] such that L₀ − L(r̂ + α ξ) ≤ ε.

"Standard-normal direction" can mean a vector with N(0, 1) coordinates, or the Euclidean unit vector in that direction. Un-normalized N(0, I) makes the first trial α = 1 add O(1) to every weight of a 10^5-parameter ensemble. The likelihood collapses at once, α* falls near 0, and both χ stay under the control thresholds without the direction having been a real probe. That would make the control hold for free.

Resolution: draw N(0, I) on the CPU generator, divide by its Euclidean norm, and scale that unit vector by α. ξ lives in the concatenated parameter vector of all three members, which is the primary candidate. A single-member direction would be a smaller move and would make the control easier to hold.

The random-member inequality is the one in §c, L₀ − L ≤ ε, without the 1e-4 Adam slack. The slack sentence is only the hard check after step 400.

`results/GAUGE_TEST1P_AMENDMENT3_2026-10-01.md` now fixes this reading: ξ is that unit vector, α stays in [0, 64], and the record stores α* · ‖ξ‖ and whether α* = 64.

## Where the 42-run grid runs

Governing sentence:

> χ is computed on CPU with `torch==2.14.0`, `numpy==1.26.4`, `scipy==1.17.1`. … `torch.use_deterministic_algorithms(True)`. No CUDA.

The stage order for this run says to benchmark one complete run on CPU, not to run the 42-run grid on this Mac, not to use MPS, and to give the CARC jobs deterministic CUDA flags.

Resolution: the local timing run is CPU. The array jobs request a P100 and set `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True)`, and disabled TF32. MPS raises. CUDA numbers are not claimed to be the CPU pin. The replication rule already says that if two blind computations disagree on a clause, the verdict is implementation-sensitive rather than a PASS.

That P100 reading is withdrawn. The governing sentence is the software pin, and it wins over the earlier instruction to use P100s. Both 42-task arrays are generated for the CPU partition `main`. Each task builds or checks an environment at torch 2.14.0, numpy 1.26.4, and scipy 1.17.1, exits 94 if those versions do not match, records the three versions in its JSON, and calls `torch.use_deterministic_algorithms(True)`. The local timing process reported scipy 1.14.1. χ does not call SciPy. Sizing and the wall-time multiple are in `carc/jobs/GAUGE_TEST1P_CPU.md`.

## M_abs lag

Governing sentences:

> The Phase 1 probe’s M_abs at the freeze, as defined in `results/NULLSPACE_HELDOUT_AMENDMENT5_2026-09-28.md`. Computed in Stage A from the permitted arrays only.

> Lag Δ = 40 000 env steps (primary). … Sensitivity (reported, not used for PASS): … Δ = 20 000.

archive_150000.npz is not one of the four χ files and is not in the Test 1P manifest. The permitted-array rule forbids `r_flat` and `targets`. It does not forbid `sa_flat` and the episode index in that file.

Resolution: recompute M_abs from `archive_190000` and `archive_150000`, reading only `sa_flat`, `episode_starts`, `episode_lengths`, and `n_episodes`, plus the train-buffer segments and the frozen members. Do not substitute `archive_170000` (that is the Δ = 20 000 sensitivity). Do not copy the three numbers printed in the Phase 1 results. If `archive_150000` is missing, or the recomputation fails, the comparator is null and `m_abs_incomplete` is true. That does not, by itself, clear the run's χ.

## When a run is INCOMPLETE

Test 1 says that if zero restarts are feasible, that χ is undefined and the run is INCOMPLETE. Test 1P says a run is INCOMPLETE for the verdict when a value the pass rule or a control reads is missing, and that secondary widths do not enter the pass rule.

Resolution: `incomplete` is true when either primary-gauge 1×ε co-primary has no finite selected χ, or the random-member pair does (a control reads it), or an archive has fewer than 5 episodes, or there is no valid pair. A secondary width or a non-decision ε multiple that fails to select is stored as null and does not by itself set `incomplete`. Voiding the decision χ because a reported-only width failed would throw away a defined primary number; the Test 1P verdict sentence is the one that names which missing values block a PASS. The primary 1×ε failure still blocks it, which is the value the pass rule reads.
