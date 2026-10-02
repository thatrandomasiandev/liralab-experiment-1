# Amendment to results/GAUGE_TEST1_PREREG.md (2026-10-01)

One reading of the random-member direction. This does not change the search interval or the feasibility rule in Test 1 §c.

Test 1 says:

> Draw a standard-normal direction ξ in parameter space with that generator. Binary-search the largest α ∈ [0, 64] such that L₀ − L(r̂ + α ξ) ≤ ε.

ξ is the Euclidean unit vector of one N(0, I) draw. The draw is over the concatenated parameters of all three ensemble members, in member 0, then member 1, then member 2, and within a member in `parameters()` order. Divide that vector by its Euclidean norm. If the norm is 0, ξ is the zero vector. α is searched in [0, 64] exactly as in Test 1 §c: double from 1 until the drop exceeds ε or the cap is hit, then 40 bisections. α* is the largest feasible endpoint. α* = 0 if every positive trial is infeasible. The inequality is L₀ − L ≤ ε, without the 1e-4 Adam slack.

Both implementations record α* · ‖ξ‖, the Euclidean norm of the perturbation actually added, and whether the cap of 64 was reached (α* = 64). With ξ a unit vector, α* · ‖ξ‖ equals α* unless the draw was the zero vector.

## Data-present declaration

The data existed. This amendment is locked after the Test 1P runs were already on disk. The author hashed the Stage A inputs as raw bytes for the existing manifest and did not read the arrays inside them for this amendment. Anyone with the checkout could have seen the checkpoint files. This amendment does not certify that nobody else opened them.

The analysis is forbidden to read `train.csv`, `eval.csv`, `causal_window.csv`, and `reward_update_metrics.csv` until Stage B; prefbuf `r_seg` arrays (`r_seg1`, `r_seg2`, `val_r_seg*`); archive `r_flat` and `targets`; any H1 held-out run; and `results/STOC_TEACHER_RESULTS.md` or any other F-STOC output.

The lock manifest is `results/review/GAUGE_TEST1P_MANIFEST.sha256`.
