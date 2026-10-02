# Amendment to results/GAUGE_TEST1_PREREG.md (2026-10-01)

The constant `1/3` in the Kendall check is a typo. The displayed formula governs. This does not change τ_b, χ_τ, or the pass rule. It removes a stop condition that the formula itself does not meet.

Test 1 says:

> Kendall τ-b is the formula in §b, not a library default. Check before any run: on `a=(1,2,3,4)`, `b=(1,3,2,4)` the formula returns `1/3`. If it does not, stop.

The same document displays

τ_b = (C − D) / sqrt( (C + D + T_x)(C + D + T_y) ).

On that pair the six comparisons are (1,2) vs (1,3), (1,3) vs (1,2), (1,4) vs (1,4), (2,3) vs (3,2), (2,4) vs (3,4), and (3,4) vs (2,4). Five agree in order and one does not: C = 5, D = 1, T_x = 0, T_y = 0. The denominator is sqrt(6 × 6) = 6, so τ_b = 4/6 = 2/3. SciPy’s `kendalltau` variant b returns the same 2/3. The constant 1/3 equals (C − D) / (n(n − 1)) = 4/12, which is not the displayed denominator.

Do not stop. Do not change the denominator so that the check prints 1/3. An implementation that returns 2/3 on that pair is the one that runs. χ still does not call SciPy. The check against SciPy is only a test that the displayed count was implemented.

## Data-present declaration

The data existed. This amendment is locked after the Test 1P runs were already on disk. The author hashed the Stage A inputs as raw bytes for the existing manifest and did not read the arrays inside them for this amendment. Anyone with the checkout could have seen the checkpoint files. This amendment does not certify that nobody else opened them.

The analysis is forbidden to read `train.csv`, `eval.csv`, `causal_window.csv`, and `reward_update_metrics.csv` until Stage B; prefbuf `r_seg` arrays (`r_seg1`, `r_seg2`, `val_r_seg*`); archive `r_flat` and `targets`; any H1 held-out run; and `results/STOC_TEACHER_RESULTS.md` or any other F-STOC output.

The lock manifest is `results/review/GAUGE_TEST1P_MANIFEST.sha256`.
