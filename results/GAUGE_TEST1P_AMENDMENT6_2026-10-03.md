# Amendment 6 to results/GAUGE_TEST1P_PREREG.md (2026-10-03)

**Locked before the replacement Stage A and before outcomes:** Stage B has not
run. No outcome file has been opened. `results/STOC_TEACHER_RESULTS.md` does
not exist. The χ values committed in `90da4e7` were seen only as χ values,
never next to an outcome.

## Feasible-ray repair

The locked constrained search did not return a feasible primary χ_mag restart
in any of the 42 runs. This amendment changes how an infeasible final iterate
is converted into a candidate; it does not change an objective, constraint,
selection statistic, or pass rule.

For every restart of every objective and gauge, run the unchanged 400 Adam
steps. Let θ_final be that final iterate and θ_hat be the unperturbed reference:
the three frozen reward-model members for the primary gauge, and h = 0 for the
secondary gauge.

1. Evaluate the existing hard feasibility rule at θ_final.
2. If θ_final is feasible, leave it unchanged.
3. If θ_final is infeasible, replace it with the largest feasible point on
   the ray

   θ_hat + α(θ_final − θ_hat), for α in [0, 1].

   Find α with the same 40-step bisection used by the random-member control.
   The feasible endpoint starts at α = 0 and the infeasible endpoint starts at
   α = 1. At each step, test their midpoint and retain it as the feasible or
   infeasible endpoint. After 40 steps, use the feasible endpoint.
4. Feasibility for this repair is exactly
   L0 − L ≤ epsilon × multiple, with no slack.
5. Compute the fit-archive selection statistics and score-archive χ values at
   the resulting point. Store the resulting likelihood drop and feasibility
   status in the restart record.

A feasible final iterate is not projected or otherwise changed. This amendment
does not add Adam steps, change the surrogate penalty, retry an optimization,
or choose a point using the score archive.

## Unchanged rules

Selection remains on the fit archive. χ_tau and χ_mag remain the two
co-primaries at the primary gauge and 1×epsilon. The margins, random-member
control, planted control, oracle control, exact tests, Holm correction, and the
independent-replication rule are unchanged.

The superseded Stage A commits `c1ae188` and `90da4e7` remain in repository
history as the record of the failed locked procedure. They are not used for
any Test 1P verdict. A replacement Stage A from both blind implementations
must be committed before any outcome file is opened.

## Data-present declaration

The data existed before this amendment. The 42-run Stage A and replica records
already existed and were committed blind. The author could have seen the χ
records and did see them only without outcomes. Anyone with the checkout could
have seen the permitted checkpoint inputs and blind χ records. No outcome file
has been opened, Stage B has not run, and
`results/STOC_TEACHER_RESULTS.md` does not exist.

The replacement analysis remains forbidden to read `train.csv`, `eval.csv`,
`causal_window.csv`, and `reward_update_metrics.csv`; preference-buffer
`r_seg1`, `r_seg2`, and `val_r_seg*`; archive `r_flat` and `targets`; every H1
held-out run; and `results/STOC_TEACHER_RESULTS.md` or any F-STOC output.

The lock manifest is `results/review/GAUGE_TEST1P_MANIFEST.sha256`.
