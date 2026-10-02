# Amendment 5 to results/GAUGE_TEST1P_PREREG.md (2026-10-02)

**Locked before data:** the base-rate runs governed here do not exist and have not been submitted. This amendment does not open or use any outcome from the existing Test 1P pools.

## Pre-registered expansion pool

Base-rate setting S1 (`PEBBLE_nullspace_baserate_m0.2_fb1000`, seeds 21031–21040) is a pre-registered expansion pool for Test 1P. It is used only if the primary ten-run Mistake verdict is **UNDERPOWERED** under `results/GAUGE_TEST1P_PREREG.md`, meaning that E2 has fewer than two positives or fewer than two negatives among seeds 21051–21060.

If and only if that trigger fires, the primary analysis is rerun once on the twenty Mistake ε = 0.2 runs formed by seeds 21051–21060 and 21031–21040. The rerun uses the unchanged E2 definition; the same χ_τ and χ_mag co-primaries at the primary gauge and 1×ε; the exact one-sided permutation AUROC p-value over every label assignment with the observed number of positives; Holm correction across the two co-primaries; the AUROC threshold of 0.75; the same random-member, planted, and oracle controls; and the same independent-replication rule in `results/GAUGE_TEST1P_REPLICATION_RULE_2026-10-01.md`. The two blind implementations are scored separately under that rule. This is the only expansion and the analysis is rerun at most once.

If E2 still has fewer than two positives or fewer than two negatives in the twenty-run pool, the verdict remains **UNDERPOWERED**. The expansion cannot turn a non-UNDERPOWERED ten-run PASS or FAIL into a different verdict.

## Blind S1 Stage A lock

S1 χ is computed blind using the Stage A procedure in `results/GAUGE_TEST1P_PREREG.md`, as amended by `results/GAUGE_TEST1P_AMENDMENT3_2026-10-01.md` and `results/GAUGE_TEST1P_AMENDMENT4_2026-10-01.md`: CPU only, pinned software versions, and permitted arrays only. Both independent implementations' S1 Stage A records are committed before any S1 outcome file is opened, whether or not the expansion trigger fires. The forbidden S1 outcome files are `train.csv`, `eval.csv`, `causal_window.csv`, and `reward_update_metrics.csv`; the existing restrictions on non-permitted preference-buffer and archive arrays also remain in force.

## S2 exclusion

Base-rate setting S2 (`PEBBLE_nullspace_baserate_m0.3_fb500`, seeds 21041–21050) is excluded from Test 1P entirely. With `max_feedback=500`, its reward model freezes substantially earlier than step 190000, so the locked step-170000 fit archive and step-190000 checkpoint, preference buffer, and score archive do not correspond to its freeze. S2 serves only the base-rate question in `results/BASE_RATE_PREREG.md`.

## Configuration identity and logging flag

S1 and the Stoc Mistake arm use the same training configuration relevant to this pooled test, apart from seed and experiment tag. S1 must set `log_teacher_acc=true`, matching the Stoc Mistake arm. This is a logging-only flag: it records teacher-label accuracy and does not alter the training computation. Before the base-rate job is submitted, a paired local CPU smoke test must compare otherwise identical runs with the flag false and true and require bit-for-bit identity of the final actor and reward-model weights. If either comparison differs, S1 cannot be pooled under this amendment and a further pre-outcome amendment is required.

## Unchanged scope

This amendment changes only the conditional expansion above. The original ten-run analysis remains primary and is evaluated first. All event definitions, co-primary definitions, thresholds, exact tests, multiplicity correction, controls, comparator reporting, blinding requirements, incompleteness rules, and replication requirements remain as locked except where the twenty-run rerun necessarily replaces the ten-run Mistake pool.
