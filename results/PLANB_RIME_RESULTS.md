# Plan B: RIME against a concurrent PEBBLE control

**Status:** scored under the locked Stage B order. Empirical values below are generated from `results/registry/planb_stage_b_numbers_20261007.json`; no result number was typed into this report independently of that registry.

## Verdicts

**H_B — IMPLEMENTATION-SENSITIVE.** Both scorers agree that the primary CVaR20 bootstrap rejects in the favorable direction. The Stage B scorer nevertheless returns **UNDERPOWERED** because Section 3.4 explicitly labels the halving design underpowered and Section 8 bars a pass when Section 3 applies that label. The independent replica reads that bar as referring only to incompleteness and returns **PASS**. Amendment 1 requires this outcome disagreement to be reported as implementation-sensitive; neither result is selected after inspection.

**Harm — NO HARM POINT ESTIMATE.** In both implementations, neither the mean nor CVaR20 is lower for RIME than for the concurrent control.

**Mechanism — INFORMATIVE.** Both implementations find a strictly lower mean flipped-label reproduction fraction in arm B with all registered fractions defined. Because the primary rejects, the registered mechanism-refuted and mechanism-uninformative clauses do not fire. This is an informative association under the lock, not a standalone causal identification of the path.

**H_H — UNDERPOWERED.** The eligible arm-A, H1, and S1 pool contains no E2 event, so both AUROCs and both permutation p-values are undefined and the four-event minimum fails. H2 is excluded under the erratum.

## Locked order and clause-level results

### 1. Incompleteness

> A run whose maximum `step` is below 490000, or which has fewer than 20 episodes, is INCOMPLETE and is dropped.

The Stage B scorer has 50 complete arm-A runs and 50 complete arm-B runs; the replica has the same structured outcome. No registered arm run was dropped.

### 2. Harm

> If the mean final return on B is strictly less than on A, report harm. The same sentence is reported if CVaR20(B) is strictly less than CVaR20(A).

Stage B reports means A = 525.604 and B = 646.473, a B-minus-A difference of 120.87. The replica reports A = 525.604, B = 646.473, and difference 120.87. Stage B reports CVaR20 A = 297.132 and B = 465.732, a difference of 168.6; the replica reports 297.132, 465.732, and 168.6. Neither comparison is harmful in either implementation.

### 3. Primary CVaR20 bootstrap

> Primary endpoint. CVaR20 of final true return, arm B greater than arm A, the bootstrap in §3.2 (iii).

Both implementations use the registered generator and bootstrap count. Stage B and the replica both report p = 0.001 and reject in the favorable direction. The point statistic is 168.6 in both implementations at registry precision.

The lock separately states:

> This primary is UNDERPOWERED. Under the halving mixture its power at n = 50 is 0.383, standard error 0.010869935602385139.

The registered halving power is 0.383 with Monte Carlo standard error 0.0108699. This declaration creates the H_B verdict disagreement described above; it does not change the agreed bootstrap outcome.

### 4. Secondary E2 Fisher test

> Secondary endpoint. E2 rate, the Fisher test in §3.2 (ii), arm B lower than arm A. It does not gate H_B.

Both arms have 0 E2 events among 50 complete runs. The B-versus-A table is therefore identical across implementations, the odds ratio is undefined, and both report one-sided p = 1. The secondary does not reject.

### 5. Reported mean permutation

> Statistic `mean(B) − mean(A)` on the per-run final returns. Permutation test: pool the complete runs, reassign the arm labels, and count assignments with statistic at least as large as observed.

Both implementations report p = 0.0005 and a positive mean difference. This reported test rejects in the favorable direction but remains report-only.

### 6. Reproduction summary

> Report only. The flipped-label reproduction fraction of each complete run, and the AUROC of that fraction against E2 on the pooled complete runs of A and B.

All 50 fractions in each arm are defined. Stage B reports mean reproduction A = 0.969732 and B = 0.441487; the replica reports 0.969732 and 0.441487. There are no E2 positives in the pooled arms, so reproduction AUROC and its p-value are undefined in both implementations.

### 7. H_H

> Minimum events. At least 4 E2 runs and 4 non-E2 runs in the scored pool. Below either count the verdict is UNDERPOWERED.

The eligible pool has 0 E2 events and 63 non-events across 63 scored runs. Both held-out error and ensemble standard deviation therefore have undefined AUROC and p-value. The event minimum fails, so both implementations return UNDERPOWERED.

## Final-return distributions

![Final-return distributions with CVaR20 tails marked](figures/planb_final_return_distributions.png)

Each point is one complete run. Orange points are the ten lowest returns in that arm, and the short dark-red segment is their mean, the registered CVaR20. The entire marked lower tail shifts upward in arm B; the bootstrap tests the difference between those two marked means. The plot also shows why the Fisher endpoint is silent: no point falls below the E2 threshold, so the observed result is a lower-tail and mean-return result rather than a collapse-count result.

## Independent replication

The following comparisons use clause outcomes, not float equality:

- incompleteness: agreement (COMPLETE);
- harm: agreement (no harm point estimate);
- primary bootstrap: agreement (PASS);
- secondary Fisher: agreement (FAIL);
- reported mean permutation: agreement (PASS);
- reported reproduction AUROC: agreement (UNDEFINED);
- reproduction summary: agreement after mapping Stage B's `mechanism_consistent` to the preregistered `informative` category;
- H_H: agreement (UNDERPOWERED);
- H_B verdict: disagreement (Stage B UNDERPOWERED; replica PASS), hence **implementation-sensitive**.

Float differences are numerical only. The maximum absolute per-run return difference is 2.27374e-13; the arm-A mean difference (Stage B minus replica) is 1.13687e-13; and the arm-A reproduction-mean difference is -1.11022e-16. CVaR values, p-values, event counts, and every clause outcome other than H_B agree exactly at stored precision.

The replica reports 232 accessed paths. Every reported path is relative, contains no parent traversal, and appears in the committed sandbox manifest; the reported access list therefore stayed inside the sandbox allowlist. This is a check of the returned list, not proof of operating-system confinement.

## Deviations and provenance

### Plan B blinding log, reproduced in full

# Plan B blinding log

This ledger records any known opening of Plan B CARC logs or output files. Every
fact below comes from Josh's sacct/sbatch/tail output on 2026-10-06.

## 2026-10-06 runtime tail deviation

For a runtime check, Josh ran `tail -3` on
`carc/logs/planb-rime-12747853_0.out` (Plan B arm B, task 0, seed 21154).
Josh and Claude saw the three displayed training-log lines.

The three lines were steps 151000-153000 and included training-log fields `R`
(learned reward) and `TR` (true return). The `TR` values shown were `319.3418`,
`394.2014`, and `424.7793`.

No other Plan B log line or file was viewed. These values are mid-training,
before the 190k freeze, and are not the final-return endpoint. They were not
used for any decision. The runtime conclusion used only `S` (step) and `D`
(seconds per 1000 steps).

Future runtime checks must filter to step and duration fields only, for example:

```bash
grep -o "S: [0-9]*\|D: [0-9.]* s"
```

The Plan B Stage B results file must reproduce this entry in its deviations
section.

### H2 exclusion

The H2 erratum governs: “Therefore the decision rule fixed on 2026-10-06 applies: H2 is excluded from this pre-registration and is not added later.” The present H_H pool therefore contains arm A, H1, and eligible S1 only.

### Version records

Every arm-A and arm-B `versions.json` is present, but `git_hash` is null in all Plan B arm records. S1 has no `versions.json`. The missing hashes do not alter the registered statistics, but they weaken reconstruction of the exact training source and are retained as deviations.

### Sealed records

- Stage A: `77324c940c0868a6b32702e2c1537447e9edc87a`;
- independent replica return: `c20e4d9545a7e79e21fd5bc3f6ebfc9d27c2a0a5`;
- Stage B scores, committed before the replica was opened: `5183345edf20bf9d613f1e128a5e23335b5550e5`.

## Limitations

The concurrent comparison has 50 runs per arm, but it was pre-declared underpowered for a halving of the collapse rate. No E2 event occurred in either arm, so the Fisher endpoint, reproduction AUROC against E2, and H_H ranking test cannot distinguish the hypotheses they target. The experiment covers one Walker task with a scripted Mistake teacher. It does not establish transfer to human preferences, another task, another PbRL algorithm, or disagreement sampling.

## Ready / Not evidence yet / To claim

**Ready:** the complete-run scoring, harm point estimates, primary bootstrap, secondary Fisher test, mean permutation, Stage-A reproduction comparison, H_H event count, clause-level independent replication, and implementation-sensitive H_B verdict are sealed.

**Not evidence yet:** a collapse-rate reduction, a defined E2 AUROC for reproduction, confirmation of held-out error as a predictor, transfer beyond Walker, or a human-teacher result.

**To claim a finding:** resolve the preregistered UNDERPOWERED-versus-PASS interpretation before another study, then run a pre-registered population with enough E2 and non-E2 outcomes to meet the diagnostic event minimum and adequate power for the halving alternative, with at least a second task and a non-scripted feedback source.
