# Base-rate sequencing — 2026-10-07

This note records execution order only. It changes no endpoint, eligibility rule,
threshold, analysis, or verdict.

S1 is part of the Plan B \(H_H\) pool. `results/PLANB_RIME_PREREG.md` §4 says:

> S1 | 21031–21040 | `results/BASE_RATE_PREREG.md` setting S1: the same training knobs, `log_teacher_acc=true`. Amendment 5 excludes S2 (`max_feedback` 500) because the freeze is not at step 190000. S2 is not eligible here either. | Included only if both Amendment 5 S1 Stage A χ records are already committed before any S1 outcome file is opened. If they are not committed when the first outcome file of this pool is opened, S1 is absent and is not added later.

The required blind S1 χ records are sealed in commit
`fd089c94dc8d804607693559f49132fda31336b1`. S1 outcomes remain unopened.
The base-rate analysis under `results/BASE_RATE_PREREG.md` is deferred until
Plan B Stage B has scored \(H_H\), so that the Plan B test opens and scores the
eligible \(H_H\) pool in its locked sequence.

S2 is not in the \(H_H\) pool. It is deferred with S1 because
`results/BASE_RATE_PREREG.md` locks a joint two-setting pilot decision:

> Pilot-setting rule (locked, applied **after** both rates are reported): choose the **first** setting in order S1 → S2 whose estimated failure rate is **≥ 30%**. If neither meets ≥ 30%, do not invent a third setting here; open a dated amendment.

Accordingly, neither base-rate setting is analyzed early. After Plan B Stage B
scores \(H_H\), the base-rate analysis reports both settings and applies the
existing ordered pilot rule unchanged.

## Data-present declaration

The S1 and S2 runs existed before this note. The blind S1 χ records from both
implementations are committed, but no S1 or S2 outcome file was opened for this
note. The author could have seen the run files and the committed blind S1 χ
records. The forbidden outcome files remain `train.csv`, `eval.csv`,
`causal_window.csv`, and `reward_update_metrics.csv`; non-permitted
preference-buffer and archive arrays also remain unopened. This note uses no
run input and introduces no new analysis rule.
