# FLAP ceiling

Label: EXPLORATORY. Development data only, the ten Stoc Mistake runs. The P5 failure stands. This note does not change PLAN.md, REPORT.md, or DIAGNOSTIC.md.

The question is whether correcting every flipped label makes the reward track true segment return better than r-hat. The metric is the Q1 segment Spearman. The reported means are 0.4586378677366733 for r-hat, 0.45605202782517384 for the stored-label refit, and 0.6490756117225732 for the corrected-label refit. The keys are mean.segment.rhat, mean.segment.stored_refit, and mean.segment.corrected_refit.

The corrected-label mean is strictly greater than r-hat and strictly greater than the stored-label refit. The answer is yes, and the reading is a correction effect.

The stored-label refit is the control for those extra steps. It does not enter the yes/no against r-hat. Its mean is 0.45605202782517384. The reading effect is "correction".

Corrected run means sit above r-hat on 10 of the scored seeds, and above the stored-label refit on 10. Those counts are descriptive. The answer uses the cross-seed mean. Trained pairs per seed are [800, 800, 800, 800, 800, 800, 800, 800, 800, 800]. Labels changed per seed are [188, 152, 174, 160, 159, 154, 176, 167, 175, 182]. Flips per seed are [188, 152, 174, 160, 159, 154, 176, 167, 175, 182].

Episode Spearman is stored beside the reading and does not change it. The episode means are 0.4714786967418546 for r-hat, 0.46342857142857136 for the stored-label refit, and 0.6536541353383457 for the corrected-label refit.

The r-hat wiring check against the committed replay has max absolute deltas [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0].

## Ready

The ceiling code, the per-seed JSON, and ceiling.json are the record of this pass. The fitter is nsd.flap.fit_preference_module at FOLD_STEPS_DEFAULT, FOLD_LR_DEFAULT, and seed 0, starting from the saved last layer.

## Not evidence yet

This is the development set the replay already used. The P5 failure stands. The refit trains the last linear layer for the locked step count and leaves the trunk frozen, so the answer is about that procedure. A from-scratch retrain on corrected labels was not run.

## To claim a finding

A finding would need a pre-registered correction on new Stoc Mistake runs, at the paper seed count, with Q1 segment Spearman as the endpoint. Another pass over these ten buffers cannot confirm it.
