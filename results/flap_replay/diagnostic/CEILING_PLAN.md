# FLAP ceiling — answer rules (locked before any ceiling number)

Label on every output: **EXPLORATORY**. Development data only. This file is the parent of later ceiling commits. No Spearman and no yes/no exists when this file is committed.

The P5 failure stands. `results/flap_replay/PLAN.md`, `results/flap_replay/REPORT.md`, `results/flap_replay/diagnostic/DIAGNOSTIC.md`, and every phase-2 file stay unchanged. Any path containing `phase2` or `PEBBLE_phase2_` is refused and not opened.

## Question

If every flipped label were corrected, would the reward track true return better than r-hat on post-freeze states? If it would not, no flip-correction method can improve Q1 on these runs.

## Data

The ten Stoc Mistake runs `PEBBLE_nullspace_stoc_mistake_m0.2_fb1000`, seeds 21051–21060. The freeze files are `prefbuf_190000.npz` and `reward_model_190000_{0,1,2}.pt`. Post-freeze archives are those with step ≥ 210000, the same cut as the replay. `sa_flat` is the state-action input. `r_flat` is a score. `r_seg1` and `r_seg2` are used only to decide which stored labels are flips and to write the corrected label on those pairs. They do not enter the saved forward pass except through that label change.

## Fitter

Every refit calls `nsd.flap.fit_preference_module` with `FOLD_STEPS_DEFAULT`, `FOLD_LR_DEFAULT`, and seed 0. Each refit copies a saved member, freezes the trunk, and retrains that member's last linear layer from the saved weights. The last layer is not reinitialized. The scored reward is the ensemble mean of the three members, the reduction in `tools/flap_replay.py` `rbar_rows`.

`nsd/flap.py`, `tools/flap_replay.py`, and `tools/flap_diag.py` stay unchanged. New code is `tools/flap_ceiling.py` and `tests/test_flap_ceiling.py`. CPU use is capped at four threads.

A flip is `tools/flap_diag.py` `true_flip_mask`: a finite, non-tied pair whose stored label, rounded to an integer, differs from the rational label. The rational label is 1 when `r_seg1 < r_seg2` and 0 when `r_seg2 < r_seg1`. Ties are not flips. Non-finite pairs are not flips.

Both refits train on the same pairs: stored labels that are exactly 0 or 1. They differ only where a trained pair is a flip. On each such pair the corrected label is the rational label. Every other trained pair keeps its stored label.

## Variants

A. **r-hat.** The saved ensemble. No refit.

B. **stored-label refit.** Refit on the stored hard labels. This is the control for the refit procedure.

C. **corrected-label refit.** Replace each trained flip with its rational label, keep every other stored hard label, and refit with the same fitter.

## Metric

The Q1 segment Spearman in `results/flap_replay/PLAN.md`. For each run and each post-freeze archive, Spearman of true segment return against the variant's predicted segment return. A segment is a non-overlapping window of 50 rows inside one episode (`episode_starts`, `episode_lengths`). A shorter tail is dropped. A segment return is the sum of per-step scores. True scores are `r_flat`. Predicted scores are the ensemble-mean reward. Spearman is `scipy.stats.spearmanr` on the finite pairs. An archive Spearman is null when fewer than 3 finite segments exist or either side has zero variance.

A run mean is the unweighted mean of that run's finite archive Spearmans. The reported mean is the unweighted mean of the ten run means. A seed with no finite run mean for A, B, or C is a gap. The reading is not applied when any of the ten seeds is a gap.

## Wiring check

Before the reading is applied, each r-hat archive Spearman is compared with `spearman.rhat` in `results/flap_replay/runs/stoc_mistake_seed{seed}.json` at the same archive step. If any absolute difference exceeds 1e-5, or a committed archive step is missing, the run stops and no reading is written.

## Reading rule

C clears r-hat only when the reported mean of C is strictly greater than the reported mean of A. If it is not, the answer is no. Correcting every flipped label does not make the reward track true return better than r-hat, and no flip-correction method can improve Q1 on these runs.

B does not enter that yes/no. If C clears r-hat and the reported mean of C is also strictly greater than the reported mean of B, the reading is a correction effect. If C clears r-hat and is not strictly greater than B, the reading is a refit effect: the extra last-layer steps moved the score, and changing the flipped labels did not add a further gain.

If any seed has a flip, under `true_flip_mask`, that is not among the trained hard labels, that seed is a gap. The claim is about correcting every flipped label, and a soft or non-hard flip would have been left unchanged.

The comparison is exploratory. It does not reopen P5 and it is not a phase-3 eligibility rule.

## Stored beside the reading, not inside it

Episode Spearman uses the same archives, the same Spearman rule, and the same two-level mean, with episode return in place of segment return. It is reported and it does not change the answer.

Each seed also stores the number of trained pairs and the number of those pairs whose label changed.
