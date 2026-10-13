# FLAP replay diagnostic

Label: EXPLORATORY. Post hoc. This note does not change the P5 verdict, PLAN.md, or REPORT.md.

## What made FLAP fail

Across these Stoc Mistake runs the mean episode return is -4233.179246792409 for bernstein_cs and 257.85243972667786 for r-hat: the mean Bernstein width is 12.06243550395967 times the mean absolute r-hat, and the mean signed correction is -1.1719893307071296 per step against a mean signed r-hat of 0.2578524397266778.

The Q1 mean Spearman is 0.4586378677366733 for r-hat, -0.22662396389977432 for r-hat plus the correction, 0.2835642535265845 for r-hat minus the Bernstein width, 0.431751007193795 for r-hat minus z times sigma, and 0.03195087969299807 for the full bernstein_cs reward. The largest drop from r-hat is 0.6852618316364476 on rhat_plus_correction.

The pre-set flags that fire are the CS bound and the correction. Saturation, rank deficiency, and uninformative flip posteriors do not fire. The out-of-sample posteriors detect flips. Pooled AUROC is 0.7797157116256281 and the mean eps-hat is 0.38967288924606774 against the nominal mistake rate 0.2.

## 1. Saturation

q_i is the frozen member's in-sample Bradley-Terry probability of the stored label. That is the weight inside H. Mean training accuracy is 0.9793333333333333 (seed means 0.9708333333333332 to 0.9908333333333333). The mean fraction of pairs with q(1-q) below 1e-3 is 0.05820833333333333, and below 1e-2 it is 0.22745833333333332. The mean of the member-wise medians of q_i is 0.9542498172391614. The saturation flag is false.

## 2. Curvature

Last-layer dimension d averages 257.0 and the hard-label count n averages 800.0. The damping actually used, lambda from the trace-fraction rule, averages 1.2830528016127019. Before damping, the mean eigenvalue floor is 0.046038493857683466, the mean eigenvalue ceiling is 197910.27194006118, the mean fraction of eigenvalues below 1e-6 times the max is 0.008690012970168613, and the mean condition number is 88837267.24595408. After damping those four summaries are 1.3290912954704441, 197911.55499286274, 0.0, and 146767.48362280993. Mean B_max is 4.442878134735928. Undamped rank deficiency is false. Damped rank deficiency is false.

## 3. Flip posteriors

p_i and eps-hat come from the same five-fold refit the replay used. They are shared across the three members. A true flip is a finite, non-tied pair whose stored label differs from the rational label, which is 1 when r_seg2 is larger than r_seg1. Mean eps-hat is 0.38967288924606774 against the nominal rate 0.2. The pooled realized flip rate is 0.210875 on 8000 pairs, of which 1687 are flips. Pooled AUROC of p_i is 0.7797157116256281. The mean of the per-seed AUROCs is 0.7804853395377461. The mean of the per-seed p_i quantiles is q10 0.0001393878046709108, q50 0.14939667410066843, and q90 0.9969773798327676. The out-of-sample posteriors detect flips.

## 4. Term magnitudes

Each mean is the ensemble mean on post-freeze steps, step-weighted inside a run, then averaged across runs. Ratios use mean absolute r-hat as the denominator. Mean absolute r-hat is 0.2796731141720403 and mean signed r-hat is 0.2578524397266778. Mean absolute correction is 1.223205742271618 (ratio 4.474603160152116), and the mean signed correction is -1.1719893307071296. Mean Bernstein width is 3.3190423558119577 (ratio 12.06243550395967). Mean z times sigma is 0.668653686134461 (ratio 2.425428653729136). Mean Zhu penalty is 0.5555152423319587 (ratio 2.018684615610977). Mean archive H-inverse norm of g is 0.3387288062999748 (ratio 1.2309052534213272) and the buffer-state mean is 0.3600715719131567 (ratio 1.308412215671319). Archive over buffer is 0.9402171755448586. Mean within-archive standard deviation of segment sums is 2.693137209124759 for r-hat, 7.571825318233555 for the Bernstein width, 1.486719380704003 for z times sigma, 7.8335062328153215 for the correction, and 1.2799694800151507 for the Zhu penalty. A large width with a small segment standard deviation would shift the level and leave the ranking alone. The segment standard deviation says whether the term can reorder segments.

## 5. Term ablation

The Spearman is the replay's segment Spearman on each post-freeze archive, averaged inside the run and then across runs. r-hat is 0.4586378677366733. r-hat plus the correction is -0.22662396389977432. r-hat minus the Bernstein width is 0.2835642535265845. r-hat minus z times sigma is 0.431751007193795. Full bernstein_cs is 0.03195087969299807, normal_z is -0.17008538428365177, and zhu is 0.4345136632103951. Drops from r-hat are 0.6852618316364476, 0.17507361421008882, and 0.02688686054287831. Breaks at the pre-set drop are ["rhat_plus_correction", "rhat_minus_bernstein"]. The replay score check passed: true, with max absolute delta 1.227817847393453e-10.

## 6. Sensitivity

not evidence; cannot be confirmed on these runs.

The damping sweep multiplies the baseline lambda by 10, 100, and 1000 and rebuilds H, v, M, and B_max. The floor sweep replaces q(1-q) inside H_0 by its maximum with 0.01 or 0.05 and keeps the baseline lambda. Neither sweep is a new sample. The same ten runs are reused, so a change here cannot confirm a fix.

damp_x10: Bernstein-width ratio 6.65787868783468, correction ratio 3.426561559019728, z-sigma ratio 1.379485965466778, Zhu ratio 1.4783756258490794, archive over buffer H-inverse norm 0.9372395731011084, episode return of the rebuilt bernstein_cs -2433.830806920434. Spearman r-hat 0.4586378677366733, plus correction -0.2788941630885193, minus Bernstein width 0.33223304770654816, minus z sigma 0.45416702354389704, full bernstein_cs -0.08692036450227814.

damp_x100: Bernstein-width ratio 2.373941286847511, correction ratio 1.996857148373192, z-sigma ratio 0.5759169634549889, Zhu ratio 0.8222497739538444, archive over buffer H-inverse norm 0.9294925114818963, episode return of the rebuilt bernstein_cs -850.3916878021698. Spearman r-hat 0.4586378677366733, plus correction -0.30431515446971547, minus Bernstein width 0.39894795717473236, minus z sigma 0.4595400983756148, full bernstein_cs -0.2001430821442634.

damp_x1000: Bernstein-width ratio 0.767710995945519, correction ratio 0.5652625151733367, z-sigma ratio 0.24539953965103184, Zhu ratio 0.40801791845450575, archive over buffer H-inverse norm 0.9166850514807529, episode return of the rebuilt bernstein_cs -67.03658654416435. Spearman r-hat 0.4586378677366733, plus correction 0.4111478134238339, minus Bernstein width 0.44833095831848946, minus z sigma 0.46132840455252844, full bernstein_cs 0.3796110438190239.

floor_0.01: Bernstein-width ratio 10.547601775446594, correction ratio 3.199242904473279, z-sigma ratio 2.209753157547052, Zhu ratio 1.9457702254963387, archive over buffer H-inverse norm 0.9398422583188442, episode return of the rebuilt bernstein_cs -3453.962872291886. Spearman r-hat 0.4586378677366733, plus correction -0.12162596266226662, minus Bernstein width 0.2944175901099382, minus z sigma 0.4352320389502434, full bernstein_cs 0.11400671879199242.

floor_0.05: Bernstein-width ratio 6.179335460780022, correction ratio 1.5569211461812522, z-sigma ratio 1.4190987723475932, Zhu ratio 1.6027780687940048, archive over buffer H-inverse norm 0.9401455367624235, episode return of the rebuilt bernstein_cs -1786.9907372383386. Spearman r-hat 0.4586378677366733, plus correction 0.3386472265451658, minus Bernstein width 0.342203933774586, minus z sigma 0.44890557565984784, full bernstein_cs 0.2865417383858649.

## Ready

The diagnostic code, the replay-score check, and the six JSON files are the record of this pass. Import paths are nsd/flap.py and tools/flap_replay.py, unchanged.

## Not evidence yet

The sensitivity sweep is not evidence and cannot be confirmed on these runs. The P5 failure stands. The precompute hash differs on these refits; the score check against the committed replay is the match that matters for Q1.

## To claim a finding

A finding would need a pre-registered intervention on new runs, not another pass over these ten buffers. The smallest protocol is a fresh Stoc Mistake set that changes one switch, the damping multiplier or the scale of the correction, with two endpoints: the Q1 Spearman of r-hat plus the correction, and the episode return of bernstein_cs, at the paper seed count rather than these ten.
