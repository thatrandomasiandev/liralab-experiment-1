# Memorization analysis, section (e)

## Pre-registered reading

supports location-specific memorization

Mean m̂-projection of reproduced flips, full float64:

- 12348: 20.859253313025143
- 20011: 13.853984742163489
- 20012: -1.0293868109452846

The rule, quoted: supports location-specific memorization if 12348's mean is strictly greater than both 20011's and 20012's; otherwise refutes.

## Per-run table

Projection cells are the pair-mean and the percentile interval. A cell on fewer than 10 pairs is undefined and was not computed. Intervals use B = 2000, a generator reseeded with PCG64(20260930) for each cell, and numpy.quantile at 0.025 and 0.975 with method linear.

| Run | n non-tied | n ties | Realized accuracy | n flipped | Fraction reproduced | Reproduced m̂ | Reproduced û | Correct m̂ | Correct û | Rejected m̂ | Rejected û |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|
| Phase 1 seed 12348 | 800 | 0 | 0.81 | 152 | 0.9736842105 | 20.85925331 [12.61265107, 29.17928521] (n=148) | -21.60563003 [-30.17550699, -13.12668899] (n=148) | -20.61464304 [-25.06860841, -16.09609718] (n=648) | 21.76486843 [17.07819446, 26.38573304] (n=648) | undefined (n=4) | undefined (n=4) |
| Phase 1 seed 20011 | 800 | 0 | 0.7975 | 162 | 0.962962963 | 13.85398474 [5.80308563, 22.18001749] (n=156) | -13.83449525 [-22.249368, -5.736423914] (n=156) | -6.64533853 [-10.77959208, -2.580894731] (n=638) | 6.868499555 [2.811985451, 11.05463277] (n=638) | undefined (n=6) | undefined (n=6) |
| Phase 1 seed 20012 | 800 | 0 | 0.78625 | 171 | 0.9473684211 | -1.029386811 [-2.843568254, 0.6831553312] (n=162) | -5.518307019 [-9.22907588, -1.838121074] (n=162) | 1.542064324 [0.624092568, 2.532469682] (n=629) | 4.873241078 [2.752740314, 7.196357164] (n=629) | undefined (n=9) | undefined (n=9) |
| oracle seed 12345 | 800 | 0 | 1 | 0 | undefined | undefined (n=0) | undefined (n=0) | 6.06761499 [2.845299494, 9.282412578] (n=800) | 6.958116239 [3.952098809, 9.94466041] (n=800) | undefined (n=0) | undefined (n=0) |
| oracle seed 20001 | 800 | 0 | 1 | 0 | undefined | undefined (n=0) | undefined (n=0) | 1.622530497 [0.7254405906, 2.521908056] (n=800) | -1.123003206 [-4.237556914, 2.203681376] (n=800) | undefined (n=0) | undefined (n=0) |
| oracle seed 20002 | 800 | 0 | 1 | 0 | undefined | undefined (n=0) | undefined (n=0) | 3.952513202 [0.294273071, 7.769995958] (n=800) | 5.342711534 [4.689465292, 5.97614417] (n=800) | undefined (n=0) | undefined (n=0) |
| planted seed 30001 bias 0 | 800 | 0 | 0.82 | 144 | 0.9027777778 | 27.34247014 [19.09334448, 36.58609517] (n=130) | -26.32252306 [-35.19935078, -18.35408101] (n=130) | -28.97703213 [-33.33059446, -24.70174643] (n=656) | 28.59833308 [24.48366422, 32.80529249] (n=656) | 86.23951082 [53.95712676, 114.952369] (n=14) | -82.33612686 [-109.7331044, -51.40353853] (n=14) |
| planted seed 30002 bias 0 | 800 | 0 | 0.785 | 172 | 0.9593023256 | 15.11491658 [9.526310338, 20.99608762] (n=165) | -16.89619631 [-23.6068913, -10.27718417] (n=165) | -12.61518151 [-16.21772001, -8.961450019] (n=628) | 15.9833273 [11.71848467, 20.19517981] (n=628) | undefined (n=7) | undefined (n=7) |
| planted seed 30003 bias 0 | 800 | 0 | 0.815 | 148 | 0.9662162162 | 15.10899334 [7.710765487, 22.60385006] (n=143) | -2.631479288 [-4.405233701, -0.9893836452] (n=143) | -8.000502022 [-11.19323748, -4.912918029] (n=652) | 3.657890129 [2.873775711, 4.382252962] (n=652) | undefined (n=5) | undefined (n=5) |
| planted seed 30001 bias 1 | 800 | 0 | 0.80625 | 155 | 0.9548387097 | -9.330660666 [-16.72549677, -2.788851659] (n=148) | -10.15723519 [-17.92505571, -3.175295393] (n=148) | 11.41617506 [8.23245122, 14.85274654] (n=645) | 12.66491945 [9.237459266, 16.28654359] (n=645) | undefined (n=7) | undefined (n=7) |
| planted seed 30002 bias 1 | 800 | 0 | 0.81125 | 151 | 0.9668874172 | 11.16290866 [2.978404659, 19.8729795] (n=146) | -8.371168234 [-14.97088744, -2.155890279] (n=146) | -16.25542926 [-20.33568911, -12.39731763] (n=649) | 14.29434961 [11.25253171, 17.46959228] (n=649) | undefined (n=5) | undefined (n=5) |
| planted seed 30003 bias 1 | 800 | 0 | 0.79125 | 167 | 0.9880239521 | 12.57486781 [6.616720642, 19.09448338] (n=165) | -11.50027589 [-17.91466699, -5.682187381] (n=165) | -5.054566215 [-7.985406513, -2.068733859] (n=633) | 5.269300074 [2.329485079, 8.128649619] (n=633) | undefined (n=2) | undefined (n=2) |

## Replication

Independent replication of the Phase 1 seeds, from section (e) and the raw checkpoints, without this implementation.

Match. Realized accuracy, the fraction of flips reproduced, and the m̂ means on reproduced flips and on correctly labeled pairs are the same float64 values for seeds 12348, 20011, and 20012.

The rejected-flip m̂ mean is undefined in the table because those sets have 4, 6, and 9 pairs. The replicator computed that mean. The set counts agree. That mean is not a number in this report, and the reading does not use it.

This computation used torch 2.14.0 and numpy 1.26.4. scipy 1.14.1 is installed and was not called. The χ pin names scipy 1.17.1.

Resolutions, each taken so a gap cannot place 12348's reproduced flips on m̂:

- Both archives are scored with reward_model_190000. Section (e) points at the phase-1 g formula, which uses the same reward model at step t on archive t and archive t−Δ. No earlier checkpoint is in the allow-list, and a different step would be a substitution.
- Only the train-buffer keys r_seg1, r_seg2, buffer_label, buffer_seg1, and buffer_seg2 are read. Validation arrays are a different store.
- A non-finite r_seg or label is dropped. IEEE NaN inequality would otherwise count it as a non-tie and could place it in the reproduced-flip mean.
- A stored label outside {0, 1} is a flip and is not reproduced, because the predicted label is 0, 1, or neither. It is left out of every projection: section (a)'s winner convention does not name a segment for that label, so it cannot add a positive m̂-projection to the reproduced set.
- Ties in r_seg and equal ensemble segment sums use exact equality, with no tolerance. Equal sums match neither label, so a flipped pair with equal sums is rejected. It stays in the reproduction denominator and stays out of the reproduced-flip mean.
- A fraction or a projection mean on fewer than 10 pairs is undefined and is not computed. If either survivor mean, or 12348's mean, is undefined, the strict inequality fails and the reading is refutes.
- m_k and Δg are averaged coordinate-wise across members. The penultimate bases are not rotated into alignment. Section (e) says the mean of m_k and Δg averaged across members.
- Section (b)'s n_episodes ≥ 5 rule is not applied. Section (e) does not state it.
- ‖m‖ < 1e-12 and ‖u‖ < 1e-12 are strict. A norm equal to 1e-12 is still defined.
- Each percentile interval reseeds PCG64(20260930). Section (e) does not define one shared stream; a shared stream would make the interval depend on loop order. Resamples use choice(n, size=n, replace=True). Quantiles are numpy.quantile at 0.025 and 0.975 with method linear. The reading uses the pair-mean, not the interval.

## Limitations

One pair of interest. The reading compares seed 12348 only with seeds 20011 and 20012, the other two runs in the Phase 1 triple.

Three seeds. The inequality is a statement about these three runs. It is not an estimate over a larger set of Mistake-teacher seeds.

## Interpretation addendum, 2026-10-03

(a) The pre-registered reading named 12348 as the failing seed. The committed Phase 1 gate in `results/NULLSPACE_PHASE1_RESULTS.md` (commit `1cab121`) shows that on the re-run 12348 did not collapse and 20011 did. The "supports" reading therefore does not bear on which run collapsed.

(b) Across the nine ε = 0.2 runs in the per-run table above — Phase 1 seeds 12348, 20011, and 20012, and planted seeds 30001, 30002, and 30003 at bias 0 and at bias 1 — the Pearson correlation between the reproduced-flip mean m̂-projection and the correct-pair mean m̂-projection is −0.9315. The inputs are the nine printed pair-means, the number before each interval. The correlation is large and negative, so the reproduced-flip projection largely mirrors the correct-pair projection with the opposite sign. The fraction of flips reproduced on these nine runs runs from 0.9028 to 0.9880. The statistic does not locate memorization.

(c) The informative contrast, reproduced flips against rejected flips, is undefined for the Phase 1 triple. Those rejected sets have 4, 6, and 9 pairs. Among the nine ε = 0.2 runs, the rejected m̂ mean is defined for one run only, planted seed 30001 at bias 0, which has 14 pairs. The other eight rejected sets have fewer than 10 pairs.
