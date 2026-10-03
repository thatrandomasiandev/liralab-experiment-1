# ATTACKS — theory package (C8)

| # | Attack | Answer |
|---|--------|--------|
| A8 / F5 | Cross-time / contrast should fix drift | **Q8 FAIL** under corrected metric too (C8 unchanged). |
| A15 / F5 | Pessimism (checked / LCB / z·SD) should fix drift | **Q9 FAIL** (C8 unchanged). |
| F6 / O41 | κ_gated AUROC 0.945 is a real detector | **Reject.** C8 root cause: AUROC without midranks + nan→0 ties. Midrank ≈0.53. |
| O36 / O42 | Soft-BT “drifts” in high-d toy | **Legacy regret was scale-confounded (C8 reversed).** Corrected: windowed soft-BT regret_fire drift_frac=0 in C4 cells. |
| O40 / O43 | No toy fix / only sharp teacher | **Withdrawn for ceiling.** C8: nuisance-zeroing + θ★ cut ≥50% (nuisance_cause). Q8/Q9 still not a closed-loop fix. |
| Sanity | Metric must reward knowing θ★ | **Now enforced** (`test_oracle_env_sanity`). |

## Hostile reviewer should reject

- Any C4–C7 **legacy** HD regret / soft-teacher-bottleneck number as paper evidence.  
- C6 κ_gated AUROC 0.945.  
- Method claims from Q8/Q9 (still FAIL).  
- Pre-C6 2d soft-BT drift (optimization artifact).

## C9 (appended 2026-09-29)

| # | Attack | Answer |
|---|--------|--------|
| O45 | C8 drift_frac=0 shows drift is absent | **Reject as evidence of absence.** 0.15 is 0.96·R_max. Secondary r̃>0.5 fires (0.57 at temp 0.2, d=32, β=0.5). |
| Prediction | Drift rises with concentration and is ~0 when diffuse | **Not what the linear toy shows.** Primary greedy stays under a stable 0.5 bar (0 eligible cells). β=1 stays low. |
| O40 | A fix halves regret where drift occurs | **Still FAIL.** Q8 and Q9 do not pass in ≥2 cells with primary drift ≥ 0.5. |
| Ceiling | Nuisance-zeroing is the cause (C8) | **Not where primary drift occurs.** The one such ceiling cell reads generic estimation; price 10×. |
| O41 | Within-teacher κ_abs detects drift | **FAIL** with a valid pre-update window. AUROC ≈ 0.5. |

Also reject: “the linear toy exhibits self-reinforcing drift once the policy concentrates,” and the same sentence for this MLP+Mistake entropy sweep.

## Gauge note (appended 2026-10-03)

Source: `results/theory/gauge.tex`. Squared-loss records: `results/theory/gauge_noise_records.npz`.

| # | Attack | Answer |
|---|--------|--------|
| Buffer | Pooling windows identifies \(\hat m\) whenever the within-window covariances differ | **Reject for the linear i.i.d. model.** The pooled Gram identifies \(\hat m\) if and only if some window has positive variance along \(\hat m\). \(\Sigma=\mathrm{diag}(1,0)\) and \(\mathrm{diag}(2,0)\) differ and still leave \(e_2\) unidentified. Mean gaps never enter a non-straddling pair. |
| Noise, exact kernel | Fitting flipped labels grows the component on an exact null | **Reject.** Gradient flow on that coordinate is \(\dot\alpha=-\pi_0\alpha\), independent of the labels and of \(\varepsilon\). |
| Noise, magnitude | Interpolation injects an \(\varepsilon\)-growing absolute coefficient on every reasonable fit | **Not as a general claim.** Proved for clamped ridgeless least squares on negated real margins (conditional variance \(4\varepsilon(1-\varepsilon)\lVert z\circ x\rVert^2/D^2\)). The forty-seed BT check with prior \(10^{-3}\) goes the other way: median \(\lvert b\rvert\) falls from 2.426 at \(\varepsilon=0\) to 0.662 at \(\varepsilon=0.2\). The ratio \(\lvert b/a\rvert\) rises. |
| Noise, null | Memorization is direction-neutral, so a unit-scale column matches the weak column | **Reject inside the proved model.** At \(\varepsilon=0.2\), \(\sigma=0.25\), \(\lambda=0\), \(n=128\), 40 seeds, the second-moment ratio is 13.089. Collapse at threshold 0.15 is 12/40 on the weak column and 0/40 on the unit column. Oracle regret is 0. The Walker reading of this ratio is **UNVERIFIED**. |
| Noise, sensitivity | A small numerical change cannot swap which seed collapses | **Answered only on an explicit design.** Flipping only the second point of \(x=(1,-1)\), \(z=(\sigma,\sigma)\) collapses for ridge below \(\lambda_\star=2\sigma/\alpha-2\sigma^2\) and not above. The Exp1/Phase 1 swap of 12348 and 20011 is not identified with that crossing. |
| Whack-a-mole | Neutralizing \(k<\dim K\) gauge directions removes kernel exposure | **The attack stands.** The sharp remainder is \(\rho\lVert P_{K\ominus N}\theta^\star\rVert\) plus the slack term. It is zero only if the leftover true-reward mass is zero. |
| \(\chi\) rename | \(\chi_\tau\) and \(\chi_{\mathrm{mag}}\) are Marx discrepancy, Rashomon capacity, or the Zhu width | **Split.** The gauge set is Marx–Calmon–Ustun’s level set with BT negative log-likelihood as the loss. Training-label discrepancy and capacity can sit at the bottom while \(\chi_\tau=1\). The support function of the Zhu ellipsoid equals the Zhu width. \(\chi\) itself is not that width. |

Also reject: “the common-mode lemma depends on \(\varepsilon\),” and “cross-window means identify \(\hat m\) when pairs never straddle windows.”
