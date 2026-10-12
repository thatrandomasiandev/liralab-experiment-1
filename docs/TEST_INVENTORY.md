# Test inventory — nsd public API

**Before foundation-2:** 31 pytest tests (HANDOFF_2026-09-28).  
**After foundation-2:** see counts at bottom (regenerate with `python3 -m pytest --co -q`).

Categories: **R** reference · **D** differential · **P** property · **F** can-it-fire/fail · **G** golden.

| Symbol / function | Module | R | D | P | F | G | Tests |
|-------------------|--------|---|---|---|---|---|-------|
| `sigmoid` | `nsd.bt` | | ✓ | | | | `test_teacher_differential::test_sigmoid_matches` |
| `fit_bt_exact` | `nsd.bt` | ✓ | | | | | `test_fit_bt_exact::*`; `test_nsd_foundation::test_fit_bt_exact_vs_sklearn_twenty_problems` |
| `fit_bt_mle_truncated_legacy` | `nsd.bt` | | | | | ✓ | `test_legacy_fit_differs_from_exact_on_planted`; `test_golden_legacy_baselines_exist` |
| `laplace_posterior_cov` | `nsd.bt` | | | ✓ | | | covered indirectly via `kappa_calibrated` |
| `label_bt` / `label_mistake` / `label_equal` | `nsd.bt` | | | | ✓ | | `test_teacher_acc::*` |
| `expected_bt_accuracy` | `nsd.bt` | | | ✓ | | | `test_matched_teacher_accuracy_converges` |
| `bisect_beta_for_target_acc` | `nsd.bt` | | ✓ | ✓ | | | `test_teacher_differential`; `test_matched_teacher_accuracy_converges` |
| `label_bt_matched` | `nsd.bt` | | | ✓ | | | `test_matched_teacher_accuracy_converges`; `test_teacher_acc::test_bt_matched_tracks_target` |
| `fisher_matrix` | `nsd.kappa` | | ✓ | ✓ | | | `test_kappa_family_differential_fifty`; `test_member_independence_fisher`; `test_nullspace_secondary::*` |
| `unchecked_operator` | `nsd.kappa` | | ✓ | ✓ | | | differential + `test_u_eigenvalues_in_unit_interval` |
| `kappa_rho_from_fu` / `kappa_ratio` | `nsd.kappa` | | ✓ | ✓ | ✓ | | differential; scale invariance; fire tests |
| `rho_from_fu` | `nsd.kappa` | | | ✓ | | | `test_rho_from_fu` |
| `kappa_abs` | `nsd.kappa` | | ✓ | ✓ | ✓ | | scale; planted fire; amendment5 |
| `kappa_gated` | `nsd.kappa` | | ✓ | | ✓ | | silent/fire; amendment5 |
| `kappa_calibrated` | `nsd.kappa` | | | ✓ | | | `test_kappa_calibrated_range`; secondary |
| `tau_from_fisher` | `nsd.kappa` | | | ✓ | | | `test_tau_from_fisher_positive`; secondary |
| `u_eigenbounds` | `nsd.kappa` | | | ✓ | | | `test_u_eigenvalues_in_unit_interval` |
| `bootstrap_ci` / `bootstrap_bca_ci` | `nsd.stats` | ✓ | | | | | `test_bootstrap_ci_contains_mean` |
| `wilson_interval` | `nsd.stats` | ✓ | | | | | `test_wilson_matches_closed_form` |
| `fisher_exact` | `nsd.stats` | ✓ | | | | | `test_fisher_exact_smoke` |
| `holm_correct` | `nsd.stats` | | | ✓ | | | `test_holm_monotonic` |
| `auroc` / `auroc_ci` | `nsd.stats` | | | | ✓ | | constant fail; planted fire; perfect separation |
| `record` / `record_toy` | `nsd.provenance` | | | | ✓ | | refuse missing per-seed; accept valid |
| `run_closed_loop_2d` | `nsd.toy.closed_loop` | | | | | ✓ | `test_closed_loop_2d_smoke_runs` |
| `run_hd` / `max_before_regret` | `nsd.toy.closed_loop` | | | | | ✓ | `test_hd_q10_smoke_and_max_before` |
| `run_configs_parallel` | `nsd.toy.runner` | | | | | | `test_parallel_serial_bit_identical` |
| `ToyConfig` / `write_per_seed_records` | `nsd.toy.runner` | | | | ✓ | | yaml load; provenance path |
| Walker smoke fixture | `tests/fixtures/walker_smoke` | | | | | ✓ | `test_golden_smoke_csv_hash` |
| C6 / pre-C6 baselines | `results/theory/...` | | | | | ✓ | `test_golden_c6_summary_exists`; `test_golden_legacy_baselines_exist` |
| Pass rules (mono / AUROC≥0.8) | prereg | | | | ✓ | | all-zero fail; constant AUROC fail; planted pass |
| Probe secondary helpers | `results/probe_*` | | | | | | `test_nullspace_*` (amendment5, per_member, secondary, toy) |
| RIME thresholds, β, warmup, KL stats, warm-start loss | `nsd.rime` | ✓ | | | ✓ | | `test_rime` (hand values; planted flips fire; clean buffer does not) |
| `rime=false` vs PEBBLE at 4d5ba58 | `tools/rime_false_differential.py` | | ✓ | | | | short CPU pair; `duration` is wall-clock and excluded |
| `last_layer_grad`, `assemble`, `flap_reward`, `zhu_reward`, `sandwich_reward`, `enslcb_reward` | `nsd.flap` | ✓ | ✓ | ✓ | | | `test_flap`: Newton step vs Section 1.4; explicit sum; `p=0`; R6; hypothesis penalty and PSD |
| `bernstein_width`, `b_max_of`, `precompute_bound` | `nsd.flap` | ✓ | | | | | hand `t(x)` at `α=0.05`; brute-force `B_max` over `p_i ≥ 10^{-3}`; omitted `bound` stays `normal_z` |
| `learn_reward` refresh | `BPref/train_PEBBLE.py` | | | | ✓ | | `refresh_flap` once, outside the epoch loop; smoke writes one `flap_update_metrics.csv` row per step, with `rebuild_s` |
| `assign_folds`, `em_flip_rate`, `kfold_flip_posterior` | `nsd.flap` | ✓ | | ✓ | | | fold coverage; EM vs empirical flip rate; generator state restored |
| `lambda_from_rule` | `nsd.flap` | ✓ | | | | | `trace_frac` on `diag(2, 0)` is `10⁻³`; zero trace uses the floor |
| `flap=false` vs parent `4802939` | `tools/flap_false_differential.py` | | ✓ | | | | short CPU pair; `duration` is wall-clock and excluded |
| `flap=true` Walker smoke | `tests/test_flap_smoke.py` | | | | | ✓ | writes one `flap_update_metrics.csv` row per step, including `rebuild_s`; `ε̂` stays in `[0, 0.49]` |
| `bernstein_root`, `b_max_scalar` | `nsd.toy.flap_toy` | ✓ | | ✓ | ✓ | | `test_flap_toy`: algebraic Bernstein root; Cauchy--Schwarz; `B_max` is a scalar; labels with `p_i<10^{-3}` drop cheap coverage |
| CPU overhead projection | `tools/flap_overhead.py` | | | | | | short `SHORT_OVERRIDES` pair; `results/flap_overhead/overhead.json` stores the ratio and `median_s * ratio`. Not a measured P100 time |

## Counts

| Category | Before (2026-09-28) | After (foundation-2) |
|----------|---------------------|----------------------|
| Collected pytest | **31** | **51** |
| Reference (sklearn×20, Wilson, bootstrap, Fisher exact) | ~3 | ≥5 (`test_fit_bt_exact_vs_sklearn_twenty_problems` + peers) |
| Differential (κ slow ref ≥50; teacher) | ~2 | ≥2 (`test_kappa_family_differential_fifty` = 50 cases) |
| Property (U eigenvalues, scales, teacher, members) | ~2 | ≥6 |
| Can-it-fire / fail (pass rules, gated, provenance) | ~3 | ≥8 |
| Golden (smoke fixture, baselines, C6, closed-loop smoke) | ~1 | ≥4 |
| Parallel identity | 1 | 1 |

```bash
python3 -m pytest --co -q | grep -c '::'   # → 294 on 2026-10-12, after the query-time bound and the Bernstein width
make check                                  # → CHECK OK
```
