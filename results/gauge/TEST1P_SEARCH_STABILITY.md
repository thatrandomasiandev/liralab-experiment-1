# Test 1P Search Stability

Status: **REPORT-ONLY / POST-HOC**. This analysis does not change the locked Test 1P verdict, does not amend the pre-registration, and does not rerun the chi search. The locked Test 1P verdict remains **FAIL**.

## Question

The two implementations agree on every Test 1P clause but disagree on some single-run selected chi values. The practical question is whether the search is noisy in general or concentrated in a few runs, and why the selected primary-gauge chi_mag can be negative.

## Data And Blinding

Inputs were read from committed blobs only: `results/gauge/test1p_stage_a.json`, `results/gauge/test1p_stage_a_replica.json`, `results/gauge/test1p_stage_a_replica_sigma.json`, and `results/gauge/test1p_stage_b_scores.json`. The procedure references are `results/GAUGE_TEST1P_AMENDMENT6_2026-10-03.md`, `nsd/stage_a.py`, and `nsd/gauge.py`. No S1/S2, H1/H2, Plan B outcome file, or run directory was opened.

The analysis covers `42` Test 1P runs, including `10` primary Mistake runs. The primary rank-stability section uses the committed E2 labels in `results/gauge/test1p_stage_b_scores.json`: `2` positives and `8` negatives, so one AUROC pair step is `1/(2 x 8) = 0.0625`.

## Headline

The disagreement is concentrated rather than uniformly noisy. For chi_tau, `27` of `42` implementation gaps are within one Stage A restart SD, and `36` of `42` are within two SD. For chi_mag, `41` of `42` are within one SD and `41` of `42` are within two SD; the largest gap is seed `21060` at `4.61357`. Among the ten primary Mistake runs, the largest chi_mag gap is seed `21060` at `4.61357`. These numbers come from the selected `chi_tau`/`chi_mag` fields and the Stage A primary 1x-epsilon restart records in `results/gauge/test1p_stage_a.json` and `results/gauge/test1p_stage_a_replica.json`.

| Objective | Runs | |gap| <= SD | |gap| <= 2 SD | Median |gap| | Median SD | Max |gap| | Max-gap seed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chi_tau | 42 | 27 | 36 | 0.00789474 | 0.0133275 | 0.0368421 | 21064 |
| chi_mag | 42 | 41 | 41 | 0.146322 | 1.65451 | 4.61357 | 21060 (primary) |

![Scatter of implementation gap against restart spread](../figures/test1p_search_gap_vs_restart_sd.png)

Caption: absolute implementation gaps are plotted against the Stage A restart SD for the same objective at the primary gauge, 1x epsilon. The dashed line is equality. chi_tau mostly lies within the within-implementation spread; chi_mag has a small set of high-gap runs, including the primary Mistake outlier.

## Negative chi_mag

Selected negative primary-gauge chi_mag values:

| Implementation | Experiment | Seed | Selected chi_mag | Selected restart | Selected ray alpha |
| --- | --- | --- | --- | --- | --- |
| Stage A | PEBBLE_nullspace_stoc_mistake_m0.2_fb1000 | 21060 | -0.0534371 | 0 | 0.208042 |

Mechanism: chi_mag is the selected restart's score-archive magnitude statistic, not a comparison against an always-included zero-displacement candidate. Amendment 6 says the final Adam point is repaired onto the ray from the unperturbed reference when infeasible:

```15:30:results/GAUGE_TEST1P_AMENDMENT6_2026-10-03.md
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
```

The implementation records only restarts. Infeasible final iterates are ray-repaired, `ray_alpha` is stored, and then the repaired restart's score is recorded:

```503:553:nsd/gauge.py
        with torch.no_grad():
            final_drop = baseline - _as_float(problem.log_likelihood(predict))
        if is_feasible(final_drop, eps_scale):
            ray_alpha = 1.0
        else:
            final_flat = flat_parameters(module).clone()
            delta = final_flat - reference_flat

            def place(alpha: float) -> None:
                if float(alpha) == 0.0:
                    set_flat_parameters(module, reference_flat)
                    return
                set_flat_parameters(module, reference_flat + float(alpha) * delta)

            def drop_at(alpha: float) -> float:
                place(alpha)
                with torch.no_grad():
                    value = baseline - _as_float(problem.log_likelihood(predict))
                if not math.isfinite(value):
                    return float("inf")
                return value

            ray_alpha = largest_feasible_ray_alpha(drop_at, eps_scale)
            place(ray_alpha)
        with torch.no_grad():
            drop = baseline - _as_float(problem.log_likelihood(predict))
            v_fit_np = problem.episode_vector(predict, problem.fit).detach().double().cpu().numpy()
            v_score_np = problem.episode_vector(predict, problem.score).detach().double().cpu().numpy()
        fit_sigma = population_std(v_fit_np)
        score_sigma = population_std(v_score_np)
        fit_tau = kendall_tau_b(v_fit_np, v_ref_fit.detach().double().cpu().numpy())
        score_tau = kendall_tau_b(v_score_np, v_ref_score)
        ref_fit_np = v_ref_fit.detach().double().cpu().numpy()
        if population_std(v_fit_np) < PEARSON_STD_FLOOR or population_std(ref_fit_np) < PEARSON_STD_FLOOR:
            fit_pearson = 0.0
        else:
            fit_pearson = float(np.corrcoef(v_fit_np, ref_fit_np)[0, 1])
        records.append(
            {
                "restart": restart,
                "objective": objective,
                "likelihood_drop": drop,
                "feasible": is_feasible(drop, eps_scale),
                "ray_alpha": ray_alpha,
                "fit_kendall": fit_tau,
                "fit_pearson": fit_pearson,
                "fit_sigma": fit_sigma,
                "score_kendall": score_tau,
                "score_sigma": score_sigma,
                "score_chi_tau": chi_from_tau(score_tau),
                "score_chi_mag": chi_from_sigma(score_sigma, sigma_ref_score),
```

Selection is over feasible restarts. For magnitude it chooses the feasible restart with highest fit-archive sigma, and the reported chi is that winner's score-archive chi_mag:

```163:169:nsd/gauge.py
def select_mag(rows: list[dict]) -> dict | None:
    """Quote: highest σ(v(θ)) on the fit archive. Tie-break: lower restart index."""
    eligible = [row for row in rows if row["feasible"] and math.isfinite(row["fit_sigma"])]
    if not eligible:
        return None
    eligible.sort(key=lambda row: (-row["fit_sigma"], row["restart"]))
    return eligible[0]
```

```561:573:nsd/gauge.py
def chosen_chi(records: list[dict], objective: str) -> tuple[dict | None, float | None]:
    """Quote: the reported χ is the score-archive statistic of the one selected restart.
    Do not pick the restart by the score archive.
    """
    if objective == "tau":
        winner = select_tau(records)
        if winner is None:
            return None, None
        return winner, winner["score_chi_tau"]
    winner = select_mag(records)
    if winner is None:
        return None, None
    return winner, winner["score_chi_mag"]
```

Stage A then copies the selected primary 1x-epsilon chi into the run-level field:

```362:407:nsd/stage_a.py
    def _consume(family: str, objective: str, multiple: float, width: int | None, rows: list[dict], elapsed: float):
        winner, chi = chosen_chi(rows, objective)
        n_feas = sum(1 for row in rows if row["feasible"])
        for row in rows:
            record["restarts"].append(
                {
                    "family": family,
                    "objective": objective,
                    "eps_multiple": multiple,
                    "width": width,
                    "restart": row["restart"],
                    "likelihood_drop": row["likelihood_drop"],
                    "feasible": row["feasible"],
                    "ray_alpha": row["ray_alpha"],
                    "selected": winner is not None and row["restart"] == winner["restart"],
                    "score_chi_tau": row["score_chi_tau"],
                    "score_chi_mag": row["score_chi_mag"],
                }
            )
        key = _cell_key(multiple)
        bucket = record["curves"][family]
        if width is not None:
            bucket = bucket.setdefault(str(width), {})
        bucket.setdefault(objective, {})[key] = chi
        record["feasibility_counts"].setdefault(family, {}).setdefault(objective, {})[key] = {
            "feasible": n_feas,
            "restarts": len(rows),
        }
        per = elapsed / max(len(rows), 1)
        if family == "primary":
            record["timing_s"]["primary_restart"].extend([per] * len(rows))
        else:
            record["timing_s"]["secondary_restart"].extend([per] * len(rows))
        if family == "primary" and multiple == 1.0:
            score_values = [
                row["score_chi_tau"] if objective == "tau" else row["score_chi_mag"]
                for row in rows
                if row["feasible"] and row["score_chi_tau" if objective == "tau" else "score_chi_mag"] is not None
            ]
            record["restart_sd"]["chi_tau" if objective == "tau" else "chi_mag"] = sample_std(
                [float(value) for value in score_values]
            )
            if objective == "tau":
                record["chi_tau"] = chi
            else:
                record["chi_mag"] = chi
```

Therefore a negative selected chi_mag occurs when every eligible selected candidate that wins on fit-archive sigma has a score-archive population standard deviation below the unperturbed reference. The unperturbed reference has alpha = 0 and chi_mag = 0, but it is the feasible endpoint for repair, not a separate candidate in the restart list. This is not a bug in the locked rule.

For future protocols: if the intended estimand is nonnegative magnitude expansion relative to the reference, pre-register the unperturbed reference as an explicit candidate before opening outcomes. That is a future-design note only; it is not a change to this locked analysis.

## Rank Stability: REPORT-ONLY / POST-HOC

For the ten primary Mistake runs, the table recomputes AUROC against the committed E2 labels using Stage A restart minima, medians, and maxima, plus the locked selection for both implementations. None of these alternatives is a verdict, and none changes the locked selection rule or the Test 1P FAIL. With `2` E2 events and `8` non-events, AUROC moves in steps of `0.0625`.

| Implementation | Objective | Selection | AUROC | Exact p | n_ge/n_assign |
| --- | --- | --- | --- | --- | --- |
| Stage A | chi_tau | restart_min | 0.4375 | 0.644444 | 29/45 |
| Stage A | chi_tau | restart_median | 0.375 | 0.711111 | 32/45 |
| Stage A | chi_tau | restart_max | 0.46875 | 0.577778 | 26/45 |
| Stage A | chi_mag | restart_min | 0.6875 | 0.266667 | 12/45 |
| Stage A | chi_mag | restart_median | 0.6875 | 0.266667 | 12/45 |
| Stage A | chi_mag | restart_max | 0.75 | 0.2 | 9/45 |
| Stage A | chi_tau | locked_selection | 0.25 | 0.866667 | 39/45 |
| Stage A | chi_mag | locked_selection | 0.75 | 0.2 | 9/45 |
| replica | chi_tau | locked_selection | 0.3125 | 0.8 | 36/45 |
| replica | chi_mag | locked_selection | 0.9375 | 0.0444444 | 2/45 |

## Limitation

This is a post-hoc stability audit of a locked failed test, not a new test. It uses only committed Stage A, replica, replica-sigma, and Stage B label files, so it cannot diagnose optimizer trajectories beyond stored restart summaries. The AUROC variants are descriptive and coarse because the primary pool has two E2 events; one positive-negative pair changes AUROC by 0.0625. The result supports an implementation-stability interpretation, not a revised scientific verdict.

## Appendix: Full Per-Run Table

All rows use the primary gauge at 1x epsilon. Restart SD/min/median/max are computed from Stage A feasible restart score fields. `Mag ray n` counts Stage A chi_mag restarts with stored `ray_alpha < 1`; the alpha column lists those stored scales.

| Experiment | Seed | Pool | Primary Mistake | Stage chi_tau | Replica chi_tau | Gap chi_tau | Stage tau SD | Tau min/median/max | Stage chi_mag | Replica chi_mag | Gap chi_mag | Stage mag SD | Mag min/median/max | Mag ray n | Mag ray alpha values |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PEBBLE_nullspace_oracle_m0.0 | 12345 | control | no | 0.231579 | 0.257895 | -0.0263158 | 0.0274204 | 0.189474/0.226316/0.263158 | 19.2749 | 19.015 | 0.259908 | 0.910411 | 16.7377/17.7971/19.2749 | 8 | 0.159916, 0.141657, 0.170173, 0.156146, 0.157844, 0.145594, 0.156571, 0.153541 |
| PEBBLE_nullspace_oracle_m0.0 | 20001 | control | no | 0.389474 | 0.389474 | 0 | 0.0167473 | 0.357895/0.378947/0.4 | 10.445 | 10.8051 | -0.360088 | 0.890477 | 8.61213/9.50886/10.6829 | 8 | 0.113818, 0.120026, 0.12571, 0.104243, 0.102973, 0.0992331, 0.107978, 0.131715 |
| PEBBLE_nullspace_oracle_m0.0 | 20002 | control | no | 0.205263 | 0.184211 | 0.0210526 | 0.0128729 | 0.173684/0.194737/0.205263 | 10.0708 | 10.1926 | -0.121839 | 0.362523 | 9.33564/9.8699/10.4753 | 8 | 0.147987, 0.138959, 0.143779, 0.137827, 0.139554, 0.150023, 0.131049, 0.130133 |
| PEBBLE_nullspace_phase1_m0.2 | 12348 | secondary | no | 0.0736842 | 0.0736842 | 0 | 0.00922394 | 0.0473684/0.0578947/0.0736842 | 20.9027 | 20.9355 | -0.0327538 | 2.35388 | 15.8847/17.9826/22.1222 | 8 | 0.271887, 0.231623, 0.2395, 0.263385, 0.240292, 0.236416, 0.24022, 0.260108 |
| PEBBLE_nullspace_phase1_m0.2 | 20011 | secondary | no | 0.0421053 | 0.0421053 | 0 | 0.00832178 | 0.0368421/0.0473684/0.0578947 | 36.4715 | 36.1564 | 0.315121 | 4.80306 | 27.2898/31.9189/39.5537 | 8 | 0.238635, 0.184802, 0.225349, 0.249779, 0.234568, 0.19793, 0.191615, 0.189208 |
| PEBBLE_nullspace_phase1_m0.2 | 20012 | secondary | no | 0.184211 | 0.184211 | 0 | 0.033752 | 0.0842105/0.1/0.184211 | 3.28316 | 3.30182 | -0.0186521 | 0.28341 | 2.64068/3.16488/3.65487 | 8 | 0.118208, 0.0827178, 0.115412, 0.110749, 0.111003, 0.104763, 0.12196, 0.120717 |
| PEBBLE_nullspace_planted_m0.2_bias0 | 30001 | control | no | 0.0947368 | 0.0947368 | 0 | 0.0369427 | 0/0.0842105/0.105263 | 18.9475 | 18.7845 | 0.162986 | 3.05125 | 10.5873/12.5359/18.9475 | 8 | 0.207556, 0.186665, 0.204738, 0.221482, 0.184711, 0.183517, 0.236836, 0.180268 |
| PEBBLE_nullspace_planted_m0.2_bias0 | 30002 | control | no | 0.252632 | 0.247368 | 0.00526316 | 0.0243637 | 0.168421/0.197368/0.252632 | 18.4004 | 18.2257 | 0.174773 | 1.47579 | 13.6193/16.6311/18.4004 | 8 | 0.115704, 0.116478, 0.119452, 0.127624, 0.125992, 0.108479, 0.10592, 0.121507 |
| PEBBLE_nullspace_planted_m0.2_bias0 | 30003 | control | no | 0.105263 | 0.121053 | -0.0157895 | 0.0175689 | 0.0789474/0.0947368/0.121053 | 0.137286 | 0.132678 | 0.00460747 | 0.0685583 | 0.0352995/0.14733/0.23077 | 8 | 0.0382615, 0.0387334, 0.0247221, 0.0252691, 0.0338718, 0.0263182, 0.0278805, 0.0257111 |
| PEBBLE_nullspace_planted_m0.2_bias1 | 30001 | control | no | 0.194737 | 0.194737 | 0 | 0.015852 | 0.157895/0.186842/0.205263 | 23.4939 | 23.3366 | 0.15727 | 3.31407 | 15.2687/16.5076/23.4939 | 8 | 0.132273, 0.131166, 0.135804, 0.131309, 0.128076, 0.149597, 0.148032, 0.133592 |
| PEBBLE_nullspace_planted_m0.2_bias1 | 30002 | control | no | 0.136842 | 0.163158 | -0.0263158 | 0.0168209 | 0.136842/0.157895/0.194737 | 20.4125 | 19.9471 | 0.465432 | 2.08735 | 13.6847/15.2487/20.4125 | 8 | 0.243015, 0.190401, 0.191149, 0.216124, 0.178665, 0.19714, 0.196572, 0.197238 |
| PEBBLE_nullspace_planted_m0.2_bias1 | 30003 | control | no | 0.263158 | 0.284211 | -0.0210526 | 0.0223186 | 0.210526/0.25/0.284211 | 29.0093 | 29.0268 | -0.0174899 | 9.69688 | 8.44218/9.70563/29.1646 | 8 | 0.205702, 0.200737, 0.195401, 0.182764, 0.189895, 0.178008, 0.205391, 0.198764 |
| PEBBLE_nullspace_stoc_beta0.25_fb1000 | 21071 | report-only | no | 0.0842105 | 0.0842105 | 0 | 0.0120799 | 0.0526316/0.0710526/0.0842105 | 27.9334 | 27.9718 | -0.0383862 | 1.82483 | 21.8679/24.4854/27.9334 | 8 | 0.144685, 0.17455, 0.154754, 0.151185, 0.14871, 0.139146, 0.162174, 0.142389 |
| PEBBLE_nullspace_stoc_beta0.25_fb1000 | 21072 | report-only | no | 0.0894737 | 0.105263 | -0.0157895 | 0.0150023 | 0.0789474/0.105263/0.121053 | 15.6505 | 15.9201 | -0.269571 | 1.86223 | 10.6685/13.1076/15.6505 | 8 | 0.215848, 0.178245, 0.162785, 0.206326, 0.164066, 0.203445, 0.219372, 0.175391 |
| PEBBLE_nullspace_stoc_beta0.25_fb1000 | 21073 | report-only | no | 0.147368 | 0.136842 | 0.0105263 | 0.00933058 | 0.121053/0.136842/0.147368 | 16.0537 | 16.4511 | -0.397478 | 1.12804 | 12.4912/13.7568/16.0537 | 8 | 0.146465, 0.127018, 0.142382, 0.117889, 0.124872, 0.127983, 0.122128, 0.137044 |
| PEBBLE_nullspace_stoc_beta0.25_fb1000 | 21074 | report-only | no | 0.0526316 | 0.0631579 | -0.0105263 | 0.00992154 | 0.0526316/0.0684211/0.0842105 | 36.2428 | 36.3172 | -0.074463 | 2.15197 | 29.4995/30.9483/36.2428 | 8 | 0.214279, 0.184029, 0.204154, 0.17764, 0.192472, 0.186715, 0.214501, 0.199073 |
| PEBBLE_nullspace_stoc_beta0.25_fb1000 | 21075 | report-only | no | 0.0947368 | 0.0736842 | 0.0210526 | 0.0172134 | 0.0684211/0.0789474/0.121053 | 11.0294 | 11.1789 | -0.149505 | 0.940401 | 8.54983/10.2906/11.0294 | 8 | 0.210612, 0.208663, 0.208024, 0.196839, 0.209803, 0.178384, 0.191471, 0.211609 |
| PEBBLE_nullspace_stoc_beta0.25_fb1000 | 21076 | report-only | no | 0.178947 | 0.189474 | -0.0105263 | 0.0188589 | 0.136842/0.178947/0.2 | 10.2429 | 10.2032 | 0.0396981 | 0.835007 | 7.91361/9.46451/10.2429 | 8 | 0.161528, 0.15706, 0.154739, 0.147809, 0.151822, 0.16515, 0.152641, 0.163027 |
| PEBBLE_nullspace_stoc_beta0.25_fb1000 | 21077 | report-only | no | 0.136842 | 0.163158 | -0.0263158 | 0.00767231 | 0.136842/0.139474/0.157895 | 3.08187 | 3.08604 | -0.00416819 | 0.358601 | 2.08809/2.34968/3.08187 | 8 | 0.0468842, 0.0581323, 0.0433947, 0.044349, 0.0586531, 0.0454652, 0.0604011, 0.0535352 |
| PEBBLE_nullspace_stoc_beta0.25_fb1000 | 21078 | report-only | no | 0.173684 | 0.194737 | -0.0210526 | 0.00886852 | 0.168421/0.181579/0.194737 | 15.8854 | 16.5149 | -0.629464 | 2.23219 | 8.73643/11.7708/15.8854 | 8 | 0.25452, 0.165643, 0.216195, 0.235738, 0.201509, 0.220905, 0.199285, 0.182751 |
| PEBBLE_nullspace_stoc_beta0.25_fb1000 | 21079 | report-only | no | 0.184211 | 0.184211 | 0 | 0.011915 | 0.147368/0.160526/0.184211 | 18.5752 | 18.5532 | 0.0219505 | 1.56294 | 14.2156/17.9385/19 | 8 | 0.12344, 0.121547, 0.124305, 0.122757, 0.119397, 0.108737, 0.106363, 0.124782 |
| PEBBLE_nullspace_stoc_beta0.25_fb1000 | 21080 | report-only | no | 0.136842 | 0.131579 | 0.00526316 | 0.0462054 | 0/0.131579/0.136842 | 10.059 | 10.0788 | -0.0197783 | 0.501963 | 8.50555/9.06662/10.059 | 8 | 0.184146, 0.196624, 0.175268, 0.152755, 0.168048, 0.169398, 0.179771, 0.198628 |
| PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000 | 21061 | report-only | no | 0.126316 | 0.126316 | 0 | 0.0172851 | 0.110526/0.128947/0.163158 | 15.4902 | 15.1715 | 0.318672 | 1.36647 | 11.3103/12.7608/15.4902 | 8 | 0.132493, 0.114931, 0.119318, 0.146849, 0.120117, 0.104023, 0.125654, 0.116762 |
| PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000 | 21062 | report-only | no | 0.131579 | 0.147368 | -0.0157895 | 0.0106895 | 0.131579/0.144737/0.168421 | 19.178 | 19.062 | 0.115943 | 2.30309 | 11.8515/13.5785/19.178 | 8 | 0.0747777, 0.0705126, 0.0633768, 0.0756112, 0.105172, 0.0759651, 0.0629033, 0.0747874 |
| PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000 | 21063 | report-only | no | 0.121053 | 0.126316 | -0.00526316 | 0.00767231 | 0.1/0.118421/0.121053 | 19.8708 | 19.8093 | 0.0615444 | 2.09369 | 13.4429/17.6011/19.8708 | 8 | 0.243974, 0.154031, 0.223202, 0.22854, 0.191824, 0.220599, 0.194762, 0.206939 |
| PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000 | 21064 | report-only | no | 0.168421 | 0.205263 | -0.0368421 | 0.017737 | 0.147368/0.171053/0.205263 | 21.8786 | 22.8669 | -0.988258 | 2.591 | 13.9533/15.5189/21.8786 | 8 | 0.198489, 0.136016, 0.13697, 0.165805, 0.148606, 0.168348, 0.133552, 0.143023 |
| PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000 | 21065 | report-only | no | 0.142105 | 0.142105 | 0 | 0.0127182 | 0.110526/0.126316/0.142105 | 10.4328 | 10.4268 | 0.00598508 | 0.555678 | 9.01892/9.58542/10.4927 | 8 | 0.162803, 0.157761, 0.155379, 0.142041, 0.162392, 0.144327, 0.15107, 0.166351 |
| PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000 | 21066 | report-only | no | 0.126316 | 0.131579 | -0.00526316 | 0.0122426 | 0.0947368/0.126316/0.131579 | 20.9459 | 21.2391 | -0.293151 | 1.5242 | 16.1234/19.8729/20.9459 | 8 | 0.241196, 0.237958, 0.253598, 0.242997, 0.245324, 0.192736, 0.237136, 0.223633 |
| PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000 | 21067 | report-only | no | 0.1 | 0.110526 | -0.0105263 | 0.00740993 | 0.0947368/0.102632/0.115789 | 19.8991 | 19.7371 | 0.16207 | 0.92343 | 17.6014/19.1781/19.917 | 8 | 0.166876, 0.161087, 0.144007, 0.146715, 0.160473, 0.165303, 0.157679, 0.158937 |
| PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000 | 21068 | report-only | no | 0.1 | 0.0842105 | 0.0157895 | 0.0163437 | 0.0526316/0.0789474/0.1 | 23.9861 | 23.936 | 0.0501674 | 2.68578 | 16.8525/21.1883/24.0124 | 8 | 0.249137, 0.21376, 0.237353, 0.23719, 0.242855, 0.23108, 0.205388, 0.257663 |
| PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000 | 21069 | report-only | no | 0.110526 | 0.115789 | -0.00526316 | 0.00864253 | 0.1/0.115789/0.126316 | 19.4106 | 19.4975 | -0.0869255 | 2.24297 | 12.4129/17.2692/19.6861 | 8 | 0.157893, 0.132445, 0.138159, 0.139016, 0.16683, 0.144293, 0.10812, 0.151161 |
| PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000 | 21070 | report-only | no | 0.0684211 | 0.105263 | -0.0368421 | 0.0128729 | 0.0684211/0.0973684/0.105263 | 20.2664 | 20.4321 | -0.165783 | 1.36805 | 17.1631/18.8132/20.9586 | 8 | 0.170678, 0.171127, 0.160972, 0.159251, 0.147513, 0.172771, 0.163118, 0.156061 |
| PEBBLE_nullspace_stoc_mistake_m0.2_fb1000 | 21051 | primary | yes | 0.152632 | 0.126316 | 0.0263158 | 0.0158987 | 0.121053/0.139474/0.168421 | 1.3244 | 1.32539 | -0.000990686 | 0.252879 | 0.537066/0.783781/1.3244 | 8 | 0.0799758, 0.0668971, 0.0912951, 0.0833468, 0.0543738, 0.0732083, 0.057932, 0.0641159 |
| PEBBLE_nullspace_stoc_mistake_m0.2_fb1000 | 21052 | primary | yes | 0.131579 | 0.131579 | 0 | 0.010873 | 0.121053/0.136842/0.157895 | 15.7319 | 15.9585 | -0.2266 | 0.764343 | 13.7587/14.8354/15.7812 | 8 | 0.190757, 0.176258, 0.184901, 0.171466, 0.183471, 0.198662, 0.184934, 0.181619 |
| PEBBLE_nullspace_stoc_mistake_m0.2_fb1000 | 21053 | primary | yes | 0.0947368 | 0.0894737 | 0.00526316 | 0.0169819 | 0.0631579/0.0947368/0.115789 | 19.5017 | 19.3303 | 0.171426 | 2.58296 | 13.2201/14.2854/19.5017 | 8 | 0.0881245, 0.0591143, 0.0562469, 0.0659165, 0.0839259, 0.0650225, 0.0603809, 0.0832526 |
| PEBBLE_nullspace_stoc_mistake_m0.2_fb1000 | 21054 | primary | yes | 0.126316 | 0.126316 | 0 | 0.0278145 | 0.0947368/0.126316/0.184211 | 14.6446 | 14.7877 | -0.143139 | 1.40254 | 11.1611/11.6372/14.6446 | 8 | 0.251552, 0.236688, 0.233439, 0.221858, 0.232139, 0.220782, 0.272459, 0.262774 |
| PEBBLE_nullspace_stoc_mistake_m0.2_fb1000 | 21055 | primary | yes | 0.1 | 0.110526 | -0.0105263 | 0.0137822 | 0.0947368/0.110526/0.131579 | 13.9453 | 14.8344 | -0.889106 | 3.06129 | 3.3937/7.43935/13.9453 | 8 | 0.218978, 0.209227, 0.224684, 0.168716, 0.109959, 0.189323, 0.186936, 0.311916 |
| PEBBLE_nullspace_stoc_mistake_m0.2_fb1000 | 21056 | primary | yes | 0.110526 | 0.142105 | -0.0315789 | 0.00886852 | 0.0894737/0.105263/0.110526 | 14.0904 | 14.4787 | -0.388266 | 1.74608 | 9.10267/11.0267/14.0904 | 8 | 0.229823, 0.220665, 0.21572, 0.237256, 0.203865, 0.176114, 0.203531, 0.25261 |
| PEBBLE_nullspace_stoc_mistake_m0.2_fb1000 | 21057 | primary | yes | 0.0684211 | 0.0684211 | 0 | 0.0125814 | 0.0473684/0.0578947/0.0842105 | 14.0257 | 13.962 | 0.0636883 | 2.15736 | 8.09404/11.495/14.0257 | 8 | 0.0748743, 0.0513364, 0.0760653, 0.0699362, 0.0577272, 0.0922489, 0.0469018, 0.0862426 |
| PEBBLE_nullspace_stoc_mistake_m0.2_fb1000 | 21058 | primary | yes | 0.115789 | 0.121053 | -0.00526316 | 0.0167473 | 0.0947368/0.115789/0.142105 | 1.91163 | 1.89929 | 0.0123388 | 0.174533 | 1.36197/1.54909/1.91163 | 8 | 0.070064, 0.0562601, 0.0597174, 0.0676434, 0.0574859, 0.058783, 0.063199, 0.0551778 |
| PEBBLE_nullspace_stoc_mistake_m0.2_fb1000 | 21059 | primary | yes | 0.105263 | 0.105263 | 0 | 0.00889636 | 0.0894737/0.105263/0.115789 | 3.60535 | 3.54237 | 0.0629827 | 4.19337 | 1.733/3.51692/12.0884 | 8 | 0.216736, 0.223809, 0.229098, 0.219201, 0.235773, 0.254855, 0.279768, 0.243357 |
| PEBBLE_nullspace_stoc_mistake_m0.2_fb1000 | 21060 | primary | yes | 0.0421053 | 0.0631579 | -0.0210526 | 0.006746 | 0.0421053/0.0578947/0.0631579 | -0.0534371 | 4.56013 | -4.61357 | 2.09838 | -0.43309/0.632045/4.83509 | 8 | 0.208042, 0.229319, 0.188335, 0.170927, 0.190347, 0.232015, 0.197987, 0.200467 |
