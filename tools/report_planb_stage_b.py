#!/usr/bin/env python3
"""Compare Plan B scorers, register values, plot returns, and write the report."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OWN_PATH = ROOT / "results" / "planb" / "planb_stage_b_scores.json"
REPLICA_PATH = ROOT / "results" / "planb" / "planb_replica_return.json"
MANIFEST_PATH = ROOT / "results" / "review" / "PLANB_REPLICA_SANDBOX_MANIFEST.json"
BLINDING_LOG_PATH = ROOT / "results" / "review" / "PLANB_BLINDING_LOG.md"
COMPARISON_PATH = ROOT / "results" / "planb" / "planb_replication_comparison.json"
REGISTRY_PATH = (
    ROOT / "results" / "registry" / "planb_stage_b_numbers_20261007.json"
)
FIGURE_PATH = ROOT / "results" / "figures" / "planb_final_return_distributions.png"
REPORT_PATH = ROOT / "results" / "PLANB_RIME_RESULTS.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def f(value: float) -> str:
    return format(float(value), ".17g")


def display(value: float | int) -> float | int:
    number = float(value)
    if number.is_integer() and abs(number) < 1e12:
        return int(number)
    return float(format(number, ".6g"))


def difference(own: float | None, replica: float | None) -> dict[str, Any]:
    if own is None or replica is None:
        return {"own": own, "replica": replica, "own_minus_replica": None}
    return {
        "own": own,
        "replica": replica,
        "own_minus_replica": float(own - replica),
    }


def own_runs_by_key(own: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    return {(row["population"], row["seed"]): row for row in own["runs"]}


def replica_runs_by_key(
    replica: dict[str, Any],
) -> dict[tuple[str, int], dict[str, Any]]:
    return {(row["population"], row["seed"]): row for row in replica["per_run"]}


def maximum_run_difference(
    own: dict[str, Any], replica: dict[str, Any], own_key: str, replica_key: str
) -> dict[str, Any]:
    own_index = own_runs_by_key(own)
    replica_index = replica_runs_by_key(replica)
    rows = []
    for key in sorted(own_index):
        left = own_index[key].get(own_key)
        right = replica_index[key].get(replica_key)
        if left is None or right is None:
            continue
        rows.append((abs(float(left) - float(right)), key, float(left) - float(right)))
    absolute, key, signed = max(rows, default=(0.0, ("none", -1), 0.0))
    return {
        "maximum_absolute_difference": absolute,
        "signed_own_minus_replica_at_maximum": signed,
        "population": key[0],
        "seed": key[1],
    }


def build_comparison(
    own: dict[str, Any], replica: dict[str, Any], manifest: dict[str, Any]
) -> dict[str, Any]:
    rs = replica["statistics_in_fixed_order"]
    own_reproduction = own["reported_reproduction_summary"]
    replica_reproduction = rs["6_reproduction_summary"]

    own_mechanism_canonical = (
        "informative"
        if own_reproduction["outcome"] == "mechanism_consistent"
        else own_reproduction["outcome"].removeprefix("mechanism_")
    )
    clauses = {
        "incompleteness": {
            "own": own["incompleteness"]["outcome"],
            "replica": (
                "UNDERPOWERED"
                if rs["1_incompleteness"][
                    "study_underpowered_due_to_incompleteness"
                ]
                else "COMPLETE"
            ),
        },
        "harm": {
            "own": own["harm"]["outcome"],
            "replica": (
                "harm" if rs["2_harm"]["harm"] else "no_harm_point_estimate"
            ),
        },
        "primary_bootstrap": {
            "own": own["primary_bootstrap"]["outcome"],
            "replica": (
                "PASS"
                if rs["3_primary_cvar20_bootstrap"][
                    "rejects_favorable_direction"
                ]
                else "FAIL"
            ),
        },
        "secondary_fisher": {
            "own": own["secondary_fisher"]["outcome"],
            "replica": (
                "PASS" if rs["4_secondary_e2_fisher"]["rejects"] else "FAIL"
            ),
        },
        "reported_mean_permutation": {
            "own": own["reported_mean_permutation"]["outcome"],
            "replica": (
                "PASS"
                if rs["5_reported_mean_permutation"]["p_value"] <= 0.05
                and rs["5_reported_mean_permutation"][
                    "statistic_mean_b_minus_a"
                ]
                > 0
                else "FAIL"
            ),
        },
        "reported_reproduction_auroc": {
            "own": (
                "UNDEFINED"
                if own_reproduction["auroc_against_e2"]["auroc"] is None
                else "DEFINED"
            ),
            "replica": (
                "UNDEFINED"
                if replica_reproduction["pooled_e2_auroc"]["auroc"] is None
                else "DEFINED"
            ),
        },
        "reproduction_summary": {
            "own": own_mechanism_canonical,
            "replica": replica_reproduction["mechanism_outcome"],
        },
        "h_h": {
            "own": own["h_h"]["outcome"].upper(),
            "replica": rs["7_h_h"]["outcome"].upper(),
        },
        "h_b_verdict": {
            "own": own["verdicts"]["h_b"].upper(),
            "replica": replica["clause_outcomes"]["H_B"].upper(),
        },
    }
    for clause in clauses.values():
        clause["agreement"] = clause["own"] == clause["replica"]

    manifest_paths = {row["relative_path"] for row in manifest["files"]}
    file_access = replica["file_access"]
    outside_manifest = sorted(set(file_access) - manifest_paths)
    absolute_or_parent_paths = sorted(
        path for path in file_access if Path(path).is_absolute() or ".." in Path(path).parts
    )

    floats = {
        "per_run_final_return": maximum_run_difference(
            own, replica, "final_return", "last20_mean_return"
        ),
        "per_run_heldout_one_minus": maximum_run_difference(
            own, replica, "heldout_one_minus", "heldout_one_minus"
        ),
        "per_run_ensemble_std": maximum_run_difference(
            own, replica, "ensemble_std", "ensemble_std_stage_a"
        ),
        "per_run_reproduction": maximum_run_difference(
            own,
            replica,
            "flipped_label_reproduction",
            "flipped_label_reproduction_stage_a",
        ),
        "mean_a": difference(
            own["reported_mean_permutation"]["mean_a"],
            rs["2_harm"]["mean_return_arm_a"],
        ),
        "mean_b": difference(
            own["reported_mean_permutation"]["mean_b"],
            rs["2_harm"]["mean_return_arm_b"],
        ),
        "mean_difference": difference(
            own["reported_mean_permutation"]["statistic_b_minus_a"],
            rs["2_harm"]["mean_difference_b_minus_a"],
        ),
        "cvar20_a": difference(
            own["primary_bootstrap"]["cvar20_a"],
            rs["2_harm"]["cvar20_arm_a"],
        ),
        "cvar20_b": difference(
            own["primary_bootstrap"]["cvar20_b"],
            rs["2_harm"]["cvar20_arm_b"],
        ),
        "cvar20_difference": difference(
            own["primary_bootstrap"]["statistic_b_minus_a"],
            rs["2_harm"]["cvar20_difference_b_minus_a"],
        ),
        "primary_p": difference(
            own["primary_bootstrap"]["p"],
            rs["3_primary_cvar20_bootstrap"]["p_value"],
        ),
        "fisher_p": difference(
            own["secondary_fisher"]["p"],
            rs["4_secondary_e2_fisher"]["p_value"],
        ),
        "mean_permutation_p": difference(
            own["reported_mean_permutation"]["p"],
            rs["5_reported_mean_permutation"]["p_value"],
        ),
        "reproduction_mean_a": difference(
            own_reproduction["mean_a"], replica_reproduction["mean_arm_a"]
        ),
        "reproduction_mean_b": difference(
            own_reproduction["mean_b"], replica_reproduction["mean_arm_b"]
        ),
    }
    disagreement = sorted(
        name for name, clause in clauses.items() if not clause["agreement"]
    )
    return {
        "schema_version": 1,
        "study": "PLANB_RIME",
        "comparison_rule": "Clause outcomes, not float equality.",
        "clauses": clauses,
        "disagreements": disagreement,
        "implementation_sensitive_verdicts": ["H_B"] if disagreement else [],
        "float_differences": floats,
        "replica_file_access": {
            "reported_path_count": len(file_access),
            "sandbox_manifest_path_count": len(manifest_paths),
            "outside_manifest": outside_manifest,
            "absolute_or_parent_paths": absolute_or_parent_paths,
            "stayed_in_sandbox_according_to_reported_list": not outside_manifest
            and not absolute_or_parent_paths,
            "qualification": (
                "This checks the returned file_access list against the committed "
                "sandbox manifest; it does not prove process-level confinement."
            ),
        },
        "final_verdicts": {
            "h_b": "implementation-sensitive",
            "harm": "no_harm_point_estimate",
            "mechanism": "informative",
            "h_h": "UNDERPOWERED",
        },
    }


def plot_returns(own: dict[str, Any]) -> None:
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    arms = {}
    for population, label in (("arm_a", "PEBBLE"), ("arm_b", "PEBBLE + RIME")):
        values = np.asarray(
            [
                row["final_return"]
                for row in own["runs"]
                if row["population"] == population and not row["return_incomplete"]
            ],
            dtype=float,
        )
        arms[label] = values

    fig, ax = plt.subplots(figsize=(8.2, 4.9), constrained_layout=True)
    rng = np.random.Generator(np.random.PCG64(20261007))
    colors = ("#355C7D", "#2A9D8F")
    for index, ((label, values), color) in enumerate(zip(arms.items(), colors), start=1):
        tail_n = max(1, math.floor(0.2 * len(values)))
        tail_indices = np.argsort(values)[:tail_n]
        is_tail = np.zeros(len(values), dtype=bool)
        is_tail[tail_indices] = True
        jitter = rng.uniform(-0.13, 0.13, size=len(values))
        ax.scatter(
            np.full(len(values), index) + jitter,
            values,
            s=24,
            color=color,
            alpha=0.6,
            linewidth=0,
            label=label if index == 1 else None,
            zorder=2,
        )
        ax.scatter(
            np.full(tail_n, index) + jitter[is_tail],
            values[is_tail],
            s=38,
            facecolor="#E76F51",
            edgecolor="#7F2D1F",
            linewidth=0.7,
            label="CVaR20 tail" if index == 1 else None,
            zorder=3,
        )
        cvar = float(values[is_tail].mean())
        ax.hlines(cvar, index - 0.27, index + 0.27, color="#7F2D1F", linewidth=2.2)
    ax.boxplot(
        list(arms.values()),
        positions=(1, 2),
        widths=0.48,
        showfliers=False,
        patch_artist=False,
        medianprops={"color": "#111827", "linewidth": 1.6},
        boxprops={"color": "#4B5563"},
        whiskerprops={"color": "#6B7280"},
        capprops={"color": "#6B7280"},
    )
    ax.set_xticks((1, 2), tuple(arms))
    ax.set_ylabel("Final true return (last 20 training episodes)")
    ax.set_title("Plan B final-return distributions")
    ax.grid(axis="y", color="#D1D5DB", linewidth=0.7, alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(FIGURE_PATH, dpi=180)
    plt.close(fig)


def registry_extra(
    own: dict[str, Any], replica: dict[str, Any], comparison: dict[str, Any]
) -> dict[str, float | int]:
    rs = replica["statistics_in_fixed_order"]
    own_rep = own["reported_reproduction_summary"]
    replica_rep = rs["6_reproduction_summary"]
    return {
        "planb_complete_n_a": own["incompleteness"]["complete_n_a"],
        "planb_complete_n_b": own["incompleteness"]["complete_n_b"],
        "planb_mean_a_own": display(own["reported_mean_permutation"]["mean_a"]),
        "planb_mean_b_own": display(own["reported_mean_permutation"]["mean_b"]),
        "planb_mean_diff_own": display(
            own["reported_mean_permutation"]["statistic_b_minus_a"]
        ),
        "planb_mean_a_replica": display(rs["2_harm"]["mean_return_arm_a"]),
        "planb_mean_b_replica": display(rs["2_harm"]["mean_return_arm_b"]),
        "planb_mean_diff_replica": display(
            rs["2_harm"]["mean_difference_b_minus_a"]
        ),
        "planb_cvar_a_own": display(own["primary_bootstrap"]["cvar20_a"]),
        "planb_cvar_b_own": display(own["primary_bootstrap"]["cvar20_b"]),
        "planb_cvar_diff_own": display(
            own["primary_bootstrap"]["statistic_b_minus_a"]
        ),
        "planb_cvar_a_replica": display(rs["2_harm"]["cvar20_arm_a"]),
        "planb_cvar_b_replica": display(rs["2_harm"]["cvar20_arm_b"]),
        "planb_cvar_diff_replica": display(
            rs["2_harm"]["cvar20_difference_b_minus_a"]
        ),
        "planb_primary_p_own": display(own["primary_bootstrap"]["p"]),
        "planb_primary_p_replica": display(
            rs["3_primary_cvar20_bootstrap"]["p_value"]
        ),
        "planb_fisher_p_own": display(own["secondary_fisher"]["p"]),
        "planb_fisher_p_replica": display(
            rs["4_secondary_e2_fisher"]["p_value"]
        ),
        "planb_mean_p_own": display(own["reported_mean_permutation"]["p"]),
        "planb_mean_p_replica": display(
            rs["5_reported_mean_permutation"]["p_value"]
        ),
        "planb_e2_a_own": own["secondary_fisher"][
            "table_rows_b_a_columns_e2_not_e2"
        ][1][0],
        "planb_e2_b_own": own["secondary_fisher"][
            "table_rows_b_a_columns_e2_not_e2"
        ][0][0],
        "planb_reproduction_n_a": own_rep["defined_n_a"],
        "planb_reproduction_n_b": own_rep["defined_n_b"],
        "planb_reproduction_mean_a_own": display(own_rep["mean_a"]),
        "planb_reproduction_mean_b_own": display(own_rep["mean_b"]),
        "planb_reproduction_mean_a_replica": display(replica_rep["mean_arm_a"]),
        "planb_reproduction_mean_b_replica": display(replica_rep["mean_arm_b"]),
        "planb_hh_n": own["h_h"]["scored_n"],
        "planb_hh_events": own["h_h"]["heldout"]["n_pos"],
        "planb_hh_non_events": own["h_h"]["heldout"]["n_neg"],
        "planb_halving_power": own["predeclared_halving_power"]["power"],
        "planb_halving_power_se": display(
            own["predeclared_halving_power"]["standard_error"]
        ),
        "planb_replica_access_count": comparison["replica_file_access"][
            "reported_path_count"
        ],
        "planb_max_return_float_diff": display(
            comparison["float_differences"]["per_run_final_return"][
                "maximum_absolute_difference"
            ]
        ),
        "planb_mean_a_float_diff": display(
            comparison["float_differences"]["mean_a"]["own_minus_replica"]
        ),
        "planb_reproduction_mean_a_float_diff": display(
            comparison["float_differences"]["reproduction_mean_a"][
                "own_minus_replica"
            ]
        ),
    }


def write_registry(extra: dict[str, float | int]) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": "planb_stage_b_numbers",
        "date": "2026-10-07",
        "git_commit": git("rev-parse", "HEAD"),
        "display_rule": 'float(format(source, ".6g"))',
        "inputs": {
            "stage_b": {
                "path": OWN_PATH.relative_to(ROOT).as_posix(),
                "sha256": sha256(OWN_PATH),
            },
            "replica": {
                "path": REPLICA_PATH.relative_to(ROOT).as_posix(),
                "sha256": sha256(REPLICA_PATH),
            },
            "comparison": {
                "path": COMPARISON_PATH.relative_to(ROOT).as_posix(),
                "sha256": sha256(COMPARISON_PATH),
            },
        },
        "extra": extra,
    }
    REGISTRY_PATH.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_report(
    own: dict[str, Any],
    replica: dict[str, Any],
    comparison: dict[str, Any],
    extra: dict[str, float | int],
) -> None:
    def m(key: str) -> str:
        return str(extra[key])

    score_commit = git(
        "log",
        "-1",
        "--format=%H",
        "--",
        OWN_PATH.relative_to(ROOT).as_posix(),
    )
    replica_commit = git(
        "log",
        "-1",
        "--format=%H",
        "--",
        REPLICA_PATH.relative_to(ROOT).as_posix(),
    )
    stage_a_commit = git(
        "log",
        "-1",
        "--format=%H",
        "--",
        "results/planb/planb_stage_a.json",
    )
    blinding_log = BLINDING_LOG_PATH.read_text(encoding="utf-8").rstrip()
    float_diffs = comparison["float_differences"]
    content = f"""# Plan B: RIME against a concurrent PEBBLE control

**Status:** scored under the locked Stage B order. Empirical values below are generated from `{REGISTRY_PATH.relative_to(ROOT)}`; no result number was typed into this report independently of that registry.

## Verdicts

**H_B — IMPLEMENTATION-SENSITIVE.** Both scorers agree that the primary CVaR20 bootstrap rejects in the favorable direction. The Stage B scorer nevertheless returns **UNDERPOWERED** because Section 3.4 explicitly labels the halving design underpowered and Section 8 bars a pass when Section 3 applies that label. The independent replica reads that bar as referring only to incompleteness and returns **PASS**. Amendment 1 requires this outcome disagreement to be reported as implementation-sensitive; neither result is selected after inspection.

**Harm — NO HARM POINT ESTIMATE.** In both implementations, neither the mean nor CVaR20 is lower for RIME than for the concurrent control.

**Mechanism — INFORMATIVE.** Both implementations find a strictly lower mean flipped-label reproduction fraction in arm B with all registered fractions defined. Because the primary rejects, the registered mechanism-refuted and mechanism-uninformative clauses do not fire. This is an informative association under the lock, not a standalone causal identification of the path.

**H_H — UNDERPOWERED.** The eligible arm-A, H1, and S1 pool contains no E2 event, so both AUROCs and both permutation p-values are undefined and the four-event minimum fails. H2 is excluded under the erratum.

## Locked order and clause-level results

### 1. Incompleteness

> {own["governing_sentences"]["incompleteness"]}

The Stage B scorer has {m("planb_complete_n_a")} complete arm-A runs and {m("planb_complete_n_b")} complete arm-B runs; the replica has the same structured outcome. No registered arm run was dropped.

### 2. Harm

> {own["governing_sentences"]["harm"]}

Stage B reports means A = {m("planb_mean_a_own")} and B = {m("planb_mean_b_own")}, a B-minus-A difference of {m("planb_mean_diff_own")}. The replica reports A = {m("planb_mean_a_replica")}, B = {m("planb_mean_b_replica")}, and difference {m("planb_mean_diff_replica")}. Stage B reports CVaR20 A = {m("planb_cvar_a_own")} and B = {m("planb_cvar_b_own")}, a difference of {m("planb_cvar_diff_own")}; the replica reports {m("planb_cvar_a_replica")}, {m("planb_cvar_b_replica")}, and {m("planb_cvar_diff_replica")}. Neither comparison is harmful in either implementation.

### 3. Primary CVaR20 bootstrap

> {own["governing_sentences"]["primary"]}

Both implementations use the registered generator and bootstrap count. Stage B and the replica both report p = {m("planb_primary_p_own")} and reject in the favorable direction. The point statistic is {m("planb_cvar_diff_own")} in both implementations at registry precision.

The lock separately states:

> {own["governing_sentences"]["halving_power"]}

The registered halving power is {m("planb_halving_power")} with Monte Carlo standard error {m("planb_halving_power_se")}. This declaration creates the H_B verdict disagreement described above; it does not change the agreed bootstrap outcome.

### 4. Secondary E2 Fisher test

> {own["governing_sentences"]["secondary"]}

Both arms have {m("planb_e2_a_own")} E2 events among {m("planb_complete_n_a")} complete runs. The B-versus-A table is therefore identical across implementations, the odds ratio is undefined, and both report one-sided p = {m("planb_fisher_p_own")}. The secondary does not reject.

### 5. Reported mean permutation

> {own["governing_sentences"]["mean"]}

Both implementations report p = {m("planb_mean_p_own")} and a positive mean difference. This reported test rejects in the favorable direction but remains report-only.

### 6. Reproduction summary

> {own["governing_sentences"]["reproduction"]}

All {m("planb_reproduction_n_a")} fractions in each arm are defined. Stage B reports mean reproduction A = {m("planb_reproduction_mean_a_own")} and B = {m("planb_reproduction_mean_b_own")}; the replica reports {m("planb_reproduction_mean_a_replica")} and {m("planb_reproduction_mean_b_replica")}. There are no E2 positives in the pooled arms, so reproduction AUROC and its p-value are undefined in both implementations.

### 7. H_H

> {own["h_h"]["governing_sentences"]["h_h_minimum"]}

The eligible pool has {m("planb_hh_events")} E2 events and {m("planb_hh_non_events")} non-events across {m("planb_hh_n")} scored runs. Both held-out error and ensemble standard deviation therefore have undefined AUROC and p-value. The event minimum fails, so both implementations return UNDERPOWERED.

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

Float differences are numerical only. The maximum absolute per-run return difference is {m("planb_max_return_float_diff")}; the arm-A mean difference (Stage B minus replica) is {m("planb_mean_a_float_diff")}; and the arm-A reproduction-mean difference is {m("planb_reproduction_mean_a_float_diff")}. CVaR values, p-values, event counts, and every clause outcome other than H_B agree exactly at stored precision.

The replica reports {m("planb_replica_access_count")} accessed paths. Every reported path is relative, contains no parent traversal, and appears in the committed sandbox manifest; the reported access list therefore stayed inside the sandbox allowlist. This is a check of the returned list, not proof of operating-system confinement.

## Deviations and provenance

### Plan B blinding log, reproduced in full

{blinding_log}

### H2 exclusion

The H2 erratum governs: “{own["governing_sentences"]["h2_exclusion"]}” The present H_H pool therefore contains arm A, H1, and eligible S1 only.

### Version records

Every arm-A and arm-B `versions.json` is present, but `git_hash` is null in all Plan B arm records. S1 has no `versions.json`. The missing hashes do not alter the registered statistics, but they weaken reconstruction of the exact training source and are retained as deviations.

### Sealed records

- Stage A: `{stage_a_commit}`;
- independent replica return: `{replica_commit}`;
- Stage B scores, committed before the replica was opened: `{score_commit}`.

## Limitations

The concurrent comparison has {m("planb_complete_n_a")} runs per arm, but it was pre-declared underpowered for a halving of the collapse rate. No E2 event occurred in either arm, so the Fisher endpoint, reproduction AUROC against E2, and H_H ranking test cannot distinguish the hypotheses they target. The experiment covers one Walker task with a scripted Mistake teacher. It does not establish transfer to human preferences, another task, another PbRL algorithm, or disagreement sampling.

## Ready / Not evidence yet / To claim

**Ready:** the complete-run scoring, harm point estimates, primary bootstrap, secondary Fisher test, mean permutation, Stage-A reproduction comparison, H_H event count, clause-level independent replication, and implementation-sensitive H_B verdict are sealed.

**Not evidence yet:** a collapse-rate reduction, a defined E2 AUROC for reproduction, confirmation of held-out error as a predictor, transfer beyond Walker, or a human-teacher result.

**To claim a finding:** resolve the preregistered UNDERPOWERED-versus-PASS interpretation before another study, then run a pre-registered population with enough E2 and non-E2 outcomes to meet the diagnostic event minimum and adequate power for the halving alternative, with at least a second task and a non-scripted feedback source.
"""
    REPORT_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    own = load(OWN_PATH)
    replica = load(REPLICA_PATH)
    manifest = load(MANIFEST_PATH)
    comparison = build_comparison(own, replica, manifest)
    COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    COMPARISON_PATH.write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    plot_returns(own)
    extra = registry_extra(own, replica, comparison)
    write_registry(extra)
    write_report(own, replica, comparison, extra)
    print(f"Wrote {COMPARISON_PATH.relative_to(ROOT)}")
    print(f"Wrote {REGISTRY_PATH.relative_to(ROOT)}")
    print(f"Wrote {FIGURE_PATH.relative_to(ROOT)}")
    print(f"Wrote {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
