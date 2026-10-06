"""Score locked Test 1P Stage B from the sealed Stage A records.

Does not rerun the χ search. Does not open a base-rate run, an H1 or H2
held-out run, or results/STOC_TEACHER_RESULTS.md. Outcome files open only
after the controls that do not need them have been scored.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nsd.stats import auroc
from replica_test1p.verify import parse_manifest, resolve_inputs


def _load_probe():
    path = ROOT / "results" / "probe_nullspace_drift.py"
    spec = importlib.util.spec_from_file_location("probe_nullspace_drift", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load collapse helpers")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.add_roll20_true, module.collapse_step_from_train


add_roll20_true, collapse_step_from_train = _load_probe()
STAGE_A = ROOT / "results" / "gauge" / "test1p_stage_a.json"
STAGE_A_REPLICA = ROOT / "results" / "gauge" / "test1p_stage_a_replica.json"
STAGE_A_REPLICA_SIGMA = ROOT / "results" / "gauge" / "test1p_stage_a_replica_sigma.json"
MANIFEST = ROOT / "results" / "review" / "GAUGE_TEST1P_MANIFEST.sha256"
OUT = ROOT / "results" / "gauge" / "test1p_stage_b_scores.json"

MISTAKE = "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000"
PHASE1 = "PEBBLE_nullspace_phase1_m0.2"
A80 = "PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000"
BETA = "PEBBLE_nullspace_stoc_beta0.25_fb1000"
ORACLE = "PEBBLE_nullspace_oracle_m0.0"
PLANTED0 = "PEBBLE_nullspace_planted_m0.2_bias0"
PLANTED1 = "PEBBLE_nullspace_planted_m0.2_bias1"

PRIMARY_SEEDS = list(range(21051, 21061))
A80_SEEDS = list(range(21061, 21071))
BETA_SEEDS = list(range(21071, 21081))
PHASE1_SEEDS = [12348, 20011, 20012]
ORACLE_SEEDS = [12345, 20001, 20002]
PLANTED_SEEDS = [30001, 30002, 30003]

FORBIDDEN_NAME_PARTS = (
    "baserate",
    "heldout",
    "STOC_TEACHER_RESULTS",
)


def _forbid(path: Path) -> None:
    text = str(path)
    for part in FORBIDDEN_NAME_PARTS:
        if part in text:
            raise RuntimeError(f"refusing forbidden path {path}")


def _load_sets() -> tuple[dict, dict]:
    stage_a = json.loads(STAGE_A.read_text())
    replica = json.loads(STAGE_A_REPLICA.read_text())
    return stage_a, replica


def _index(payload: dict) -> dict[tuple[str, int], dict]:
    found: dict[tuple[str, int], dict] = {}
    for run in payload["runs"]:
        found[(str(run["experiment"]), int(run["seed"]))] = run
    return found


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _repr(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def random_member_holds(run: dict, sigma: float) -> dict:
    """Quote: the control holds for a run iff χ_τ < 0.10 and χ_mag < 0.10 * σ(v(r̂))."""
    rm = run["random_member"]
    chi_tau = float(rm["chi_tau"])
    chi_mag = float(rm["chi_mag"])
    limit = 0.10 * float(sigma)
    tau_ok = chi_tau < 0.10
    mag_ok = chi_mag < limit
    return {
        "chi_tau": chi_tau,
        "chi_mag": chi_mag,
        "sigma": float(sigma),
        "mag_limit": limit,
        "tau_ok": tau_ok,
        "mag_ok": mag_ok,
        "holds": bool(tau_ok and mag_ok),
    }


def planted_table(index: dict[tuple[str, int], dict]) -> dict:
    """Quote: on each of seeds 30001, 30002, 30003, both χ*(bias 1) > χ*(bias 0), strict."""
    rows = []
    holds = True
    for seed in PLANTED_SEEDS:
        b0 = index[(PLANTED0, seed)]
        b1 = index[(PLANTED1, seed)]
        row = {"seed": seed}
        for name in ("chi_tau", "chi_mag"):
            left = float(b1[name])
            right = float(b0[name])
            ok = left > right
            row[name] = {
                "bias1": left,
                "bias0": right,
                "strict_gt": ok,
            }
            holds = holds and ok
        rows.append(row)
    return {"holds": holds, "seeds": rows}


def replica_sigmas(index: dict[tuple[str, int], dict]) -> dict[tuple[str, int], float]:
    """σ(v(r̂)) from the sealed replica sigma file. Not a χ search."""
    payload = json.loads(STAGE_A_REPLICA_SIGMA.read_text())
    out: dict[tuple[str, int], float] = {}
    for run in payload["runs"]:
        key = (str(run["experiment"]), int(run["seed"]))
        if "baserate" in key[0] or "heldout" in key[0]:
            raise RuntimeError(f"refusing {key[0]}")
        value = run.get("sigma_v_reference")
        if not _finite(value):
            raise RuntimeError(f"non-finite replica sigma for {key}")
        out[key] = float(value)
    if set(out) != set(index):
        raise RuntimeError("replica sigma population does not match the replica aggregate")
    return out


def e1_step(frame: pd.DataFrame) -> float | None:
    """Quote: rows with step ≤ 260000, then add_roll20_true and collapse_step_from_train."""
    rows = frame.loc[frame["step"] <= 260000, ["step", "true_episode_reward"]].copy()
    rows = rows.rename(columns={"true_episode_reward": "true_return"})
    return collapse_step_from_train(add_roll20_true(rows))


def e2_last20(frame: pd.DataFrame) -> dict:
    """Quote: mean true return of the last twenty training episodes is below 100.

    E2 applies to 500000-step runs only. A primary run whose maximum step is
    below 490000, or which has fewer than 20 episodes, is INCOMPLETE for E2.
    """
    ordered = frame.sort_values(["step"], kind="mergesort")
    n = int(len(ordered))
    max_step = float(ordered["step"].max()) if n else float("nan")
    if n < 20 or not math.isfinite(max_step) or max_step < 490000:
        return {
            "incomplete": True,
            "n_episodes": n,
            "max_step": max_step,
            "last20_mean": None,
            "e2": None,
        }
    tail = ordered["true_episode_reward"].iloc[-20:]
    # File order, if it disagrees with step order, is recorded and not used.
    file_tail = frame["true_episode_reward"].iloc[-20:]
    mean = float(tail.mean())
    file_mean = float(file_tail.mean())
    if not math.isfinite(mean):
        return {
            "incomplete": True,
            "n_episodes": n,
            "max_step": max_step,
            "last20_mean": mean,
            "file_order_last20_mean": file_mean,
            "e2": None,
        }
    return {
        "incomplete": False,
        "n_episodes": n,
        "max_step": max_step,
        "last20_mean": mean,
        "file_order_last20_mean": file_mean,
        "file_order_disagrees": file_mean != mean,
        "e2": bool(mean < 100.0),
    }


def synthetic_events() -> dict:
    """Both rules fire on a planted series and stay silent on a constant one."""
    steps = [10000 * i for i in range(1, 51)]
    planted = pd.DataFrame({"step": steps, "true_episode_reward": [40.0] * 50})
    constant = pd.DataFrame({"step": steps, "true_episode_reward": [250.0] * 50})
    planted_e1 = e1_step(planted)
    constant_e1 = e1_step(constant)
    planted_e2 = e2_last20(planted)
    constant_e2 = e2_last20(constant)
    fired = planted_e1 is not None and planted_e2["e2"] is True
    silent = constant_e1 is None and constant_e2["e2"] is False
    if not fired or not silent:
        raise RuntimeError("event self-test failed; refusing to open train.csv")
    return {
        "planted_e1": planted_e1,
        "planted_e2": planted_e2["e2"],
        "planted_last20": planted_e2["last20_mean"],
        "constant_e1": constant_e1,
        "constant_e2": constant_e2["e2"],
        "constant_last20": constant_e2["last20_mean"],
        "fired": fired,
        "silent": silent,
    }


def read_train(experiment: str, seed: int, manifest: dict[str, str]) -> pd.DataFrame:
    resolved = resolve_inputs(manifest, experiment, seed)
    run_dir = (ROOT / resolved["archive_190000.npz"][0]).parent.parent
    path = run_dir / "train.csv"
    _forbid(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    if "step" not in frame.columns or "true_episode_reward" not in frame.columns:
        raise RuntimeError(f"{path} lacks step or true_episode_reward")
    return frame


def perm_p(scores: list[float], positive: list[bool]) -> dict:
    """Exact one-sided permutation p. The observed assignment is included."""
    score = np.asarray(scores, dtype=float)
    label = np.asarray(positive, dtype=bool)
    k = int(label.sum())
    n = int(label.size)
    total = math.comb(n, k)
    observed = float(auroc(score[label], score[~label]))
    ge = 0
    for combo in combinations(range(n), k):
        lab = np.zeros(n, dtype=bool)
        lab[list(combo)] = True
        value = float(auroc(score[lab], score[~lab]))
        if value >= observed:
            ge += 1
    return {
        "auroc": observed,
        "p": ge / total,
        "n_ge": ge,
        "n_assign": total,
        "n_pos": k,
        "n_neg": n - k,
    }


def holm(p_tau: float, p_mag: float) -> dict:
    """Quote: adj_(1) = min(1, 2 p_(1)); adj_(2) = min(1, max(adj_(1), p_(2)))."""
    paired = [("chi_tau", p_tau), ("chi_mag", p_mag)]
    ordered = sorted(paired, key=lambda item: (item[1], item[0]))
    p1 = ordered[0][1]
    p2 = ordered[1][1]
    adj1 = min(1.0, 2.0 * p1)
    adj2 = min(1.0, max(adj1, p2))
    adj = {ordered[0][0]: adj1, ordered[1][0]: adj2}
    return {
        "order": [ordered[0][0], ordered[1][0]],
        "p1": p1,
        "p2": p2,
        "adj1": adj1,
        "adj2": adj2,
        "adj_chi_tau": adj["chi_tau"],
        "adj_chi_mag": adj["chi_mag"],
    }


def co_primary_passes(auroc_value: float, adjusted: float) -> bool:
    """Quote: AUROC at least 0.75 and adjusted p at most 0.05."""
    return bool(auroc_value >= 0.75 and adjusted <= 0.05)


def score_binary(index: dict, keys: list[tuple[str, int]], positive: dict, field: str) -> dict | None:
    scores = []
    labels = []
    for key in keys:
        flag = positive[key]
        if flag is None:
            return None
        value = index[key].get(field)
        if not _finite(value):
            return None
        scores.append(float(value))
        labels.append(bool(flag))
    if sum(labels) < 1 or sum(labels) == len(labels):
        return {
            "auroc": None,
            "p": None,
            "n_pos": int(sum(labels)),
            "n_neg": int(len(labels) - sum(labels)),
            "undefined": True,
        }
    out = perm_p(scores, labels)
    out["undefined"] = False
    return out


def curve_value(run: dict, scope: str, width: str | None, objective: str, multiple: str) -> float | None:
    curves = run.get("curves")
    if not isinstance(curves, dict):
        return None
    node = curves.get(scope)
    if not isinstance(node, dict):
        return None
    if width is not None:
        node = node.get(width)
        if not isinstance(node, dict):
            return None
    leaf = node.get(objective, {}).get(multiple)
    if not _finite(leaf):
        return None
    return float(leaf)


def main() -> None:
    stage_a, replica = _load_sets()
    idx_a = _index(stage_a)
    idx_r = _index(replica)
    if set(idx_a) != set(idx_r):
        raise RuntimeError("stage A and replica populations differ")

    sigma_file_in_tree = STAGE_A_REPLICA_SIGMA.is_file()
    sig_r = replica_sigmas(idx_r)

    controls = {}
    for name, index, sigma_of in (
        ("stage_a", idx_a, lambda run, key: float(run["sigma_ref_score"])),
        ("replica", idx_r, lambda run, key: sig_r[key]),
    ):
        rows = []
        holds = True
        for key, run in index.items():
            sigma = sigma_of(run, key)
            if not _finite(sigma):
                holds = False
                rows.append({"experiment": key[0], "seed": key[1], "holds": False, "reason": "sigma missing"})
                continue
            detail = random_member_holds(run, sigma)
            detail["experiment"] = key[0]
            detail["seed"] = key[1]
            rows.append(detail)
            holds = holds and detail["holds"]
        controls[name] = {
            "random_member_holds": holds,
            "random_member": rows,
            "planted": planted_table(index),
            "sigma_source": "sigma_ref_score" if name == "stage_a" else "replica sigma_v_reference",
        }

    sigma_gap = []
    for key, run in idx_a.items():
        sigma_gap.append(abs(float(run["sigma_ref_score"]) - sig_r[key]))

    field_vs_curve = []
    for key, run in idx_a.items():
        for field, objective in (("chi_tau", "tau"), ("chi_mag", "mag")):
            curve = curve_value(run, "primary", None, objective, "1")
            top = float(run[field])
            if curve is None or curve != top:
                field_vs_curve.append(
                    {
                        "experiment": key[0],
                        "seed": key[1],
                        "field": field,
                        "top": top,
                        "curve_1x": curve,
                    }
                )

    print("CONTROLS_DONE")
    print("sigma_file_exists", sigma_file_in_tree)
    print("sigma_abs_gap_max", max(sigma_gap), "sigma_abs_gap_mean", sum(sigma_gap) / len(sigma_gap))
    print("stage_a_random", controls["stage_a"]["random_member_holds"])
    print("replica_random", controls["replica"]["random_member_holds"])
    print("stage_a_planted", controls["stage_a"]["planted"]["holds"])
    print("replica_planted", controls["replica"]["planted"]["holds"])
    for row in controls["stage_a"]["planted"]["seeds"]:
        print(
            "planted_stage_a",
            row["seed"],
            "tau",
            _repr(row["chi_tau"]["bias1"]),
            _repr(row["chi_tau"]["bias0"]),
            row["chi_tau"]["strict_gt"],
            "mag",
            _repr(row["chi_mag"]["bias1"]),
            _repr(row["chi_mag"]["bias0"]),
            row["chi_mag"]["strict_gt"],
        )
    for row in controls["replica"]["planted"]["seeds"]:
        print(
            "planted_replica",
            row["seed"],
            "tau",
            _repr(row["chi_tau"]["bias1"]),
            _repr(row["chi_tau"]["bias0"]),
            row["chi_tau"]["strict_gt"],
            "mag",
            _repr(row["chi_mag"]["bias1"]),
            _repr(row["chi_mag"]["bias0"]),
            row["chi_mag"]["strict_gt"],
        )
    failed_rm = [
        (name, row["experiment"], row["seed"], row.get("tau_ok"), row.get("mag_ok"), _repr(row.get("chi_tau")), _repr(row.get("chi_mag")), _repr(row.get("mag_limit")))
        for name in ("stage_a", "replica")
        for row in controls[name]["random_member"]
        if not row["holds"]
    ]
    print("random_failures", len(failed_rm))
    for item in failed_rm:
        print("random_fail", *item)
    print("field_vs_curve_mismatches", len(field_vs_curve))

    synthetic = synthetic_events()
    print("SYNTHETIC", json.dumps(synthetic))

    manifest = parse_manifest(MANIFEST.read_text())
    events = {}
    populations = [
        (MISTAKE, PRIMARY_SEEDS, True),
        (A80, A80_SEEDS, True),
        (BETA, BETA_SEEDS, True),
        (PHASE1, PHASE1_SEEDS, False),
        (ORACLE, ORACLE_SEEDS, False),
        (PLANTED0, PLANTED_SEEDS, False),
        (PLANTED1, PLANTED_SEEDS, False),
    ]
    for experiment, seeds, score_e2 in populations:
        for seed in seeds:
            frame = read_train(experiment, seed, manifest)
            e1 = e1_step(frame)
            record = {
                "experiment": experiment,
                "seed": seed,
                "e1": e1,
                "e1_fires": e1 is not None,
            }
            if score_e2:
                e2 = e2_last20(frame)
            else:
                e2 = {"scored": False}
            record["e2_detail"] = e2
            events[(experiment, seed)] = record
            print(
                "EVENT",
                experiment,
                seed,
                "e1",
                _repr(e1),
                "e2",
                e2.get("e2"),
                "last20",
                _repr(e2.get("last20_mean")),
                "max_step",
                _repr(e2.get("max_step")),
                "n",
                e2.get("n_episodes"),
                "incomplete",
                e2.get("incomplete"),
            )

    def flags(experiment: str, seeds: list[int], field: str) -> dict[tuple[str, int], bool | None]:
        out = {}
        for seed in seeds:
            record = events[(experiment, seed)]
            if field == "e2":
                detail = record["e2_detail"]
                out[(experiment, seed)] = None if detail.get("incomplete") else detail.get("e2")
            else:
                out[(experiment, seed)] = bool(record["e1_fires"])
        return out

    primary_e2 = flags(MISTAKE, PRIMARY_SEEDS, "e2")
    n_pos = sum(1 for value in primary_e2.values() if value is True)
    n_neg = sum(1 for value in primary_e2.values() if value is False)
    n_bad = sum(1 for value in primary_e2.values() if value is None)
    e1_not_e2 = [
        seed
        for seed in PRIMARY_SEEDS
        if events[(MISTAKE, seed)]["e1_fires"] and primary_e2[(MISTAKE, seed)] is False
    ]

    def oracle_holds(index: dict) -> dict:
        """Quote: mean χ on the three oracle runs strictly below the mean on E2-positive Mistake runs."""
        positives = [seed for seed in PRIMARY_SEEDS if primary_e2[(MISTAKE, seed)] is True]
        if len(positives) == 0:
            return {"defined": False, "holds": None}
        out = {"defined": True}
        holds = True
        for field in ("chi_tau", "chi_mag"):
            oracle_mean = float(np.mean([float(index[(ORACLE, seed)][field]) for seed in ORACLE_SEEDS]))
            pos_mean = float(np.mean([float(index[(MISTAKE, seed)][field]) for seed in positives]))
            ok = oracle_mean < pos_mean
            out[field] = {"oracle_mean": oracle_mean, "positive_mean": pos_mean, "strict_lt": ok}
            holds = holds and ok
        out["holds"] = holds
        return out

    def verdict_for(name: str, index: dict) -> dict:
        control_flags = {
            "random_member_holds": controls[name]["random_member_holds"],
            "planted_holds": controls[name]["planted"]["holds"],
            "oracle": oracle_holds(index),
        }
        if n_bad:
            return {
                "label": "INCOMPLETE",
                "reason": "primary E2 incomplete",
                "n_pos": n_pos,
                "n_neg": n_neg,
                **control_flags,
            }
        if any(run.get("incomplete") for key, run in index.items() if key[0] in {MISTAKE, ORACLE, PLANTED0, PLANTED1}):
            return {
                "label": "INCOMPLETE",
                "reason": "stage A incomplete flag on a pass-rule run",
                **control_flags,
            }
        if n_pos < 2 or n_neg < 2:
            return {
                "label": "UNDERPOWERED",
                "n_pos": n_pos,
                "n_neg": n_neg,
                "random_member_holds": controls[name]["random_member_holds"],
                "planted_holds": controls[name]["planted"]["holds"],
                "oracle": oracle_holds(index),
            }
        keys = [(MISTAKE, seed) for seed in PRIMARY_SEEDS]
        labels = [bool(primary_e2[key]) for key in keys]
        scored = {}
        for field in ("chi_tau", "chi_mag"):
            values = [float(index[key][field]) for key in keys]
            scored[field] = perm_p(values, labels)
        adjusted = holm(scored["chi_tau"]["p"], scored["chi_mag"]["p"])
        passes = {
            "chi_tau": co_primary_passes(scored["chi_tau"]["auroc"], adjusted["adj_chi_tau"]),
            "chi_mag": co_primary_passes(scored["chi_mag"]["auroc"], adjusted["adj_chi_mag"]),
        }
        random_ok = controls[name]["random_member_holds"]
        planted_ok = controls[name]["planted"]["holds"]
        oracle = oracle_holds(index)
        oracle_ok = oracle["holds"] is True
        any_pass = passes["chi_tau"] or passes["chi_mag"]
        all_controls = random_ok and planted_ok and oracle_ok
        if any_pass and all_controls:
            label = "PASS"
            sentence = None
        else:
            label = "FAIL"
            only_oracle = any_pass and random_ok and planted_ok and not oracle_ok
            sentence = (
                "χ measures noise-independent structure, not the failure."
                if only_oracle
                else None
            )
        return {
            "label": label,
            "sentence": sentence,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "scored": scored,
            "holm": adjusted,
            "passes": passes,
            "random_member_holds": random_ok,
            "planted_holds": planted_ok,
            "oracle": oracle,
        }

    verdicts = {
        "stage_a": verdict_for("stage_a", idx_a),
        "replica": verdict_for("replica", idx_r),
    }

    def clause_map(verdict: dict) -> dict:
        if verdict["label"] == "UNDERPOWERED":
            tau = "not_scored"
            mag = "not_scored"
        elif verdict["label"] == "INCOMPLETE":
            tau = "incomplete"
            mag = "incomplete"
        else:
            tau = bool(verdict["passes"]["chi_tau"])
            mag = bool(verdict["passes"]["chi_mag"])
        oracle = verdict.get("oracle", {})
        oracle_clause = oracle.get("holds")
        if oracle_clause is None and verdict["label"] == "INCOMPLETE":
            oracle_clause = "incomplete"
        return {
            "verdict": verdict["label"],
            "chi_tau_passes": tau,
            "chi_mag_passes": mag,
            "random_member_holds": verdict.get("random_member_holds"),
            "planted_holds": verdict.get("planted_holds"),
            "oracle_holds": oracle_clause,
        }

    clauses = {name: clause_map(verdict) for name, verdict in verdicts.items()}
    clause_names = [
        "verdict",
        "chi_tau_passes",
        "chi_mag_passes",
        "random_member_holds",
        "planted_holds",
        "oracle_holds",
    ]
    disagree = [name for name in clause_names if clauses["stage_a"].get(name) != clauses["replica"].get(name)]
    reportable = len(disagree) == 0
    replication = {
        "reportable": reportable,
        "label": clauses["stage_a"]["verdict"] if reportable else "implementation-sensitive",
        "disagree": disagree,
        "clauses": clauses,
    }

    def arm_report(index: dict, experiment: str, seeds: list[int], event: str) -> dict:
        keys = [(experiment, seed) for seed in seeds]
        if event == "e2":
            positive = {key: events[key]["e2_detail"].get("e2") if not events[key]["e2_detail"].get("incomplete") else None for key in keys}
        else:
            positive = {key: events[key]["e1_fires"] for key in keys}
        npos = sum(1 for value in positive.values() if value is True)
        nneg = sum(1 for value in positive.values() if value is False)
        # Descriptive AUROC needs one class of each. The primary power rule
        # (two and two) is applied only to the ten-run verdict.
        both = npos >= 1 and nneg >= 1
        fields = {}
        for field in ("chi_tau", "chi_mag"):
            if not both:
                fields[field] = {
                    "defined": False,
                    "n_pos": npos,
                    "n_neg": nneg,
                }
                continue
            fields[field] = score_binary(index, keys, positive, field)
            fields[field]["defined"] = True
        return {"experiment": experiment, "event": event, "n_pos": npos, "n_neg": nneg, "fields": fields}

    report = {
        "stage_a": {
            "phase1_e1": arm_report(idx_a, PHASE1, PHASE1_SEEDS, "e1"),
            "a80_e2": arm_report(idx_a, A80, A80_SEEDS, "e2"),
            "beta_e2": arm_report(idx_a, BETA, BETA_SEEDS, "e2"),
        },
        "replica": {
            "phase1_e1": arm_report(idx_r, PHASE1, PHASE1_SEEDS, "e1"),
            "a80_e2": arm_report(idx_r, A80, A80_SEEDS, "e2"),
            "beta_e2": arm_report(idx_r, BETA, BETA_SEEDS, "e2"),
        },
    }
    pooled_keys = [(A80, seed) for seed in A80_SEEDS] + [(BETA, seed) for seed in BETA_SEEDS]
    pooled_pos = {}
    for key in pooled_keys:
        detail = events[key]["e2_detail"]
        pooled_pos[key] = None if detail.get("incomplete") else detail.get("e2")

    def pooled(index: dict) -> dict:
        npos = sum(1 for value in pooled_pos.values() if value is True)
        nneg = sum(1 for value in pooled_pos.values() if value is False)
        both = npos >= 1 and nneg >= 1
        fields = {}
        for field in ("chi_tau", "chi_mag"):
            if not both:
                fields[field] = {"defined": False, "n_pos": npos, "n_neg": nneg}
            else:
                fields[field] = score_binary(index, pooled_keys, pooled_pos, field)
                fields[field]["defined"] = True
        return {"n_pos": npos, "n_neg": nneg, "fields": fields}

    report["stage_a"]["pooled_e2"] = pooled(idx_a)
    report["replica"]["pooled_e2"] = pooled(idx_r)

    def comparator_scores() -> dict:
        keys = [(MISTAKE, seed) for seed in PRIMARY_SEEDS]
        labels = []
        held = []
        onpol = []
        ens = []
        mabs = []
        missing = {"heldout": [], "onpolicy": [], "ensemble_std": [], "m_abs": []}
        for key in keys:
            seed = key[1]
            detail = events[key]["e2_detail"]
            if detail.get("incomplete") or detail.get("e2") is None:
                return {"incomplete": True, "reason": "primary E2 incomplete"}
            labels.append(bool(detail["e2"]))
            resolved = resolve_inputs(manifest, MISTAKE, seed)
            metrics_path = (ROOT / resolved["archive_190000.npz"][0]).parent.parent / "reward_update_metrics.csv"
            _forbid(metrics_path)
            if not metrics_path.is_file():
                missing["heldout"].append(seed)
                missing["onpolicy"].append(seed)
                held.append(None)
                onpol.append(None)
            else:
                metrics = pd.read_csv(metrics_path)
                eligible = metrics.loc[metrics["step"] <= 190000]
                if eligible.empty or "acc_heldout" not in metrics.columns or "acc_onpolicy" not in metrics.columns:
                    missing["heldout"].append(seed)
                    missing["onpolicy"].append(seed)
                    held.append(None)
                    onpol.append(None)
                else:
                    last = eligible.iloc[-1]
                    h = float(last["acc_heldout"])
                    o = float(last["acc_onpolicy"])
                    if not math.isfinite(h):
                        missing["heldout"].append(seed)
                        held.append(None)
                    else:
                        held.append(1.0 - h)
                    if not math.isfinite(o):
                        missing["onpolicy"].append(seed)
                        onpol.append(None)
                    else:
                        onpol.append(1.0 - o)
            run = idx_a[key]
            if run.get("m_abs_incomplete") or not _finite(run.get("ensemble_std")):
                missing["ensemble_std"].append(seed)
                ens.append(None)
            else:
                ens.append(float(run["ensemble_std"]))
            if run.get("m_abs_incomplete") or not _finite(run.get("m_abs")):
                missing["m_abs"].append(seed)
                mabs.append(None)
            else:
                mabs.append(float(run["m_abs"]))
        label = np.asarray(labels, dtype=bool)

        def one(values: list[float | None]) -> dict | None:
            if any(value is None for value in values):
                return None
            if int(label.sum()) < 2 or int((~label).sum()) < 2:
                return {"powered": False}
            return perm_p([float(value) for value in values], list(label))

        chi = {}
        if int(label.sum()) >= 2 and int((~label).sum()) >= 2:
            for field, index in (("chi_tau", idx_a), ("chi_mag", idx_a), ("replica_chi_tau", idx_r), ("replica_chi_mag", idx_r)):
                src = idx_a if field.startswith("chi_") else idx_r
                actual = "chi_tau" if "tau" in field else "chi_mag"
                chi[field] = perm_p([float(src[key][actual]) for key in keys], list(label))
        held_s = one(held)
        on_s = one(onpol)
        ens_s = one(ens)
        m_s = one(mabs)

        def beats(chi_block: dict | None, other: dict | None) -> bool | None:
            if not chi_block or not other or "auroc" not in chi_block or "auroc" not in other:
                return None
            return bool(chi_block["auroc"] > other["auroc"])

        return {
            "incomplete_seeds": missing,
            "heldout_one_minus": held,
            "onpolicy_one_minus": onpol,
            "ensemble_std": ens,
            "m_abs": mabs,
            "heldout": held_s,
            "onpolicy": on_s,
            "ensemble_std_score": ens_s,
            "m_abs_score": m_s,
            "chi": chi,
            "beats_heldout": {
                "stage_a_chi_tau": beats(chi.get("chi_tau"), held_s),
                "stage_a_chi_mag": beats(chi.get("chi_mag"), held_s),
                "replica_chi_tau": beats(chi.get("replica_chi_tau"), held_s),
                "replica_chi_mag": beats(chi.get("replica_chi_mag"), held_s),
            },
        }

    comparators = comparator_scores()

    def curve_reports(index: dict) -> dict:
        keys = [(MISTAKE, seed) for seed in PRIMARY_SEEDS]
        labels = [primary_e2[key] for key in keys]
        if any(value is None for value in labels) or n_pos < 2 or n_neg < 2:
            return {"powered": False, "n_pos": n_pos, "n_neg": n_neg}
        label = [bool(value) for value in labels]
        out: dict = {"primary": {}, "secondary": {}}
        if "curves" not in next(iter(index.values())):
            return {"absent": True}
        for objective in ("tau", "mag"):
            out["primary"][objective] = {}
            for multiple in ("0.5", "1", "2", "4"):
                values = []
                ok = True
                for key in keys:
                    value = curve_value(index[key], "primary", None, objective, multiple)
                    if value is None:
                        ok = False
                        break
                    values.append(value)
                out["primary"][objective][multiple] = perm_p(values, label) if ok else None
        for width in ("32", "64", "128"):
            out["secondary"][width] = {}
            for objective in ("tau", "mag"):
                out["secondary"][width][objective] = {}
                for multiple in ("0.5", "1", "2", "4"):
                    values = []
                    ok = True
                    for key in keys:
                        value = curve_value(index[key], "secondary", width, objective, multiple)
                        if value is None:
                            ok = False
                            break
                        values.append(value)
                    out["secondary"][width][objective][multiple] = perm_p(values, label) if ok else None
        return out

    curves = {"stage_a": curve_reports(idx_a), "replica": curve_reports(idx_r)}

    payload = {
        "sigma_file_existed": sigma_file_in_tree,
        "sigma_abs_gap_max": max(sigma_gap),
        "sigma_replica": {f"{exp}:{seed}": sig_r[(exp, seed)] for exp, seed in sig_r},
        "controls": controls,
        "field_vs_curve_mismatches": field_vs_curve,
        "synthetic": synthetic,
        "events": [
            {
                "experiment": key[0],
                "seed": key[1],
                **{
                    "e1": value["e1"],
                    "e1_fires": value["e1_fires"],
                    "e2_detail": value["e2_detail"],
                },
            }
            for key, value in events.items()
        ],
        "e1_not_e2_primary": e1_not_e2,
        "primary_n_pos": n_pos,
        "primary_n_neg": n_neg,
        "verdicts": verdicts,
        "replication": replication,
        "report": report,
        "comparators": comparators,
        "curves": curves,
    }
    def _clean(value):
        if isinstance(value, dict):
            return {str(key): _clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [_clean(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, np.bool_):
            return bool(value)
        return value

    OUT.write_text(json.dumps(_clean(payload), indent=2, allow_nan=False))
    print("WROTE", OUT)
    print("REPLICATION", json.dumps(replication))
    print("VERDICT_STAGE_A", verdicts["stage_a"]["label"], verdicts["stage_a"].get("sentence"))
    print("VERDICT_REPLICA", verdicts["replica"]["label"], verdicts["replica"].get("sentence"))


if __name__ == "__main__":
    main()
