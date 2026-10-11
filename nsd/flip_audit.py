"""Phase-2 Amendment 2 reconstruction, blind-spot gate, and report-only masses.

Stage A quantities come from the permitted loader. This module does not open
an outcome table. The GO rule and the tolerances are the ones locked in
``results/PHASE2_PREREG_AMENDMENT2_FLIP_AUDIT_2026-10-10.md``.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, wilcoxon

import nsd.rime as rime
from nsd.memorization import _pair_masks, predict_labels, stored_winner_from_models
from nsd.permitted_loader import load_reward_member, read_npz_keys
from nsd.polar_density import pair_density_ratio, pair_sparsity, segment_means
from nsd.stats import auroc

RIME_COLUMNS = (
    "step",
    "reward_epoch",
    "rime_update_step",
    "n_kept",
    "n_flipped",
    "n_excluded",
    "n_overlap",
    "tau_lower",
    "tau_upper",
    "beta",
    "rho_max",
    "kl_var",
    "uncertainty",
    "precision",
    "recall",
)
FLOAT_TOL = 1e-12
MIN_CLASS = 5
FREEZE_STEP = 190_000
N_MEMBERS = 3
LABEL_MARGIN = 0.0
TEACHER_EPS_EQUAL = 0.0
SCHEDULED_STEPS = tuple(10_000 + 20_000 * i for i in range(10))
EARLY_STEPS = frozenset(SCHEDULED_STEPS[0:3])
MIDDLE_STEPS = frozenset(SCHEDULED_STEPS[3:6])
LATE_STEPS = frozenset(SCHEDULED_STEPS[6:10])
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261017
MEDIAN_BAR = 0.55
ALPHA = 0.05


def truth_masks(
    labels: np.ndarray,
    r_seg1: np.ndarray,
    r_seg2: np.ndarray,
    kept: np.ndarray,
    flip: np.ndarray,
    excluded: np.ndarray,
) -> dict[str, np.ndarray]:
    """Amendment 2 truth. Ties and non-finite rows are outside every class."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    left = np.asarray(r_seg1, dtype=np.float64).reshape(-1)
    right = np.asarray(r_seg2, dtype=np.float64).reshape(-1)
    kept_m = np.asarray(kept, dtype=bool).reshape(-1)
    flip_m = np.asarray(flip, dtype=bool).reshape(-1)
    excluded_m = np.asarray(excluded, dtype=bool).reshape(-1)
    finite = np.isfinite(y) & np.isfinite(left) & np.isfinite(right)
    ties = finite & (left == right)
    usable = finite & ~ties
    rational = np.where(left > right, 0.0, 1.0)
    true_flip = usable & (y != rational)
    clean = usable & (y == rational)
    acted = flip_m | excluded_m
    return {
        "tie": ties,
        "nonfinite": ~finite,
        "missed": true_flip & kept_m,
        "caught": true_flip & acted,
        "collateral": clean & acted,
        "kept_clean": clean & kept_m,
    }


def epoch0_scores(models, seg1: np.ndarray, seg2: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Ensemble-mean softmax cross-entropy, matching ``_train_reward_rime``."""
    left = np.ascontiguousarray(seg1, dtype=np.float32)
    right = np.ascontiguousarray(seg2, dtype=np.float32)
    predictions = []
    with torch.inference_mode():
        for model in models:
            model.eval()
            sum1 = model(torch.from_numpy(left)).sum(dim=1)
            sum2 = model(torch.from_numpy(right)).sum(dim=1)
            logits = torch.cat([sum1, sum2], dim=-1)
            predictions.append(F.softmax(logits, dim=-1))
        predict = torch.stack(predictions).mean(dim=0).numpy()
    target = rime.targets_from_labels(
        np.asarray(labels).reshape(-1), LABEL_MARGIN, TEACHER_EPS_EQUAL
    )
    return rime.preference_cross_entropy(predict, target)


def _parse_int(text: str) -> int:
    stripped = text.strip()
    value = int(stripped)
    if str(value) != stripped:
        raise ValueError(stripped)
    return value


def _parse_float(text: str) -> float:
    return float(text.strip())


def _floats_match(reconstructed: float, logged: float) -> bool:
    if math.isnan(reconstructed) and math.isnan(logged):
        return True
    if math.isnan(reconstructed) or math.isnan(logged):
        return False
    return abs(reconstructed - logged) <= FLOAT_TOL


def read_epoch0_rows(path: Path) -> tuple[list[dict], str | None]:
    """Epoch-0 rows sorted by step. A bad header is a gate reason."""
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        if set(header) != set(RIME_COLUMNS) or len(header) != len(RIME_COLUMNS):
            return [], "rime_update_metrics.csv header is outside the locked column list"
        rows = []
        for raw in reader:
            if _parse_int(raw["reward_epoch"]) != 0:
                continue
            rows.append(
                {
                    "step": _parse_int(raw["step"]),
                    "n_kept": _parse_int(raw["n_kept"]),
                    "n_flipped": _parse_int(raw["n_flipped"]),
                    "n_excluded": _parse_int(raw["n_excluded"]),
                    "n_overlap": _parse_int(raw["n_overlap"]),
                    "tau_lower": _parse_float(raw["tau_lower"]),
                    "tau_upper": _parse_float(raw["tau_upper"]),
                    "precision": _parse_float(raw["precision"]),
                    "recall": _parse_float(raw["recall"]),
                }
            )
    rows.sort(key=lambda row: row["step"])
    steps = [row["step"] for row in rows]
    if len(steps) != len(set(steps)):
        return rows, "two epoch-0 rows share a step"
    return rows, None


def _load_members(run_dir: Path, step: int):
    models = []
    for member in range(N_MEMBERS):
        path = run_dir / "checkpoints" / f"reward_model_{step}_{member}.pt"
        if not path.is_file():
            return None
        models.append(load_reward_member(path))
    return models


def _pref_path(run_dir: Path, step: int) -> Path:
    return run_dir / "checkpoints" / f"prefbuf_{step}.npz"


def _archive_path(run_dir: Path, step: int) -> Path:
    return run_dir / "checkpoints" / f"archive_{step}.npz"


def reconstruct_update(run_dir: Path, row: dict, predecessor: int) -> dict:
    """Masks and covariates for one epoch-0 row. Gate reasons stay empty on a match."""
    reasons: list[str] = []
    step = int(row["step"])
    pref = _pref_path(run_dir, step)
    models = _load_members(run_dir, predecessor)
    if models is None or not pref.is_file():
        reasons.append(f"missing entering weights or preference buffer for step {step}")
        return {"step": step, "reasons": reasons}
    loaded = read_npz_keys(
        pref,
        ("buffer_seg1", "buffer_seg2", "buffer_label", "r_seg1", "r_seg2"),
        kind="phase2_pref",
    )
    seg1 = loaded["buffer_seg1"]
    seg2 = loaded["buffer_seg2"]
    labels = np.asarray(loaded["buffer_label"]).reshape(-1)
    if seg1.shape[0] != labels.shape[0] or seg2.shape[0] != labels.shape[0]:
        reasons.append(f"buffer length mismatch at step {step}")
        return {"step": step, "reasons": reasons}
    scores = epoch0_scores(models, seg1, seg2, labels)
    kept, flip, excluded, overlap, _trust = rime.selection_masks(
        scores, row["tau_lower"], row["tau_upper"]
    )
    precision, recall = rime.discriminator_precision_recall(
        labels, loaded["r_seg1"], loaded["r_seg2"], kept
    )
    counts = {
        "n_kept": int(np.sum(kept)),
        "n_flipped": int(np.sum(flip)),
        "n_excluded": int(np.sum(excluded)),
        "n_overlap": int(np.sum(overlap)),
    }
    for name in ("n_kept", "n_flipped", "n_excluded"):
        if counts[name] != int(row[name]):
            reasons.append(f"{name} mismatch at step {step}")
    if not _floats_match(float(precision), float(row["precision"])):
        reasons.append(f"precision mismatch at step {step}")
    if not _floats_match(float(recall), float(row["recall"])):
        reasons.append(f"recall mismatch at step {step}")
    masks = truth_masks(labels, loaded["r_seg1"], loaded["r_seg2"], kept, flip, excluded)
    rho = np.full(labels.shape[0], np.nan, dtype=np.float64)
    sparsity = np.full(labels.shape[0], np.nan, dtype=np.float64)
    embedding_mismatch = segment_means(seg1) is None or segment_means(seg2) is None
    archive = _archive_path(run_dir, step)
    if archive.is_file() and not embedding_mismatch:
        arch = read_npz_keys(
            archive,
            ("sa_flat", "episode_starts", "episode_lengths", "n_episodes"),
            kind="phase2_archive",
        )
        rho = pair_density_ratio(
            seg1, seg2, arch["sa_flat"], arch["episode_starts"], arch["episode_lengths"]
        )
        sparsity = pair_sparsity(
            seg1, seg2, arch["sa_flat"], arch["episode_starts"], arch["episode_lengths"]
        )
    return {
        "step": step,
        "reasons": reasons,
        "counts": counts,
        "logged_n_overlap": int(row["n_overlap"]),
        "masks": masks,
        "rho": rho,
        "sparsity": sparsity,
        "embedding_mismatch": embedding_mismatch,
        "precision": float(precision),
        "recall": float(recall),
    }


def _pool(updates: list[dict], mask_name: str, values_name: str) -> np.ndarray:
    parts = []
    for update in updates:
        mask = update["masks"][mask_name]
        values = update[values_name]
        parts.append(values[mask])
    if not parts:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(parts)


def _class_count(updates: list[dict], mask_name: str) -> int:
    return int(sum(int(np.sum(update["masks"][mask_name])) for update in updates))


def _finite_class_count(updates: list[dict], mask_name: str, values_name: str) -> int:
    total = 0
    for update in updates:
        mask = update["masks"][mask_name]
        total += int(np.sum(mask & np.isfinite(update[values_name])))
    return total


def audit_rime_run(run_dir: Path) -> dict:
    """Arm B reconstruction. A gate failure leaves the AUROC undefined."""
    run_dir = Path(run_dir)
    csv_path = run_dir / "rime_update_metrics.csv"
    if not csv_path.is_file():
        return _failed(["missing rime_update_metrics.csv"])
    try:
        rows, header_reason = read_epoch0_rows(csv_path)
    except (OSError, ValueError) as exc:
        return _failed([f"unreadable rime_update_metrics.csv ({exc})"])
    reasons: list[str] = []
    if header_reason:
        reasons.append(header_reason)
        return _failed(reasons)
    if len(rows) < 2:
        return _failed(["no reconstructed update"])
    skipped = int(rows[0]["step"])
    updates = []
    for row, predecessor in zip(rows[1:], rows):
        update = reconstruct_update(run_dir, row, int(predecessor["step"]))
        reasons.extend(update["reasons"])
        if not update["reasons"]:
            updates.append(update)
    if reasons:
        return _failed(reasons, skipped_step=skipped, updates=updates)
    record = _summarize(updates, skipped_step=skipped)
    record["gate_pass"] = True
    record["gate_reasons"] = []
    return record


def _failed(reasons: list[str], skipped_step: int | None = None, updates: list | None = None) -> dict:
    record = _empty_summary()
    record["gate_pass"] = False
    record["gate_reasons"] = list(reasons)
    record["skipped_step"] = skipped_step
    record["n_reconstructed_updates"] = 0 if updates is None else len(updates)
    return record


def _empty_summary() -> dict:
    return {
        "gate_pass": False,
        "gate_reasons": [],
        "skipped_step": None,
        "n_reconstructed_updates": 0,
        "n_tie": 0,
        "n_nonfinite": 0,
        "n_missed": 0,
        "n_caught": 0,
        "n_collateral": 0,
        "n_kept_clean": 0,
        "n_missed_finite_rho": 0,
        "n_caught_finite_rho": 0,
        "n_missed_finite_sparsity": 0,
        "n_caught_finite_sparsity": 0,
        "embedding_mismatch_steps": [],
        "overlap_report": [],
        "auroc_rho": None,
        "auroc_sparsity": None,
        "auroc_collateral": None,
        "eligible_rho": False,
        "eligible_sparsity": False,
    }


def _summarize(updates: list[dict], *, skipped_step: int) -> dict:
    record = _empty_summary()
    record["skipped_step"] = skipped_step
    record["n_reconstructed_updates"] = len(updates)
    for name in ("tie", "nonfinite", "missed", "caught", "collateral", "kept_clean"):
        record[f"n_{name}"] = _class_count(updates, name)
    record["n_missed_finite_rho"] = _finite_class_count(updates, "missed", "rho")
    record["n_caught_finite_rho"] = _finite_class_count(updates, "caught", "rho")
    record["n_missed_finite_sparsity"] = _finite_class_count(updates, "missed", "sparsity")
    record["n_caught_finite_sparsity"] = _finite_class_count(updates, "caught", "sparsity")
    record["embedding_mismatch_steps"] = [
        int(update["step"]) for update in updates if update["embedding_mismatch"]
    ]
    record["overlap_report"] = [
        {
            "step": int(update["step"]),
            "reconstructed": int(update["counts"]["n_overlap"]),
            "logged": int(update["logged_n_overlap"]),
        }
        for update in updates
    ]
    record["auroc_rho"] = _auroc_or_none(_pool(updates, "missed", "rho"), _pool(updates, "caught", "rho"))
    record["auroc_sparsity"] = _auroc_or_none(
        _pool(updates, "missed", "sparsity"), _pool(updates, "caught", "sparsity")
    )
    record["auroc_collateral"] = _auroc_or_none(
        _pool(updates, "collateral", "rho"), _pool(updates, "kept_clean", "rho")
    )
    record["eligible_rho"] = _eligible(record, "rho")
    record["eligible_sparsity"] = _eligible(record, "sparsity")
    return record


def _auroc_or_none(positive: np.ndarray, negative: np.ndarray) -> float | None:
    pos = positive[np.isfinite(positive)]
    neg = negative[np.isfinite(negative)]
    if pos.size == 0 or neg.size == 0:
        return None
    value = float(auroc(pos, neg))
    if not math.isfinite(value):
        return None
    return value


def _eligible(record: dict, which: str) -> bool:
    if which == "rho":
        finite_pos = record["n_missed_finite_rho"]
        finite_neg = record["n_caught_finite_rho"]
        score = record["auroc_rho"]
    else:
        finite_pos = record["n_missed_finite_sparsity"]
        finite_neg = record["n_caught_finite_sparsity"]
        score = record["auroc_sparsity"]
    return (
        record["n_missed"] >= MIN_CLASS
        and record["n_caught"] >= MIN_CLASS
        and finite_pos >= MIN_CLASS
        and finite_neg >= MIN_CLASS
        and score is not None
    )


def evaluate_blind_spot(records: list[dict]) -> dict:
    """GO only when the one-sided exact Wilcoxon rejects and the median is at least 0.55."""
    eligible = [
        float(record["auroc_rho"])
        for record in records
        if record.get("gate_pass") and record.get("eligible_rho") and record.get("auroc_rho") is not None
    ]
    sparsity = [
        float(record["auroc_sparsity"])
        for record in records
        if record.get("gate_pass") and record.get("eligible_sparsity") and record.get("auroc_sparsity") is not None
    ]
    primary = _wilcoxon_median(eligible)
    secondary = _wilcoxon_median(sparsity)
    go = bool(primary["reject"] and primary["median"] is not None and primary["median"] >= MEDIAN_BAR)
    return {
        "verdict": "GO" if go else "NO-GO",
        "n_eligible_rho": len(eligible),
        "p_rho": primary["p"],
        "median_rho": primary["median"],
        "reject_rho": primary["reject"],
        "n_eligible_sparsity": len(sparsity),
        "p_sparsity": secondary["p"],
        "median_sparsity": secondary["median"],
        "reject_sparsity": secondary["reject"],
        "n_gate_fail": int(sum(not record.get("gate_pass") for record in records)),
        "n_ineligible_rho": int(
            sum(record.get("gate_pass") and not record.get("eligible_rho") for record in records)
        ),
    }


def _wilcoxon_median(aurocs: list[float]) -> dict:
    if not aurocs:
        return {"p": None, "median": None, "reject": False}
    values = np.asarray(aurocs, dtype=np.float64)
    median = float(np.median(values))
    diffs = values - 0.5
    diffs = diffs[np.isfinite(diffs)]
    diffs = diffs[diffs != 0.0]
    if diffs.size == 0:
        return {"p": None, "median": median, "reject": False}
    result = wilcoxon(diffs, alternative="greater", zero_method="wilcox", method="exact")
    p_value = float(result.pvalue)
    return {"p": p_value, "median": median, "reject": bool(p_value < ALPHA)}


def memorized_mask(models, seg1: np.ndarray, seg2: np.ndarray, labels: np.ndarray, r_seg1, r_seg2) -> np.ndarray:
    """Numerator mask of ``flipped_label_reproduction``. ``MIN_PAIRS`` is not applied."""
    sum1, sum2, _delta = stored_winner_from_models(models, seg1, seg2, labels)
    predicted = predict_labels(sum1, sum2)
    return _pair_masks(labels, r_seg1, r_seg2, predicted)["reproduced"]


def freeze_flip_mass(run_dir: Path, step: int = FREEZE_STEP) -> dict:
    """M_raw and M_pol at the freeze step. M_pol is undefined if any memorized rho is non-finite."""
    run_dir = Path(run_dir)
    pref = _pref_path(run_dir, step)
    models = _load_members(run_dir, step)
    if models is None or not pref.is_file():
        return {"M_raw": None, "M_pol": None, "reason": "missing freeze buffer or reward model"}
    loaded = read_npz_keys(
        pref,
        ("buffer_seg1", "buffer_seg2", "buffer_label", "r_seg1", "r_seg2"),
        kind="phase2_pref",
    )
    labels = np.asarray(loaded["buffer_label"]).reshape(-1)
    reproduced = memorized_mask(
        models, loaded["buffer_seg1"], loaded["buffer_seg2"], labels, loaded["r_seg1"], loaded["r_seg2"]
    )
    m_raw = int(np.sum(reproduced))
    archive = _archive_path(run_dir, step)
    if not archive.is_file():
        return {"M_raw": m_raw, "M_pol": None, "reason": "missing freeze archive"}
    arch = read_npz_keys(
        archive,
        ("sa_flat", "episode_starts", "episode_lengths", "n_episodes"),
        kind="phase2_archive",
    )
    rho = pair_density_ratio(
        loaded["buffer_seg1"],
        loaded["buffer_seg2"],
        arch["sa_flat"],
        arch["episode_starts"],
        arch["episode_lengths"],
    )
    if m_raw == 0:
        return {"M_raw": 0, "M_pol": 0.0, "reason": ""}
    chosen = rho[reproduced]
    if not np.all(np.isfinite(chosen)):
        return {"M_raw": m_raw, "M_pol": None, "reason": "non-finite rho on a memorized flip"}
    return {"M_raw": m_raw, "M_pol": float(np.sum(chosen)), "reason": ""}


def paired_spearman_difference(
    m_raw: np.ndarray,
    m_pol: np.ndarray,
    returns: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Paired bootstrap CI for Spearman(M_pol, return) - Spearman(M_raw, return)."""
    raw = np.asarray(m_raw, dtype=np.float64).reshape(-1)
    pol = np.asarray(m_pol, dtype=np.float64).reshape(-1)
    ret = np.asarray(returns, dtype=np.float64).reshape(-1)
    keep = np.isfinite(raw) & np.isfinite(pol) & np.isfinite(ret)
    raw, pol, ret = raw[keep], pol[keep], ret[keep]
    observed_raw = _spearman(raw, ret)
    observed_pol = _spearman(pol, ret)
    if observed_raw is None or observed_pol is None:
        return {
            "spearman_raw": observed_raw,
            "spearman_pol": observed_pol,
            "difference": None,
            "ci_low": None,
            "ci_high": None,
            "n_omitted": n_resamples,
            "undefined": True,
        }
    rng = np.random.Generator(np.random.PCG64(seed))
    diffs = []
    omitted = 0
    n = int(raw.shape[0])
    for _ in range(int(n_resamples)):
        index = rng.integers(0, n, size=n)
        left = _spearman(raw[index], ret[index])
        right = _spearman(pol[index], ret[index])
        if left is None or right is None:
            omitted += 1
            continue
        diffs.append(right - left)
    undefined = omitted > 0.05 * int(n_resamples) or not diffs
    if undefined:
        low = high = None
    else:
        low, high = [float(v) for v in np.quantile(np.asarray(diffs), [0.025, 0.975])]
    return {
        "spearman_raw": observed_raw,
        "spearman_pol": observed_pol,
        "difference": observed_pol - observed_raw,
        "ci_low": low,
        "ci_high": high,
        "n_omitted": omitted,
        "undefined": undefined,
    }


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return None
    value = float(spearmanr(x, y).statistic)
    if not math.isfinite(value):
        return None
    return value


def _row_keys(seg1: np.ndarray, seg2: np.ndarray, labels: np.ndarray) -> list[bytes]:
    y = np.asarray(labels, dtype=np.float32).reshape(-1)
    keys = []
    for index in range(y.shape[0]):
        keys.append(
            np.asarray(seg1[index], dtype=np.float32).tobytes()
            + b"|"
            + np.asarray(seg2[index], dtype=np.float32).tobytes()
            + b"|"
            + np.float32(y[index]).tobytes()
        )
    return keys


def memorization_timing(run_dir: Path, freeze_step: int = FREEZE_STEP) -> dict:
    """Arm A fractions of freeze-step flips memorized, by collection third."""
    run_dir = Path(run_dir)
    present: dict[int, set[bytes]] = {}
    for step in SCHEDULED_STEPS:
        path = _pref_path(run_dir, step)
        if not path.is_file():
            continue
        loaded = read_npz_keys(
            path,
            ("buffer_seg1", "buffer_seg2", "buffer_label", "r_seg1", "r_seg2"),
            kind="phase2_pref",
        )
        present[step] = set(
            _row_keys(loaded["buffer_seg1"], loaded["buffer_seg2"], loaded["buffer_label"])
        )
    freeze = _pref_path(run_dir, freeze_step)
    models = _load_members(run_dir, freeze_step)
    if freeze_step not in present or models is None:
        return {"undefined": True, "reason": "missing freeze snapshot or reward model"}
    loaded = read_npz_keys(
        freeze,
        ("buffer_seg1", "buffer_seg2", "buffer_label", "r_seg1", "r_seg2"),
        kind="phase2_pref",
    )
    labels = np.asarray(loaded["buffer_label"]).reshape(-1)
    masks = _pair_masks(
        labels,
        loaded["r_seg1"],
        loaded["r_seg2"],
        predict_labels(*stored_winner_from_models(
            models, loaded["buffer_seg1"], loaded["buffer_seg2"], labels
        )[:2]),
    )
    keys = _row_keys(loaded["buffer_seg1"], loaded["buffer_seg2"], labels)
    counts = {name: {"flips": 0, "memorized": 0} for name in ("early", "middle", "late")}
    unidentified = 0
    for index, key in enumerate(keys):
        if not bool(masks["flipped"][index]):
            continue
        collection = _collection_step(key, present)
        if collection is None:
            unidentified += 1
            continue
        bucket = _third(collection)
        counts[bucket]["flips"] += 1
        if bool(masks["reproduced"][index]):
            counts[bucket]["memorized"] += 1
    fractions = {}
    for name, bucket in counts.items():
        if bucket["flips"] == 0:
            fractions[name] = None
        else:
            fractions[name] = bucket["memorized"] / bucket["flips"]
    return {
        "undefined": False,
        "reason": "",
        "unidentified": unidentified,
        "counts": counts,
        "fractions": fractions,
    }


def _collection_step(key: bytes, present: dict[int, set[bytes]]) -> int | None:
    for index, step in enumerate(SCHEDULED_STEPS):
        if step not in present or key not in present[step]:
            continue
        if index == 0:
            return step
        previous = SCHEDULED_STEPS[index - 1]
        if previous not in present:
            return None
        return step
    return None


def _third(step: int) -> str:
    if step in EARLY_STEPS:
        return "early"
    if step in MIDDLE_STEPS:
        return "middle"
    if step in LATE_STEPS:
        return "late"
    raise ValueError(f"step {step} is outside the scheduled thirds")
