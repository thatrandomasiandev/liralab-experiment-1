"""Paper figures from committed JSON only.

Reads Stage A, the Stage A replica, Stage B scores, and the committed
teacher-contrast measurements. Does not open train.csv, eval.csv, or any
Plan B, held-out, or base-rate outcome file.

Writes vector PDFs under results/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
STAGE_A = ROOT / "results" / "gauge" / "test1p_stage_a.json"
REPLICA = ROOT / "results" / "gauge" / "test1p_stage_a_replica.json"
STAGE_B = ROOT / "results" / "gauge" / "test1p_stage_b_scores.json"
TEACHER = ROOT / "results" / "stoc_teacher_measured.json"
PREREG = ROOT / "results" / "GAUGE_TEST1P_PREREG.md"

PRIMARY = "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000"
E2_COLOR = "#9a3412"
OTHER_COLOR = "#334155"
TAU_COLOR = "#1e3a5f"
MAG_COLOR = "#0f6e56"
ARM_COLOR = {"M": "#1e3a5f", "A80": "#9a3412", "S_match": "#0f6e56"}
ARM_LABEL = {
    "M": "Mistake",
    "A80": "accuracy-matched",
    "S_match": "fixed temperature",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _primary_rows(doc: dict) -> list[dict]:
    rows = [
        row
        for row in doc["runs"]
        if row.get("experiment") == PRIMARY and str(row.get("pool", "")).lower() == "primary"
    ]
    rows.sort(key=lambda row: int(row["seed"]))
    if len(rows) != 10:
        raise SystemExit(f"{PRIMARY} primary pool has {len(rows)} rows, expected 10")
    for row in rows:
        if "chi_tau" not in row or "chi_mag" not in row:
            raise SystemExit(f"seed {row.get('seed')} has no top-level chi")
    return rows


def _e2_by_seed(doc: dict) -> dict[int, bool]:
    out: dict[int, bool] = {}
    for event in doc["events"]:
        if event.get("experiment") != PRIMARY:
            continue
        out[int(event["seed"])] = bool(event["e2_detail"]["e2"])
    return out


def _auroc_bar() -> float:
    import re

    match = re.search(r"AUROC is at least ([0-9]+\.[0-9]+)", PREREG.read_text())
    if match is None:
        raise SystemExit("AUROC bar not found in the pre-registration")
    return float(match.group(1))


def plot_chi(stage_a: dict, replica: dict, stage_b: dict) -> Path:
    e2 = _e2_by_seed(stage_b)
    panels = (("Stage A", _primary_rows(stage_a)), ("Replica", _primary_rows(replica)))
    for _name, rows in panels:
        missing = [row["seed"] for row in rows if int(row["seed"]) not in e2]
        if missing:
            raise SystemExit(f"E2 label missing for seeds {missing}")
    n_e2 = sum(1 for row in panels[0][1] if e2[int(row["seed"])])
    if n_e2 != 2:
        raise SystemExit(f"expected 2 E2 runs, found {n_e2}")

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.8), sharex="col")
    metrics = (("chi_tau", r"$\chi_\tau$"), ("chi_mag", r"$\chi_{\mathrm{mag}}$"))
    for col, (name, rows) in enumerate(panels):
        seeds = [int(row["seed"]) for row in rows]
        x = np.arange(len(seeds))
        for row_i, (key, ylabel) in enumerate(metrics):
            ax = axes[row_i, col]
            labeled = {"e2": False, "other": False}
            for i, row in enumerate(rows):
                collapsed = e2[int(row["seed"])]
                kind = "e2" if collapsed else "other"
                label = None
                if col == 0 and not labeled[kind]:
                    label = "E2" if collapsed else "not E2"
                    labeled[kind] = True
                ax.scatter(
                    i,
                    float(row[key]),
                    s=36,
                    zorder=3,
                    color=E2_COLOR if collapsed else OTHER_COLOR,
                    facecolors=E2_COLOR if collapsed else "none",
                    linewidths=1.1,
                    label=label,
                )
            ax.set_ylabel(ylabel)
            ax.set_xticks(x)
            if row_i == 1:
                ax.set_xlabel(f"seed ({name})")
                ax.set_xticklabels([str(seed) for seed in seeds], rotation=45, ha="right")
        axes[0, 0].legend(frameon=False, loc="best")
    fig.tight_layout()
    path = FIG / "test1p_chi_by_run.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_eps(stage_b: dict) -> Path:
    curves = stage_b["curves"]["stage_a"]["primary"]
    multiples = ["0.5", "1", "2", "4"]
    x = np.arange(len(multiples))
    bar = _auroc_bar()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(
        x,
        [curves["tau"][m]["auroc"] for m in multiples],
        marker="o",
        color=TAU_COLOR,
        lw=1.6,
        label=r"$\chi_\tau$",
    )
    ax.plot(
        x,
        [curves["mag"][m]["auroc"] for m in multiples],
        marker="s",
        color=MAG_COLOR,
        lw=1.6,
        label=r"$\chi_{\mathrm{mag}}$",
    )
    ax.axhline(bar, color="#78716c", lw=0.8, ls="--", label="AUROC bar")
    ax.axvline(multiples.index("1"), color="#78716c", lw=0.8, ls=":")
    ax.set_xticks(x, [f"{m}×" for m in multiples])
    ax.set_xlabel("likelihood tolerance, as a multiple of the locked value")
    ax.set_ylabel("AUROC against E2")
    ax.set_ylim(0.0, 1.05)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = FIG / "test1p_primary_eps_auroc.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_teacher(doc: dict) -> list[Path]:
    runs = doc["runs"]
    written = []

    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for arm in ("M", "A80", "S_match"):
        curves = [row["accuracy"] for row in runs if row["arm"] == arm]
        if not curves or any(item.get("missing_column") for item in curves):
            continue
        steps = curves[0]["curve_step"]
        aligned = all(item["curve_step"] == steps for item in curves)
        if aligned:
            stack = np.vstack([item["curve_cum"] for item in curves])
            for item in curves:
                ax.plot(item["curve_step"], item["curve_cum"], color=ARM_COLOR[arm], alpha=0.22, lw=0.8)
            ax.plot(steps, stack.mean(axis=0), color=ARM_COLOR[arm], lw=1.8, label=ARM_LABEL[arm])
        else:
            for item in curves:
                ax.plot(item["curve_step"], item["curve_cum"], color=ARM_COLOR[arm], alpha=0.35, lw=0.8)
    ax.set_xlabel("environment step")
    ax.set_ylabel("cumulative teacher accuracy")
    ax.set_ylim(0.5, 1.0)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = FIG / "stoc_teacher_accuracy.pdf"
    fig.savefig(path)
    plt.close(fig)
    written.append(path)

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    arms = ("M", "A80", "S_match")
    for index, arm in enumerate(arms):
        values = [
            row["e2"]["last20_mean"]
            for row in runs
            if row["arm"] == arm and row["e2"].get("last20_mean") is not None
        ]
        jitter = np.linspace(-0.12, 0.12, len(values)) if values else []
        ax.scatter(
            np.full(len(values), index) + jitter,
            values,
            s=28,
            color=ARM_COLOR[arm],
            zorder=3,
        )
    ax.axhline(100.0, color="#78716c", lw=0.8, ls="--")
    ax.set_xticks(range(3), [ARM_LABEL[arm] for arm in arms])
    ax.set_ylabel("mean true return, last twenty episodes")
    fig.tight_layout()
    path = FIG / "stoc_teacher_final_returns.pdf"
    fig.savefig(path)
    plt.close(fig)
    written.append(path)
    return written


def main() -> None:
    _style()
    FIG.mkdir(parents=True, exist_ok=True)
    stage_a = _load(STAGE_A)
    replica = _load(REPLICA)
    stage_b = _load(STAGE_B)
    teacher = _load(TEACHER)
    written = [plot_chi(stage_a, replica, stage_b), plot_eps(stage_b), *plot_teacher(teacher)]
    for path in written:
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
