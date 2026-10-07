#!/usr/bin/env python3
"""Primary-gauge ε-multiple AUROC curves for the Test 1P appendix figure.

Reads only results/gauge/test1p_stage_b_scores.json (committed Stage B
scores) and the AUROC bar sentence in results/GAUGE_TEST1P_PREREG.md.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "results" / "gauge" / "test1p_stage_b_scores.json"
PREREG = ROOT / "results" / "GAUGE_TEST1P_PREREG.md"
OUT = ROOT / "results" / "figures" / "test1p_primary_eps_auroc.png"


def auroc_bar() -> float:
    text = PREREG.read_text()
    m = re.search(r"AUROC is at least ([0-9]+\.[0-9]+)", text)
    if not m:
        raise RuntimeError("AUROC bar missing from prereg")
    return float(m.group(1))


def main() -> None:
    scores = json.loads(SCORES.read_text())
    primary = scores["curves"]["stage_a"]["primary"]
    bar = auroc_bar()
    multiples = [0.5, 1.0, 2.0, 4.0]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for key, label, marker in (
        ("tau", r"$\chi_\tau$", "o"),
        ("mag", r"$\chi_{\mathrm{mag}}$", "s"),
    ):
        key_of = {0.5: "0.5", 1.0: "1", 2.0: "2", 4.0: "4"}
        ys = [primary[key][key_of[m]]["auroc"] for m in multiples]
        ax.plot(multiples, ys, marker=marker, label=label)
    ax.axhline(bar, color="0.4", linestyle="--", linewidth=1, label="pass bar")
    ax.axvline(1.0, color="0.75", linewidth=1)
    ax.set_xlabel(r"likelihood tolerance, multiple of $\varepsilon$")
    ax.set_ylabel("AUROC against E2")
    ax.set_xticks(multiples)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.set_title("Stage A, primary gauge, ten Mistake runs")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160)
    print(OUT)


if __name__ == "__main__":
    main()
