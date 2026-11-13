"""Timeline of one real counterfactual: agents x ticks, colored by what ucronia did.

Usage: python experiments/plots_timeline.py --labels results/m6_labels/m6/labels --out figs

Source: the label study (approx_labels.py), whose runs are exact ucronia
counterfactuals that record every decision ucronia scored (with whether
its choice changed, or that its option set changed). A decision after t0
that is not recorded was reused (clean or by hash; the labels do not
separate the two). The counterfactual drawn is chosen by a fixed rule: among
the commute counterfactuals whose intervention closes an edge, the one with
the median number of scored decisions (lower median for an even count).
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import plots  # noqa: E402,F401  (style)
from plots import INK2, SLOTS, plt, save  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

CATEGORIES = [  # value, label, color
    (0, "before $t_0$ (copied)", "#e4e3df"),
    (1, "reused", SLOTS[0]),
    (2, "scored, same choice", SLOTS[2]),
    (3, "scored, new choice", SLOTS[3]),
    (4, "scored, option set changed", INK2),
]


def pick(labels: pathlib.Path) -> pathlib.Path:
    metas = [(json.loads(p.read_text()), p) for p in sorted(labels.glob("*.json"))]
    cands = [(m["metrics"]["computed"], p) for m, p in metas
             if m["spec"]["workload"] == "commute" and m["label"].startswith("close_edge")]
    cands.sort()
    return cands[(len(cands) - 1) // 2][1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    meta_path = pick(pathlib.Path(args.labels))
    meta = json.loads(meta_path.read_text())
    n, t0, ticks = meta["spec"]["num_agents"], meta["spec"]["tick"], meta["metrics"]["decisions_total"] // meta["spec"]["num_agents"]
    grid = np.ones((n, ticks), dtype=int)
    grid[:, :t0] = 0
    for r in csv.DictReader(open(meta_path.with_suffix(".csv"))):
        a, t = int(r["agent"]), int(r["tick"])
        grid[a, t] = 4 if r["forced"] == "1" else (3 if r["flip"] == "1" else 2)
    # agents recomputed earliest first, then by how many decisions were scored
    first = [min((t for t in range(t0, ticks) if grid[a, t] >= 2), default=ticks) for a in range(n)]
    count = [(grid[a] >= 2).sum() for a in range(n)]
    order = sorted(range(n), key=lambda a: (first[a], -count[a], a))
    cmap = ListedColormap([c for _, _, c in CATEGORIES])
    img = grid[order]
    k = sum(1 for a in range(n) if count[a] > 0)  # agents with at least one scored decision
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(3.4, 2.6), gridspec_kw={"width_ratios": [1, 2.2]})
    for ax, rows, title in ((ax0, img, f"all {n:,} agents"), (ax1, img[:k], f"the {k} agents ever scored")):
        ax.imshow(rows, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0, vmax=len(CATEGORIES) - 1)
        ax.axvline(t0 - 0.5, color=SLOTS[1], linewidth=1.2)
        ax.set_xticks(range(0, ticks, 3 if ax is ax0 else 1))
        ax.set_title(title, fontsize=7)
        ax.grid(False)
    ax0.set_yticks([0, n - 1], ["1", f"{n:,}"])
    ax1.set_yticks([0, k - 1], ["1", str(k)])
    ax0.set_ylabel("agents (sorted)")
    fig.supxlabel(f"tick (intervention at $t_0$ = {t0})", fontsize=8, y=0.08)
    # zoom guide: the rows of the right panel are the top of the left one
    ax0.axhspan(-0.5, k - 0.5, xmin=0, xmax=1, fill=False, edgecolor=SLOTS[1], linewidth=0.8)
    present = set(np.unique(grid).tolist())
    handles = [Patch(color=c, label=lab) for v, lab, c in CATEGORIES if v in present]
    fig.legend(handles=handles, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.16), fontsize=6.5)
    fig.tight_layout()
    save(fig, pathlib.Path(args.out), "timeline")
    print(f"counterfactual: {meta_path.stem} ({meta['label']}, seed {meta['spec']['seed']}, "
          f"intervention {meta['spec']['intervention']}, {meta['metrics']['computed']} scored)")


if __name__ == "__main__":
    main()
