"""Figure from the approximate-mode label study (results/m6_labels).

Usage: python experiments/plots_labels.py --labels results/m6_labels/m6/labels --out figs

For each workload, eligible candidates (not forced) are sorted by factual
Gumbel margin, highest first. The figure plots the flip rate among the
top-q fraction against q: what a perfect calibration of the margin score
would see when skipping the q most robust-looking candidates. Workloads
with fewer than MIN_ELIGIBLE eligible candidates are left out (too few to
draw a curve; the paper reports them in a table).
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import approx_offline  # noqa: E402
import plots  # noqa: E402  (style and palette)
from plots import INK2, SLOTS, disp, plt, save  # noqa: E402

MIN_ELIGIBLE = 200
COLOR = {"commute": SLOTS[1], "opinion": SLOTS[2], "market": SLOTS[3]}  # same hues as the other figures


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.2, help="reference line: the largest alpha tested")
    args = ap.parse_args()
    data = approx_offline.load(pathlib.Path(args.labels))
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for w in ("commute", "opinion", "market"):
        if w not in data:
            continue
        elig = sorted((r for _, rows in data[w] for r in rows if not r["forced"]), key=lambda r: -r["margin"])
        if len(elig) < MIN_ELIGIBLE:
            continue
        xs, ys, flips = [], [], 0
        for i, r in enumerate(elig, 1):
            flips += r["flip"]
            if i >= 10:  # skip the first few points, dominated by noise
                xs.append(i / len(elig))
                ys.append(flips / i)
        ax.plot(xs, ys, color=COLOR[w], linewidth=2, label=f"{disp(w)} ({len(elig):,} cand.)")
    ax.axhline(args.alpha, color=INK2, linewidth=1, linestyle="--")
    ax.text(0.99, args.alpha, f"α = {args.alpha}", color=INK2, fontsize=7, ha="right", va="bottom")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("fraction of candidates skipped (highest margin first)")
    ax.set_ylabel("flip rate among skipped")
    ax.legend(frameon=False, loc="upper left")
    save(fig, pathlib.Path(args.out), "margin_flips")


if __name__ == "__main__":
    main()
