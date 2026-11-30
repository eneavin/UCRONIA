"""Figures from the CSVs written by experiments/run.py.

Usage: python experiments/plots.py --results results/cpu_mock --out results/cpu_mock/plots

Reads runs.csv, curves.csv and variance.csv of one campaign and writes one
PDF (for the paper) and one PNG (for review) per figure. Nothing is computed
here that is not in the CSVs; aggregates are means over seeds and
interventions, error bars are standard errors of those means.

Colors: the categorical slots of the dataviz reference palette, validated
for 4 adjacent series (CVD ΔE ≥ 9, normal-vision ΔE ≥ 22). Slots 3–4 have
contrast < 3:1 on white, so every figure has a legend and the stacked bars
carry hatching as a secondary encoding.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
POLICIES = ["full", "fork", "prompt_cache", "ucronia"]
POLICY_COLOR = dict(zip(POLICIES, SLOTS))  # color follows the entity, never its rank
KNOWN = ["hello", "commute", "opinion", "market"]  # paper order; other entries follow in CSV order
WORKLOADS: list[str] = list(KNOWN)


def set_workloads(rows: list[dict]) -> None:
    """Known workloads first, then any other entry (e.g. memory_m50 aliases)."""
    seen = [w for w in dict.fromkeys(r["workload"] for r in rows) if w not in KNOWN]
    WORKLOADS[:] = [w for w in KNOWN if any(r["workload"] == w for r in rows)] + sorted(seen, key=_natural)


def disp(w: str) -> str:
    """Display name: the memory alias with the default stream size is "memory"."""
    return {"memory_m50": "memory"}.get(w, w)


def multi_n(rows: list[dict], w: str) -> bool:
    """Workloads run at several N (the main matrix, not the memory-size sweep)."""
    return len({r["num_agents"] for r in rows if r["workload"] == w}) > 1


def _natural(s: str) -> tuple:
    import re
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s))

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def read(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = int(v)
            except (TypeError, ValueError):
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
    return rows


def mean_se(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n == 0:
        return math.nan, math.nan
    m = sum(xs) / n
    if n == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n)


def save(fig, out: pathlib.Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})  # byte-reproducible
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def post_t0(r: dict) -> int:
    """Decisions at ticks >= t0 (what a counterfactual engine has to settle)."""
    return r["decisions_total"] - r["replayed"]


def fig_baselines(runs: list[dict], out: pathlib.Path) -> None:
    """Per workload (largest N): backend calls, context constructions and wall
    time of each engine, relative to fork (which recomputes everything after t0)."""
    nmax = {w: max((r["num_agents"] for r in runs if r["workload"] == w), default=0) for w in WORKLOADS}
    metrics = [("computed", "backend calls"), ("prepare_calls", "context constructions"),
               ("wall_time_s", "wall time")]
    # workloads run without fork (e.g. the memory-size sweep) have no baseline here
    ws = [w for w in WORKLOADS if nmax[w] and any(r["workload"] == w and r["num_agents"] == nmax[w]
                                                  and r["policy"] == "fork" for r in runs)]
    fig, axes = plt.subplots(1, len(metrics), figsize=(7.0, 2.2))
    width = 0.8 / len(POLICIES)
    for ax, (m, title) in zip(axes, metrics):
        for j, pol in enumerate(POLICIES):
            means, ses = [], []
            for w in ws:
                rel = []
                fork = {(r["seed"], r["intervention"]): r for r in runs
                        if r["workload"] == w and r["num_agents"] == nmax[w] and r["policy"] == "fork"}
                for r in runs:
                    if r["workload"] == w and r["num_agents"] == nmax[w] and r["policy"] == pol:
                        base = fork[(r["seed"], r["intervention"])][m]
                        if base:
                            rel.append(r[m] / base)
                mu, se = mean_se(rel)
                means.append(mu)
                ses.append(se)
            xs = [i + (j - 1.5) * width for i in range(len(ws))]
            ax.bar(xs, means, width * 0.9, yerr=ses, color=POLICY_COLOR[pol], label=pol,
                   error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": INK2})
        ax.set_xticks(range(len(ws)), [disp(w) for w in ws], rotation=30, ha="right")
        ax.set_title(title)
        ax.axhline(1.0, color=INK2, linewidth=0.6)
    axes[0].set_ylabel("relative to fork")
    ns = sorted(set(nmax[w] for w in ws))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=len(POLICIES), loc="lower center", bbox_to_anchor=(0.5, 1.0),
               title=f"N = {', '.join(map(str, ns))} agents; mean ± s.e. over seeds and interventions")
    fig.tight_layout()
    save(fig, out, "baselines")


def fig_scaling(runs: list[dict], out: pathlib.Path) -> None:
    """Wall time per counterfactual vs N, one panel per workload, one line per engine."""
    ws = [w for w in WORKLOADS if len({r["num_agents"] for r in runs if r["workload"] == w}) > 1]
    fig, axes = plt.subplots(1, len(ws), figsize=(7.0, 1.9), sharey=False)
    for ax, w in zip(axes, ws):
        ns = sorted({r["num_agents"] for r in runs if r["workload"] == w})
        for pol in POLICIES:
            ys = [mean_se([r["wall_time_s"] for r in runs if r["workload"] == w and r["num_agents"] == n
                           and r["policy"] == pol])[0] for n in ns]
            ax.plot(ns, ys, color=POLICY_COLOR[pol], linewidth=2, marker="o", markersize=3.5, label=pol)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.minorticks_off()
        ax.set_title(disp(w))
        ax.set_xlabel("agents N")
    axes[0].set_ylabel("wall time (s)")
    axes[-1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, out, "scaling")


def fig_cutoffs(runs: list[dict], out: pathlib.Path) -> None:
    """How ucronia settles the decisions after t0, per workload (largest N)."""
    parts = [("reused_clean", "reused, not prepared"), ("reused_hash", "reused, same prompt"),
             ("early_cutoff", "recomputed, same choice"), ("changed", "recomputed, new choice")]
    hatches = ["", "////", "....", "xxxx"]
    ws = [w for w in WORKLOADS if multi_n(runs, w)]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    bottoms = [0.0] * len(ws)
    for (key, label), color, hatch in zip(parts, SLOTS, hatches):
        vals = []
        for w in ws:
            nmax = max(r["num_agents"] for r in runs if r["workload"] == w)
            fr = []
            for r in runs:
                if r["workload"] == w and r["num_agents"] == nmax and r["policy"] == "ucronia" and post_t0(r):
                    v = r["computed"] - r["early_cutoff"] if key == "changed" else r[key]
                    fr.append(v / post_t0(r))
            vals.append(mean_se(fr)[0])
        ax.bar(range(len(ws)), vals, 0.6, bottom=bottoms, color=color, label=label, hatch=hatch,
               edgecolor="white", linewidth=1.0)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    ax.set_xticks(range(len(ws)), [disp(w) for w in ws], rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction of decisions after t0")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, out, "cutoffs")


def fig_cost(runs: list[dict], out: pathlib.Path) -> None:
    """Where the wall time of one counterfactual goes (largest N): backend,
    context construction (prepare), transition, the rest. Absolute seconds."""
    parts = [("backend_time_s", "backend"), ("prepare_time_s", "context construction"),
             ("transition_time_s", "transition"), ("rest", "other")]
    hatches = ["", "////", "....", "xxxx"]
    ws = [w for w in WORKLOADS if any(r["workload"] == w for r in runs)]
    pols = [p for p in POLICIES if p != "full"]
    ncol = min(4, len(ws))
    nrow = -(-len(ws) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(min(7.0, 1.75 * ncol), 2.2 * nrow), squeeze=False)
    for ax in axes.flat[len(ws):]:
        ax.set_visible(False)
    for ax, w in zip(axes.flat, ws):
        nmax = max(r["num_agents"] for r in runs if r["workload"] == w)
        rs = {p: [r for r in runs if r["workload"] == w and r["num_agents"] == nmax and r["policy"] == p] for p in pols}
        bottoms = [0.0] * len(pols)
        for (key, label), color, hatch in zip(parts, SLOTS, hatches):
            vals = []
            for p in pols:
                if key == "rest":
                    xs = [r["wall_time_s"] - r["backend_time_s"] - r["prepare_time_s"] - r["transition_time_s"] for r in rs[p]]
                else:
                    xs = [r[key] for r in rs[p]]
                vals.append(max(0.0, mean_se(xs)[0]))
            ax.bar(range(len(pols)), vals, 0.6, bottom=bottoms, color=color, label=label, hatch=hatch,
                   edgecolor="white", linewidth=1.0)
            bottoms = [b + v for b, v in zip(bottoms, vals)]
        ax.set_xticks(range(len(pols)), [{"prompt_cache": "p.cache"}.get(p, p) for p in pols], rotation=30)
        ax.set_title(f"{disp(w)}\nN={nmax}")
    for row in axes:
        row[0].set_ylabel("wall time per\ncounterfactual (s)")
    axes[0][-1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    save(fig, out, "cost_breakdown")


def _family(r: dict) -> str:
    pp = json.loads(r["policy_params"])
    if r["policy"] == "semantic_cache":
        return "semantic cache"
    if pp.get("score") in ("edit", "random"):
        return "ablation (edit, random score)"
    if pp.get("score") == "logistic":
        return "logistic score"
    return "per-tick bound (margin)" if pp.get("variant", "tick") == "tick" else "pooled bound (margin)"


FAMILY_STYLE = {  # color follows the family; marker is the secondary encoding
    "per-tick bound (margin)": (SLOTS[0], "o"), "pooled bound (margin)": (SLOTS[1], "s"),
    "logistic score": (SLOTS[2], "^"), "ablation (edit, random score)": (SLOTS[3], "D"),
    "semantic cache": (INK2, "x"),
}


def fig_approx(runs: list[dict], out: pathlib.Path) -> None:
    """Approximate mode (largest N): backend calls saved w.r.t. exact ucronia
    vs realized local error rate among skipped decisions (audit). One point
    per policy configuration, pooled over seeds and interventions."""
    ws = [w for w in WORKLOADS if any(r["workload"] == w and r["policy_params"] for r in runs)]
    fig, axes = plt.subplots(1, len(ws), figsize=(min(7.0, 2.3 * len(ws)), 2.4), squeeze=False)
    for ax, w in zip(axes[0], ws):
        nmax = max(r["num_agents"] for r in runs if r["workload"] == w)
        rs = [r for r in runs if r["workload"] == w and r["num_agents"] == nmax]
        exact = {(r["seed"], r["intervention"]): r["computed"] for r in rs if r["policy"] == "ucronia" and not r["policy_params"]}
        confs = sorted({(r["policy"], r["policy_params"]) for r in rs if r["policy_params"]})
        seen = set()
        for pol, pp in confs:
            sel = [r for r in rs if r["policy"] == pol and r["policy_params"] == pp]
            calls = sum(r["computed"] for r in sel)
            base = sum(exact[(r["seed"], r["intervention"])] for r in sel)
            skipped = sum(r["audit_skipped"] for r in sel)
            err = sum(r["audit_errors"] for r in sel) / skipped if skipped else 0.0
            fam = _family(sel[0])
            color, marker = FAMILY_STYLE[fam]
            ax.scatter([err], [1 - calls / base if base else 0.0], color=color, marker=marker, s=28,
                       label=fam if fam not in seen else None, zorder=3)
            seen.add(fam)
            a = json.loads(pp).get("alpha")
            saved = 1 - calls / base if base else 0.0
            if a is not None and fam.startswith(("per-tick", "pooled")) and saved > 0.01:
                ax.annotate(f"α={a}", (err, 1 - calls / base if base else 0.0), fontsize=6, color=INK2,
                            xytext=(3, 2), textcoords="offset points")
        ax.set_title(f"{disp(w)} (N={nmax})")
        ax.set_xlabel("local error rate of skipped")
        ax.set_xlim(left=-0.01)
    axes[0][0].set_ylabel("backend calls saved vs ucronia")
    handles, labels = [], []
    for a in axes[0]:
        for h, l in zip(*a.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, out, "approx_frontier")


def fig_curves(curves: list[dict], out: pathlib.Path) -> None:
    """Affected set over time: agents recomputed by ucronia per tick / N (largest N)."""
    ws = [w for w in WORKLOADS if multi_n(curves, w)]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    # a fifth series is dark gray and dashed (no generated fifth hue)
    styles = [(c, "-") for c in SLOTS] + [(INK2, "--")] * len(ws)
    for w, (color, ls) in zip(ws, styles):
        nmax = max(c["num_agents"] for c in curves if c["workload"] == w)
        t0 = min(c["tick"] for c in curves if c["workload"] == w and c["dirty"] > 0) if any(
            c["workload"] == w and c["dirty"] > 0 for c in curves) else 0
        ticks = sorted({c["tick"] for c in curves if c["workload"] == w and c["tick"] >= t0})
        ys = [mean_se([c["recomputed_agents"] / nmax for c in curves
                       if c["workload"] == w and c["num_agents"] == nmax and c["tick"] == t])[0] for t in ticks]
        ax.plot([t - t0 for t in ticks], ys, color=color, linestyle=ls, linewidth=2, marker="o", markersize=3.5,
                label=disp(w))
    ax.set_xlabel("ticks after the intervention")
    ax.set_ylabel("agents recomputed / N")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    save(fig, out, "affected_curves")


def fig_dirty(curves: list[dict], out: pathlib.Path) -> None:
    """Dirty-set size |D_t| per tick after the intervention (largest N, mean
    over counterfactuals, log scale; ticks with an empty dirty set are not drawn)."""
    ws = [w for w in WORKLOADS if multi_n(curves, w)]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    styles = [(c, "-") for c in SLOTS] + [(INK2, "--")] * len(ws)
    for w, (color, ls) in zip(ws, styles):
        nmax = max(c["num_agents"] for c in curves if c["workload"] == w)
        rows = [c for c in curves if c["workload"] == w and c["num_agents"] == nmax]
        if not any(c["dirty"] > 0 for c in rows):
            continue
        t0 = min(c["tick"] for c in rows if c["dirty"] > 0)
        ticks = sorted({c["tick"] for c in rows if c["tick"] >= t0})
        ys = [mean_se([c["dirty"] for c in rows if c["tick"] == t])[0] for t in ticks]
        pts = [(t - t0, y) for t, y in zip(ticks, ys) if y > 0]
        ax.plot([x for x, _ in pts], [y for _, y in pts], color=color, linestyle=ls, linewidth=2, marker="o",
                markersize=3.5, label=disp(w))
    ax.set_yscale("log")
    ax.set_xlabel("ticks after the intervention")
    ax.set_ylabel("dirty tuples $|D_t|$")
    ax.legend(frameon=False, ncol=2)
    save(fig, out, "dirty_set")


def fig_variance(var: list[dict], out: pathlib.Path) -> None:
    """Standard deviation of the effect estimate over replications, coupled vs
    independent noise, one panel per workload (scales differ)."""
    ws = [w for w in WORKLOADS if any(v["workload"] == w for v in var)]
    fig, axes = plt.subplots(1, len(ws), figsize=(3.4, 1.9), squeeze=False)
    modes = (("independent", SLOTS[1], ""), ("coupled", SLOTS[0], "////"))
    for ax, w in zip(axes[0], ws):
        for j, (mode, color, hatch) in enumerate(modes):
            eff = [v["effect"] for v in var if v["workload"] == w and v["mode"] == mode and v["effect"] != ""]
            mu = sum(eff) / len(eff)
            sd = math.sqrt(sum((x - mu) ** 2 for x in eff) / (len(eff) - 1))
            ax.bar([j], [sd], 0.7, color=color, hatch=hatch, edgecolor="white", linewidth=1.0, label=mode)
        ax.set_xticks([])
        ax.set_title(disp(w))
    axes[0][0].set_ylabel("std. dev. of the effect")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, out, "variance")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="campaign directory (with runs.csv ...)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res, out = pathlib.Path(args.results), pathlib.Path(args.out)
    runs, curves, var = read(res / "runs.csv"), read(res / "curves.csv"), read(res / "variance.csv")
    set_workloads(runs or curves or var)
    approx_rows = [r for r in runs if r.get("policy_params")]
    runs = [r for r in runs if not r.get("policy_params")]
    if approx_rows:
        fig_approx(approx_rows + runs, out)
    if runs and len({r["policy"] for r in runs}) > 1:
        fig_baselines(runs, out)
        fig_cost(runs, out)
        if len({r["num_agents"] for r in runs}) > 1:
            fig_scaling(runs, out)
        fig_cutoffs(runs, out)
    if curves:
        fig_curves(curves, out)
        fig_dirty(curves, out)
    if var:
        fig_variance(var, out)


if __name__ == "__main__":
    main()
