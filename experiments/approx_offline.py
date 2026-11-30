"""Offline study of approximate mode on recorded labels.

Reads the per-candidate labels written by ``approx_labels.py`` and answers,
per workload:

1. *Oracle*: is the factual Gumbel margin informative? Flip rate among the
   candidates with the highest margins (top 10/25/50/75/100%).
2. *Bound*: how many calls would the per-tick bound skip, and with what
   realized error, when calibration is per counterfactual (``batch = 1``,
   as in the main campaign) or pooled over a batch of counterfactuals run in lockstep
   (``batch = K``, option (a)): at each tick the population is the union of
   the batch's eligible candidates, sampled with probability rho
   independently per (counterfactual, decision), and the threshold is
   chosen by ``ApproxPolicy.select`` itself.

Labels come from exact runs, so the simulation ignores how a skip changes
later candidates: it is a first-order estimate, not a measurement of an
approximate run. With ``batch = 1`` and the main campaign's calibration seed it applies
exactly the main campaign's sampling and threshold rule to the first tick (later ticks
match too as long as nothing is skipped).

    python experiments/approx_offline.py --labels results/labels/main/labels --out results/labels/main
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from collections import defaultdict

from ucronia import noise
from ucronia.engine.approx import ApproxPolicy, Candidate
from ucronia.types import DecisionKey

TOPS = (0.1, 0.25, 0.5, 0.75, 1.0)


def load(labels: pathlib.Path) -> dict[str, list[tuple[dict, list[dict]]]]:
    """workload -> [(spec, candidate rows)], ordered by (seed, intervention)."""
    out: dict[str, list] = defaultdict(list)
    for meta in sorted(labels.glob("*.json")):
        m = json.loads(meta.read_text())
        rows = list(csv.DictReader(open(meta.with_suffix(".csv"))))
        for r in rows:
            r["tick"], r["agent"], r["forced"] = int(r["tick"]), int(r["agent"]), int(r["forced"])
            r["margin"] = float(r["margin"])
            r["flip"] = int(r["flip"]) if r["flip"] != "" else None
        out[m["spec"]["workload"]].append((m["spec"], rows))
    for w in out:
        out[w].sort(key=lambda x: (x[0]["seed"], x[0]["intervention"]))
    return out


def oracle(cfs: list[tuple[dict, list[dict]]]) -> dict:
    total = sum(len(rows) for _, rows in cfs)
    elig = sorted((r for _, rows in cfs for r in rows if not r["forced"]), key=lambda r: -r["margin"])
    res = {"computed": total, "eligible": len(elig), "flip_rate": sum(r["flip"] for r in elig) / len(elig) if elig else 0.0}
    for f in TOPS:
        top = elig[: max(1, round(f * len(elig)))] if elig else []
        res[f"flip_top{int(f * 100)}"] = sum(r["flip"] for r in top) / len(top) if top else 0.0
    return res


def simulate(cfs, batch: int, alpha: float, delta: float, rho: float, num_ticks: int, t0: int,
             variant: str = "tick", calib_seed: int = 0) -> dict:
    """Skips and realized errors of the bound, batches of ``batch`` counterfactuals."""
    skipped = errors = calls = 0
    for b0 in range(0, len(cfs), batch):
        group = cfs[b0: b0 + batch]
        pol = ApproxPolicy(alpha=alpha, delta=delta, rho=rho, variant=variant, score="margin", calib_seed=calib_seed)
        state = pol.begin(t0, num_ticks)
        by_tick: dict[int, list[tuple[int, dict]]] = defaultdict(list)
        for j, (_, rows) in enumerate(group):
            for r in rows:
                by_tick[r["tick"]].append((j, r))
        for t in sorted(by_tick):
            cands, sample, flips = [], set(), {}
            for i, (j, r) in enumerate(by_tick[t]):
                key = DecisionKey(r["tick"], r["agent"], r["slot"])
                cands.append(Candidate(i, key, None, "", None, bool(r["forced"]), margin=r["margin"]))
                if r["forced"]:
                    continue
                # batch = 1: the main campaign's stream; batch > 1: one independent stream per counterfactual
                seed = calib_seed if batch == 1 else calib_seed * 1_000_003 + b0 + j + 1
                if noise.keyed_uniform("calib", seed, r["agent"], r["tick"], r["slot"]) < rho:
                    sample.add(i)
                    flips[i] = r["flip"]
            skip = pol.select(state, t, cands, sample, flips)
            calls += len(cands)
            skipped += len(skip)
            errors += sum(by_tick[t][i][1]["flip"] for i in skip)
    return {"saved": skipped / calls if calls else 0.0, "skipped": skipped,
            "error": errors / skipped if skipped else 0.0, "errors": errors}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-ticks", type=int, default=10)
    ap.add_argument("--t0", type=int, default=3)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--simulate", default=None,
                    help="comma list of workloads to simulate the bound on (default all; the oracle covers all)")
    args = ap.parse_args()
    data = load(pathlib.Path(args.labels))
    out = pathlib.Path(args.out)
    orows, srows = [], []
    for w, cfs in sorted(data.items()):
        o = {"workload": w, "counterfactuals": len(cfs), **oracle(cfs)}
        orows.append(o)
        print(f"{w}: {len(cfs)} cf, {o['computed']} calls, {o['eligible']} eligible, flip rate {o['flip_rate']:.3f}; "
              + " ".join(f"top{int(f * 100)}%={o[f'flip_top{int(f * 100)}']:.3f}" for f in TOPS))
        if args.simulate and w not in args.simulate.split(","):
            continue
        for batch in sorted({1, 5, 10, len(cfs)}):
            if batch > len(cfs):
                continue
            for variant in ("tick", "pooled"):
                for rho in (0.2, 0.5):
                    for alpha in (0.05, 0.1, 0.2):
                        s = simulate(cfs, batch, alpha, args.delta, rho, args.num_ticks, args.t0, variant)
                        srows.append({"workload": w, "batch": batch, "variant": variant, "rho": rho, "alpha": alpha, **s})
                        if s["skipped"]:
                            print(f"  batch={batch:3d} {variant:6s} rho={rho} alpha={alpha}: saved {s['saved']:.3f}, "
                                  f"error {s['error']:.3f} ({s['errors']}/{s['skipped']})")
    for name, rows in (("oracle.csv", orows), ("offline.csv", srows)):
        if rows:
            with open(out / name, "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
            print(f"wrote {out / name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
