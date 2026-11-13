"""GPU-hour estimate for a campaign matrix, from measured throughput.

Usage: python experiments/estimate.py --bench results/gpu_v100/bench_hf.json \
           --slice results/m4_gpu_dev/runs.csv --matrix configs/m6_matrix.yaml

Inputs, all measured:
* ``--bench``: prompts/s per workload and forward batch size (bench_backend.py);
  the best batch size per workload is used.
* ``--slice``: a campaign with a real model (run.py); per workload and policy,
  the fraction of decisions after t0 that were sent to the backend
  (``computed / (decisions_total - replayed)``). Fractions are taken from the
  dev model and applied to the matrix model: an assumption, printed with the
  estimate.
The matrix (YAML) lists workloads, sizes N, ticks T, intervention tick t0,
seeds, interventions per seed, policies and replications for the variance
experiment, and optionally approximate-mode runs (``approx``: workloads,
sizes, number of configurations). An audited approximate run makes about
the backend calls of the exact ``ucronia`` run (calibration + computed +
audit of the skipped), so each configuration is costed as one ``ucronia``
run. Backend time only: non-backend work is measured separately and is
small on GPU runs (see the slice's wall vs backend time).
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from collections import defaultdict

import yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--slice", required=True)
    ap.add_argument("--matrix", required=True)
    args = ap.parse_args()
    bench = json.loads(pathlib.Path(args.bench).read_text())
    best = {}
    for r in bench["rows"]:
        if r["prompts_per_s"] > best.get(r["workload"], (0, None))[0]:
            best[r["workload"]] = (r["prompts_per_s"], r["batch_size"])
    frac: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in csv.DictReader(open(args.slice)):
        post = int(r["decisions_total"]) - int(r["replayed"])
        if post:
            frac[(r["workload"], r["policy"])].append(int(r["computed"]) / post)
    frac_m = {k: sum(v) / len(v) for k, v in frac.items()}
    m = yaml.safe_load(pathlib.Path(args.matrix).read_text())
    total = 0.0
    print(f"model in bench: {bench['config']['backend']['model']}  (fractions from the slice's model)")
    for w, wm in m["workloads"].items():
        tput, bs = best.get(w, best.get(wm.get("throughput_as", w), (None, None)))
        if tput is None:
            print(f"{w}: no throughput measured (set throughput_as)"); continue
        wsec = 0.0
        for n in wm["sizes"]:
            T, t0 = m["num_ticks"], m["intervention_tick"]
            per_seed = n * T  # factual run
            for pol in wm.get("policies", m["policies"]):
                f = 1.0 if pol in ("full", "fork") else frac_m.get((w, pol), 1.0)
                post = n * (T - t0)
                calls = n * T if pol == "full" else f * post
                per_seed += m["interventions_per_seed"] * calls
            ap = m.get("approx", {})
            if w in ap.get("workloads", []) and n in ap.get("sizes", []):
                f = frac_m.get((w, "ucronia"), 1.0)
                per_seed += m["interventions_per_seed"] * ap["configs"] * f * n * (T - t0)
            secs = wm.get("seeds", m["seeds"]) * per_seed / tput
            wsec += secs
            print(f"{w:8} N={n:6}: {secs / 3600:7.1f} GPU-h  (best batch {bs}, {tput:.1f} prompts/s)")
        var = m.get("variance", {})
        if w in var.get("workloads", []):
            # per replication: factual, coupled counterfactual (ucronia), independent one (full)
            n, T, t0 = var["num_agents"], m["num_ticks"], m["intervention_tick"]
            fc = frac_m.get((w, "ucronia"), 1.0)
            secs = var["replications"] * (n * T + fc * n * (T - t0) + n * T) / tput
            wsec += secs
            print(f"{w:8} variance N={n}: {secs / 3600:5.1f} GPU-h  ({var['replications']} replications)")
        total += wsec
    print(f"TOTAL: {total / 3600:.1f} GPU-hours (backend time only)")


if __name__ == "__main__":
    main()
