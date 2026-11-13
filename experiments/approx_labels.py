"""Per-candidate labels for approximate mode.

For every counterfactual of a config (exact ``ucronia`` policies only), run
an approximate policy that calibrates *every* candidate and skips none
(``alpha = 0``, ``rho = 1``): the run is the exact ucronia run, and each
non-forced candidate decision gets its features and its label (1 if the
recomputed choice differs from the factual one). Forced candidates are
recorded too, without a label.

Output, one CSV per counterfactual (resumable, keyed like run.py jobs):
``<out>/<name>/labels/<key>.csv`` plus ``<key>.json`` (spec, environment,
metrics). ``approx_offline.py`` reads them.

    python experiments/approx_labels.py --config configs/m6/s7_labels.yaml --out results/m6_labels \
        --require-gpu "NVIDIA A30"
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
import time

import yaml

from ucronia.engine import ApproxPolicy
from ucronia.engine.executor import execute
from ucronia.sims.registry import make

from common import write_json  # same directory
from run import Runner, key_of  # same directory

FIELDS = ("tick", "agent", "slot", "forced", "margin", "dirty_hits", "edit", "jumps", "flip")


class LabelPolicy(ApproxPolicy):
    """Calibrates every candidate, skips nothing, records (features, label)."""

    def __init__(self) -> None:
        super().__init__(alpha=0.0, rho=1.0, score="margin")
        self.name = "approx_labels"
        self.rows: list[dict] = []

    def select(self, state, t, cands, sample, flips):
        for c in cands:
            self.rows.append({"tick": t, "agent": c.key.agent, "slot": c.key.slot, "forced": int(c.forced),
                              "margin": c.margin, "dirty_hits": c.dirty_hits, "edit": c.edit, "jumps": c.jumps,
                              "flip": "" if c.forced else flips[c.idx]})
        return super().select(state, t, cands, sample, flips)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, help="output root (labels go to <out>/<name>/labels)")
    ap.add_argument("--data", default=os.environ.get("UCRONIA_DATA", str(pathlib.Path.home() / "ucronia_data")))
    ap.add_argument("--require-gpu", default=None,
                    help="abort unless this is the GPU (the factual runs reused from data/<name> were made on it)")
    args = ap.parse_args()
    cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
    runner = Runner(cfg, pathlib.Path(args.out), pathlib.Path(args.data))  # data/<name> holds the factual runs
    gpus = runner.env.get("gpu") or []
    if args.require_gpu and gpus != [args.require_gpu]:
        raise SystemExit(f"GPU is {gpus}, not {args.require_gpu!r}: scores are bit-identical only on the same GPU")
    out = pathlib.Path(args.out) / cfg["name"] / "labels"
    out.mkdir(parents=True, exist_ok=True)
    done = skipped = 0
    for key, spec in runner.cf_jobs():
        if spec["policy"] != "ucronia" or "policy_params" in spec:
            continue
        if (out / f"{key}.json").exists():
            skipped += 1
            continue
        t_job = time.perf_counter()
        sim = spec.get("sim", spec["workload"])
        w = make(sim, spec["params"])
        fact, _ = runner.factual(sim, spec["params"], spec["seed"])
        iv = runner.intervention(w, spec["seed"], spec["intervention"], spec["tick"])
        pol = LabelPolicy()
        res = execute(w, runner.backend, fact.config, pol, [iv], fact, exact=False)
        with open(out / f"{key}.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=FIELDS)
            wr.writeheader()
            wr.writerows(pol.rows)
        write_json(out / f"{key}.json", {"key": key, "spec": spec, "label": iv.label,
                                         "metrics": res.metrics.as_row(), "environment": runner.env,
                                         "job_seconds": time.perf_counter() - t_job})
        done += 1
        print(f"[{done}] labels {spec['workload']} N={spec['num_agents']} seed={spec['seed']} "
              f"iv={spec['intervention']} {len(pol.rows)} candidates {time.perf_counter() - t_job:.1f}s", flush=True)
    print(f"label jobs run: {done}, skipped (already done): {skipped}")
    write_json(pathlib.Path(args.out) / cfg["name"] / "config.json", {"config": cfg, "config_hash": key_of(cfg)})


if __name__ == "__main__":
    main()
