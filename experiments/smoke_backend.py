"""Smoke run of a workload on a real backend (M2).

Runs the factual simulation twice in debug mode and checks that the two
decision logs and final states are identical, then writes one JSON per
workload with the run metrics, the choice distribution and the environment:
results/smoke_<backend>_<workload>.json (atomically; skipped if it exists,
unless --force).

Usage: python experiments/smoke_backend.py --config configs/backend_hf.yaml \
           --workloads commute,opinion --agents 50 --ticks 4
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from collections import Counter

import yaml

from ucronia import canonical
from ucronia.backends import make_backend
from ucronia.engine import run_factual
from ucronia.sims.registry import make
from ucronia.types import RunConfig

from common import environment  # same directory

ROOT = pathlib.Path(__file__).resolve().parents[1]


def state_digest(res) -> str:
    return canonical.hexdigest([
        (t, [(k, dict(r)) for k, r in res.store.view().scan(t)]) for t in res.store.tables
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--workloads", default="commute,opinion")
    ap.add_argument("--agents", type=int, default=50)
    ap.add_argument("--ticks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
    kind = cfg["backend"]["kind"]
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = make_backend(cfg["backend"])
    env = environment(backend)  # recorded before running: commit and dirty flag of the code that runs
    for name in args.workloads.split(","):
        path = out_dir / f"smoke_{kind}_{name}.json"
        if path.exists() and not args.force:
            print("exists, skipping:", path)
            continue
        params = {"seed": args.seed, "num_agents": args.agents}
        rc = RunConfig(args.seed, args.ticks, backend.backend_id, params)
        t0 = time.perf_counter()
        a = run_factual(make(name, params), backend, rc, debug=True)
        b = run_factual(make(name, params), backend, rc)
        same = a.log.semantic_equal(b.log) and state_digest(a) == state_digest(b)
        out = {
            "workload": name, "params": params, "num_ticks": args.ticks, "run_seed": args.seed,
            "config": cfg, "config_hash": canonical.hexdigest(
                {"cfg": cfg, "workload": name, "params": params, "ticks": args.ticks}, size=8),
            "two_runs_identical": same,
            "metrics": a.metrics.as_row(),
            "choices": dict(sorted(Counter(r.choice for r in a.log).items())),
            "mean_option_count": sum(len(r.option_ids) for r in a.log) / len(a.log),
            "environment": env,
            "duration_seconds": time.perf_counter() - t0,
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=2))
        tmp.replace(path)
        print(f"{name}: identical={same} decisions={len(a.log)} "
              f"backend_s={a.metrics.backend_time_s:.1f} wall_s={a.metrics.wall_time_s:.1f} -> {path}")


if __name__ == "__main__":
    main()
