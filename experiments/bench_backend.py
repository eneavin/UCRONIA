"""Backend throughput vs forward batch size (M4: GPU-hour estimate for M6).

Usage: python experiments/bench_backend.py --config configs/backend_hf_gpu.yaml \
           --batch-sizes 8,16,32,64 [--num-prompts 512] [--out results/gpu_v100]

Prompts are rendered from real workload decisions (as in
check_determinism.py), one workload at a time so that prompt lengths are
those of that workload. For every forward batch size it loads nothing new:
the backend's ``batch_size`` is changed in place (hf with fixed shapes: the
shape is part of backend_id, so scores differ across sizes but each size is
deterministic). Reports prompts/s per workload and batch size, and peak GPU
memory. Writes results/.../bench_<backend>.json atomically.
"""

from __future__ import annotations

import argparse
import pathlib
import time

import yaml

from ucronia import canonical
from ucronia.backends import make_backend

from check_determinism import collect_prompts  # same directory
from common import ROOT, environment, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--batch-sizes", default="8,16,32,64")
    ap.add_argument("--num-prompts", type=int, default=512)
    ap.add_argument("--workloads", default="commute,opinion,market,hello")
    ap.add_argument("--num-agents", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
    backend = make_backend(cfg["backend"])
    env = environment(backend)
    try:
        import torch
    except ImportError:
        torch = None
    rows = []
    for w in args.workloads.split(","):
        items = collect_prompts({"workloads": [w], "num_agents": args.num_agents, "ticks": 3,
                                 "num_prompts": args.num_prompts, "seed": 0})
        reqs = [r for _, r in items]
        for bs in [int(x) for x in args.batch_sizes.split(",")]:
            backend.batch_size = bs
            backend.score(reqs[: bs])  # warm-up for this shape
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            res = backend.score(reqs)
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            row = {"workload": w, "batch_size": bs, "prompts": len(reqs), "seconds": dt,
                   "prompts_per_s": len(reqs) / dt,
                   "mean_prompt_tokens": sum(r.prompt_tokens for r in res) / len(res),
                   "peak_gpu_mem_gib": (torch.cuda.max_memory_allocated() / 2**30
                                        if torch is not None and torch.cuda.is_available() else None)}
            rows.append(row)
            print(row, flush=True)
    out = pathlib.Path(args.out)
    write_json(out / f"bench_{cfg['backend']['kind']}.json", {
        "config": cfg, "config_hash": canonical.hexdigest(cfg, size=8), "args": vars(args),
        "environment": env, "rows": rows,
    })
    print("wrote", out / f"bench_{cfg['backend']['kind']}.json")


if __name__ == "__main__":
    main()
