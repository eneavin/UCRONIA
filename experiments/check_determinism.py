"""Backend determinism check.

Scores the same prompts (rendered from real workload decisions) at every
configured batch size, in the natural order and in shuffled orders, and
reports:
* max |Δ logprob| of every configuration against the reference (batch size
  1, natural order), and of a repeat of the reference (run-to-run noise);
  exact mode needs exactly 0.0;
* the fraction of Gumbel-max decisions that agree with the reference.
Writes results/determinism_<backend>.json (atomically). Run it on every new
GPU type, model, driver or vLLM version.

Usage: python experiments/check_determinism.py --config configs/backend_hf.yaml [--out results]

Prompts: for each workload, a factual run with the mock backend provides
states at several ticks; every decision of those states is prepared and
rendered exactly as the engine does. Workloads are taken round-robin until
``num_prompts`` prompts are collected.

Batch size b means: requests are submitted in chunks of b, and a backend
with a ``batch_size`` attribute (hf, ordinary batching) also runs each chunk
as one forward pass. With ``fixed_shapes`` the backend's own forward shape
is kept, and the check measures invariance to batch composition and order.

Adversarial prompts (``adversarial: {count: k, max_filler: m}``): k
real prompts are lengthened by 0..m filler paragraphs, so that the set
spans many padded-length buckets (the fixed-shape backend pads to a
multiple of ``pad_multiple``) and prompts of very different lengths share
a forward pass. The output reports the coverage actually reached: prompt
lengths in tokens, padded-length buckets, option counts.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import time

import yaml

from ucronia import canonical
from ucronia.backends import MockBackend, ScoringRequest, make_backend
from ucronia.context import ContextReader
from ucronia.decision import choose, labels_for, render_prompt
from ucronia.engine import run_factual
from ucronia.sims.registry import make
from ucronia.types import DecisionKey, RunConfig

from common import environment  # same directory

ROOT = pathlib.Path(__file__).resolve().parents[1]


def collect_prompts(chk: dict) -> list[tuple[str, ScoringRequest]]:
    per_workload = {}
    for name in chk.get("workloads", ["hello", "commute", "opinion"]):
        w = make(name, {"seed": chk.get("seed", 0), "num_agents": chk.get("num_agents", 30)})
        mock = MockBackend()
        ticks = chk.get("ticks", 3)
        fact = run_factual(w, mock, RunConfig(chk.get("seed", 0), ticks, mock.backend_id))
        items = []
        for t in range(ticks):
            view = fact.store.view_at(t)
            for a in w.agents():
                r = ContextReader(view)
                slots = w.slots(a, t, r)
                r.close()
                for slot in slots:
                    req = w.prepare(DecisionKey(t, a, slot), ContextReader(view))
                    items.append((name, ScoringRequest(render_prompt(req), labels_for(len(req.options)))))
        per_workload[name] = items
    out, i = [], 0
    n = chk.get("num_prompts", 64)
    while len(out) < n and any(i < len(v) for v in per_workload.values()):
        for items in per_workload.values():
            if i < len(items) and len(out) < n:
                out.append(items[i])
        i += 1
    return out


FILLER = ("Background note: this paragraph is context only and does not change the question. "
          "The simulation continues as before and the options below are the same. ")


def adversarial(items: list[tuple[str, ScoringRequest]], adv: dict, seed: int) -> list[tuple[str, ScoringRequest]]:
    rng = random.Random(seed)
    picks = [items[rng.randrange(len(items))] for _ in range(adv.get("count", 0))]
    out = []
    for i, (name, r) in enumerate(picks):
        k = i % (adv.get("max_filler", 8) + 1)
        out.append((f"{name}+filler{k}", ScoringRequest(FILLER * k + r.prompt, r.labels)))
    return out


def score_config(backend, reqs: list[ScoringRequest], bs: int, order: list[int]) -> tuple[list, float]:
    if hasattr(backend, "batch_size") and not getattr(backend, "fixed_shapes", False):
        backend.batch_size = bs  # ordinary batching: chunk = one forward pass
    shuffled = [reqs[i] for i in order]
    t0 = time.perf_counter()
    res = []
    for i in range(0, len(shuffled), bs):
        res += backend.score(shuffled[i : i + bs])
    dt = time.perf_counter() - t0
    back = [None] * len(reqs)
    for pos, i in enumerate(order):
        back[i] = res[pos]
    return back, dt


def decisions(results, reqs) -> list[str]:
    return [
        choose(dict(zip(r.labels, res.logprobs)), 0, i, 0, "determinism-check")
        for i, (r, res) in enumerate(zip(reqs, results))
    ]


def compare(ref, got, ref_dec, reqs) -> dict:
    deltas = [abs(a - b) for x, y in zip(ref, got) for a, b in zip(x.logprobs, y.logprobs)]
    dec = decisions(got, reqs)
    return {
        "max_abs_delta_logprob": max(deltas),
        "bit_identical_prompts": sum(x.logprobs == y.logprobs for x, y in zip(ref, got)) / len(ref),
        "decision_agreement": sum(a == b for a, b in zip(ref_dec, dec)) / len(dec),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
    chk = cfg.get("determinism_check", {})
    config_hash = canonical.hexdigest(cfg, size=8)

    t_start = time.perf_counter()
    items = collect_prompts(chk)
    items += adversarial(items, chk.get("adversarial", {}), chk.get("seed", 0))
    reqs = [r for _, r in items]
    backend = make_backend(cfg["backend"])
    env = environment(backend)  # recorded before scoring: commit and dirty flag of the code that runs
    print(f"{len(reqs)} prompts, backend {backend.backend_id}", flush=True)

    ref, ref_dt = score_config(backend, reqs, 1, list(range(len(reqs))))
    ref_dec = decisions(ref, reqs)
    repeat, _ = score_config(backend, reqs, 1, list(range(len(reqs))))
    runs = [{"batch_size": 1, "order": "natural", "repeat": True, "seconds": None, **compare(ref, repeat, ref_dec, reqs)}]
    print("repeat of reference:", runs[-1], flush=True)
    rng = random.Random(chk.get("seed", 0))
    for bs in chk.get("batch_sizes", [1, 8, 64]):
        for s in range(chk.get("shuffles", 3) + 1):
            order = list(range(len(reqs)))
            if s:
                rng.shuffle(order)
            if bs == 1 and s == 0:
                continue  # this is the reference
            got, dt = score_config(backend, reqs, bs, order)
            runs.append({"batch_size": bs, "order": "natural" if s == 0 else f"shuffle{s}", "repeat": False,
                         "seconds": dt, **compare(ref, got, ref_dec, reqs)})
            print(runs[-1], flush=True)

    pad = cfg["backend"].get("pad_multiple") or 1
    tokens = [x.prompt_tokens for x in ref]
    coverage = {
        "prompt_tokens_min": min(tokens), "prompt_tokens_max": max(tokens),
        "padded_length_buckets": len({-(-t // pad) for t in tokens}),
        "option_counts": sorted({len(r.labels) for r in reqs}),
        "chunk_sizes": chk.get("batch_sizes", [1, 8, 64]), "orders_per_size": chk.get("shuffles", 3) + 1,
    }
    summary = {
        "max_abs_delta_logprob": max(r["max_abs_delta_logprob"] for r in runs),
        "min_decision_agreement": min(r["decision_agreement"] for r in runs),
        "bit_identical": all(r["max_abs_delta_logprob"] == 0.0 for r in runs),
    }
    out = {
        "config": cfg, "config_hash": config_hash, "environment": env,
        "num_prompts": len(reqs), "prompts_per_workload": {n: sum(1 for m, _ in items if m == n) for n in dict.fromkeys(m for m, _ in items)},
        "reference_seconds": ref_dt, "runs": runs, "coverage": coverage, "summary": summary,
        "duration_seconds": time.perf_counter() - t_start,
    }
    kind = cfg["backend"]["kind"]
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"determinism_{kind}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2, default=list))
    tmp.replace(path)
    print("summary:", summary)
    print("wrote", path)


if __name__ == "__main__":
    main()
