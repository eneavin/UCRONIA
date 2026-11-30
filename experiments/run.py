"""Experiment driver: resumable and idempotent.

Usage: python experiments/run.py --config configs/cpu_mock.yaml [--only cf,variance] [--dry-run]

Experiments
-----------
1. speedup    – fraction of decisions recomputed / prepared and wall time vs
                coupling structure, intervention kind and N.
2. cutoffs    – breakdown: reused_clean vs reused_hash vs computed vs
                early_cutoff, and per-tick affected-set curves.
3. baselines  – full vs fork vs prompt_cache vs ucronia: backend calls AND
                non-backend work (prepare_calls, state_reads, wall time).
4. variance   – CI width of an effect estimate over R replications with
                coupled noise (same run_seed) vs independent noise.
Experiments 1–3 are views of the same jobs ("cf" jobs); 4 has its own
("variance" jobs). experiments/plots.py turns the CSVs into figures.

Jobs and resumption
----------------------------------
* A job is keyed by a hash of everything that determines its result
  (backend id, workload, params, N, seeds, ticks, intervention, policy).
  Its result is ``results/<name>/jobs/<key>.json``, written atomically; a
  job whose file exists is skipped, so re-running the same command resumes.
* A policy is a name (``ucronia``) or, for approximate mode, a mapping
  ``{approx: {alpha: 0.1, variant: tick, score: margin}}`` or
  ``{semantic_cache: {theta: 0.9}}``; these run with ``exact=False`` and an
  audit pass (local errors), and are excluded from the cross-policy answer
  check. Specs then carry ``policy_params``.
* A workload entry may name its simulation with ``workload:`` (e.g.
  ``memory_m50: {workload: memory, params: {memory_size: 50}}``), so one
  simulation can appear with several parameter sets; the entry name labels
  the rows. Specs then carry ``sim``; entries without it keep their keys.
* Factual runs are pickled to ``$UCRONIA_DATA/<name>/factual/<key>.pkl`` and
  reused by every job that needs them.
* With ``checkpoint_every_tick: true`` (the default; use it for real-model
  runs) every simulation checkpoints after each tick to
  ``$UCRONIA_DATA/<name>/ckpt/<key>.pkl`` (engine ``checkpoint=``), so a
  killed job resumes from its last completed tick. Checkpoint time is
  reported separately and excluded from ``wall_time_s``.
* At the end the job files are aggregated into ``runs.csv``, ``curves.csv``
  and ``variance.csv`` (rebuilt from scratch every time: idempotent).

Every number reported must come from these CSVs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import random
import time
from typing import Iterator

import yaml

from ucronia import canonical, persist
from ucronia.backends import make_backend
from ucronia.engine import POLICIES, ApproxPolicy, SemanticCachePolicy
from ucronia.engine.executor import execute
from ucronia.engine.policies import FullPolicy
from ucronia.queries import run_sql
from ucronia.sims.registry import make
from ucronia.types import RunConfig

from common import ROOT, environment, write_json  # same directory

CF_EXPERIMENTS = {"speedup", "cutoffs", "baselines", "cf"}


def key_of(obj) -> str:
    return canonical.hexdigest(obj, size=8)


TRACE_FIELDS = ("keys", "prompt_hash", "options", "logprobs", "choice", "writes", "state")


def rescore_check(fact, res, t0: int) -> dict:
    """Backend determinism at campaign scale: the full re-run scores every
    decision from t0 on in batches whose composition differs from the
    factual run's. Every decision whose prompt is unchanged (same hash) must
    get bit-identical log-probabilities."""
    same = lp = ch = 0
    for r in res.log:
        if r.key.tick < t0:
            continue
        f = fact.log.get(r.key)
        if f is not None and f.prompt_hash == r.prompt_hash and tuple(f.option_ids) == tuple(r.option_ids):
            same += 1
            lp += tuple(f.logprobs) != tuple(r.logprobs)
            ch += f.choice != r.choice
    return {"same_prompt": same, "logprob_mismatch": lp, "choice_mismatch": ch}


class Runner:
    def __init__(self, cfg: dict, out: pathlib.Path, data: pathlib.Path, dry_run: bool = False) -> None:
        self.cfg = cfg
        self.name = cfg["name"]
        self.out = out / self.name
        self.data = data / self.name
        # factual runs may be shared with an earlier campaign (same backend, workloads, ticks)
        self.factual_data = data / cfg.get("factual_from", self.name)
        self.trace = bool(cfg.get("trace", False))
        self.reuse_audit = float(cfg.get("reuse_audit", 0.0))
        self.dry_run = dry_run
        self.debug = bool(cfg.get("debug", False))
        self.checkpoints = bool(cfg.get("checkpoint_every_tick", True))
        self.backend = None if dry_run else make_backend(cfg["backend"])
        self.backend_id = None if dry_run else self.backend.backend_id
        self.env = None if dry_run else environment(self.backend)
        self.ticks = cfg["run"]["num_ticks"]
        self._factual_cache: dict[str, object] = {}
        self.done = self.skipped = 0

    # ---- job plumbing ------------------------------------------------------

    def job_path(self, key: str) -> pathlib.Path:
        return self.out / "jobs" / f"{key}.json"

    def ckpt(self, key: str) -> str | None:
        if not self.checkpoints:
            return None
        p = self.data / "ckpt" / f"{key}.pkl"
        p.parent.mkdir(parents=True, exist_ok=True)
        return str(p)

    def run_job(self, key: str, spec: dict, fn) -> None:
        path = self.job_path(key)
        if path.exists():
            self.skipped += 1
            return
        if self.dry_run:
            print("would run", spec)
            self.done += 1
            return
        t0 = time.perf_counter()
        result = fn()
        write_json(path, {"key": key, "spec": spec, "result": result, "environment": self.env,
                          "job_seconds": time.perf_counter() - t0})
        self.done += 1
        print(f"[{self.done}] {spec['kind']} {spec.get('workload')} N={spec.get('num_agents')} "
              f"{spec.get('policy', '')} {time.perf_counter() - t0:.1f}s", flush=True)

    def sim(self, entry: str) -> dict:
        """``{"sim": name}`` when a workload entry is an alias, else ``{}``."""
        real = self.cfg["workloads"][entry].get("workload", entry)
        return {} if real == entry else {"sim": real}

    def factual(self, workload: str, params: dict, seed: int):
        """The factual run (cached in memory and on disk) and its key."""
        fkey = key_of(("factual", self.cfg["backend"], workload, params, seed, self.ticks))
        if fkey in self._factual_cache:
            return self._factual_cache[fkey], fkey
        path = self.factual_data / "factual" / f"{fkey}.pkl"
        if path.exists():
            res = persist.load(path)
        else:
            w = make(workload, params)  # workload = simulation name here
            res = execute(w, self.backend, RunConfig(seed, self.ticks, self.backend_id, params), FullPolicy(),
                          debug=self.debug, checkpoint=self.ckpt(fkey))
            persist.save(res, path)
        self._factual_cache = {fkey: res}  # keep one factual run in memory
        return res, fkey

    # ---- cf jobs (experiments 1–3) --------------------------------------------

    def cf_jobs(self) -> Iterator[tuple[str, dict]]:
        jobs = list(self._cf_jobs())
        if self.cfg.get("interventions_first"):
            # intervention index outermost: a run stopped early has covered every
            # workload and seed for the first interventions (keys are unchanged)
            jobs.sort(key=lambda kj: (kj[1]["intervention"], kj[1]["seed"]))
        return iter(jobs)

    def _cf_jobs(self) -> Iterator[tuple[str, dict]]:
        iv_cfg = self.cfg["interventions"]
        for workload, wcfg in self.cfg["workloads"].items():
            for n in wcfg.get("sizes", [wcfg.get("params", {}).get("num_agents", 50)]):
                for seed in self.cfg["run"]["seeds"]:
                    params = {**wcfg.get("params", {}), "num_agents": n, "seed": seed}
                    for i in range(iv_cfg["per_run"]):
                        for policy in self.cfg["policies"]:
                            extra = {}
                            if isinstance(policy, dict):
                                (policy, pp), = policy.items()
                                extra = {"policy_params": dict(pp or {})}
                            spec = {"kind": "cf", "workload": workload, "num_agents": n, "seed": seed,
                                    "params": params, "intervention": i, "tick": iv_cfg["tick"],
                                    "policy": policy, "query": wcfg.get("query"), **self.sim(workload), **extra}
                            yield key_of((self.cfg["backend"], self.ticks, spec)), spec

    def intervention(self, w, seed: int, i: int, tick: int):
        return w.sample_intervention(random.Random(key_of(("iv", seed, i))), tick)

    def run_cf(self, spec: dict) -> dict:
        sim = spec.get("sim", spec["workload"])
        w = make(sim, spec["params"])
        fact, fkey = self.factual(sim, spec["params"], spec["seed"])
        iv = self.intervention(w, spec["seed"], spec["intervention"], spec["tick"])
        pp = spec.get("policy_params")
        if pp is None:
            pol = POLICIES[spec["policy"]]()
            res = execute(w, self.backend, fact.config, pol, [iv], fact if pol.needs_factual else None,
                          debug=self.debug, checkpoint=self.ckpt(key_of(("cf", fkey, spec))), trace=self.trace,
                          reuse_audit=self.reuse_audit if pol.reuse_hash or pol.reuse_clean else 0.0)
        else:
            pol = {"approx": ApproxPolicy, "semantic_cache": SemanticCachePolicy}[spec["policy"]](**pp)
            res = execute(w, self.backend, fact.config, pol, [iv], fact, exact=False, audit=True,
                          debug=self.debug, checkpoint=self.ckpt(key_of(("cf", fkey, spec))))
        q = spec.get("query")
        return {
            "label": iv.label, "kind": iv.label.split()[0], "n_writes": len(iv.writes),
            "metrics": res.metrics.as_row(),
            "dirty_per_tick": dict(res.metrics.dirty_size_per_tick),
            "recomputed_per_tick": dict(res.metrics.recomputed_agents_per_tick),
            "decisions_per_tick": {t: len(res.log.at_tick(t)) for t in range(self.ticks)},
            "factual_metrics": fact.metrics.as_row(),
            "q_fact": run_sql(fact, w.queries()[q])[0][0] if q else None,
            "q_cf": run_sql(res, w.queries()[q])[0][0] if q else None,
            "equal_to_factual_log": res.log.semantic_equal(fact.log),
            **({"trace": res.trace} if self.trace else {}),
            **({"rescore": rescore_check(fact, res, spec["tick"])} if self.trace and spec["policy"] == "full" else {}),
        }

    # ---- variance jobs (experiment 4) ------------------------------------------

    def variance_jobs(self) -> Iterator[tuple[str, dict]]:
        v = self.cfg.get("variance")
        if not v:
            return
        seeds = v.get("intervention_seeds", [v.get("intervention_seed", 0)])
        for workload in v["workloads"]:
            wcfg = self.cfg["workloads"][workload]
            for iv_seed in seeds:
                for r in range(v["replications"]):
                    for mode in ("coupled", "independent"):
                        seed = v.get("seed_base", 1000) + r
                        params = {**wcfg.get("params", {}), "num_agents": v["num_agents"], "seed": v.get("workload_seed", 0)}
                        spec = {"kind": "variance", "workload": workload, "num_agents": v["num_agents"], "replication": r,
                                "mode": mode, "run_seed": seed, "params": params, "tick": v["tick"],
                                "intervention_seed": iv_seed, "query": wcfg["query"], **self.sim(workload)}
                        yield key_of((self.cfg["backend"], self.ticks, spec)), spec

    def run_variance(self, spec: dict) -> dict:
        """Effect of one fixed intervention on Q. The workload (initial state)
        is fixed; only the noise changes across replications. Coupled: the
        counterfactual reuses the factual seed (ucronia). Independent: it is a
        full run with an unrelated seed."""
        sim = spec.get("sim", spec["workload"])
        w = make(sim, spec["params"])
        fact, fkey = self.factual(sim, spec["params"], spec["run_seed"])
        iv = w.sample_intervention(random.Random(spec["intervention_seed"]), spec["tick"])
        ck = self.ckpt(key_of(("var", fkey, spec)))
        if spec["mode"] == "coupled":
            res = execute(w, self.backend, fact.config, POLICIES["ucronia"](), [iv], fact, debug=self.debug, checkpoint=ck)
        else:
            other = RunConfig(spec["run_seed"] + 1_000_000, self.ticks, self.backend_id, spec["params"])
            res = execute(w, self.backend, other, FullPolicy(), [iv], None, debug=self.debug, checkpoint=ck)
        sql = w.queries()[spec["query"]]
        qf, qc = run_sql(fact, sql)[0][0], run_sql(res, sql)[0][0]
        return {"label": iv.label, "q_fact": qf, "q_cf": qc, "effect": None if qf is None or qc is None else qc - qf,
                "metrics": res.metrics.as_row()}

    # ---- aggregation -----------------------------------------------------------

    @staticmethod
    def trajectories(jobs: list[dict]) -> list[dict]:
        """Differential check of whole trajectories (config ``trace: true``):
        for every counterfactual and every exact policy, the ticks whose
        digest differs from the full re-run's, per category. One row per
        (counterfactual, policy); the full re-run's row carries the backend
        determinism check (``rescore_check``)."""
        by_cf: dict[tuple, dict[str, dict]] = {}
        for j in jobs:
            s, r = j["spec"], j["result"]
            if s["kind"] != "cf" or "trace" not in r or "policy_params" in s:
                continue
            cf = (s["workload"], s["num_agents"], s["seed"], s["intervention"])
            by_cf.setdefault(cf, {})[s["policy"]] = r
        rows = []
        for cf, pols in sorted(by_cf.items()):
            ref = pols.get("full")
            for pol, r in sorted(pols.items()):
                row = {"workload": cf[0], "num_agents": cf[1], "seed": cf[2], "intervention": cf[3], "policy": pol}
                if pol != "full" and ref is not None:
                    ticks = sorted(set(r["trace"]) & set(ref["trace"]), key=int)
                    row["ticks_compared"] = len(ticks)
                    for f in TRACE_FIELDS:
                        row[f"mismatch_{f}"] = sum(r["trace"][t][f] != ref["trace"][t][f] for t in ticks)
                    # decisions of the compared ticks (t >= t0; earlier ticks are copied from F)
                    row["decisions_compared"] = sum(int(r["decisions_per_tick"][t]) for t in ticks)
                for k in ("reuse_audited", "reuse_audit_prompt_mismatch", "reuse_audit_score_mismatch",
                          "hash_collisions", "verify_prepare_calls"):
                    row[k] = r["metrics"].get(k, 0)
                rs = r.get("rescore", {})
                row["rescored_same_prompt"] = rs.get("same_prompt", "")
                row["rescore_logprob_mismatch"] = rs.get("logprob_mismatch", "")
                row["rescore_choice_mismatch"] = rs.get("choice_mismatch", "")
                rows.append(row)
        # one header for all rows
        cols = list(dict.fromkeys(k for row in rows for k in row))
        return [{c: row.get(c, "") for c in cols} for row in rows]

    def aggregate(self) -> None:
        jobs = [json.loads(p.read_text()) for p in sorted((self.out / "jobs").glob("*.json"))]
        runs, curves, var = [], [], []
        for j in jobs:
            s, r = j["spec"], j["result"]
            if s["kind"] == "cf":
                coupling = make(s.get("sim", s["workload"]), s["params"]).coupling
                runs.append({"workload": s["workload"], "coupling": coupling, "num_agents": s["num_agents"],
                             "seed": s["seed"], "intervention": s["intervention"], "tick": s["tick"],
                             "label": r["label"], "kind": r["kind"], "n_writes": r["n_writes"], "policy": s["policy"],
                             "policy_params": json.dumps(s.get("policy_params"), sort_keys=True) if "policy_params" in s else "",
                             **r["metrics"], "q_fact": r["q_fact"], "q_cf": r["q_cf"], "key": j["key"]})
                if s["policy"] == "ucronia" and "policy_params" not in s:
                    for t in sorted(r["decisions_per_tick"], key=int):
                        curves.append({"workload": s["workload"], "coupling": coupling, "num_agents": s["num_agents"],
                                       "seed": s["seed"], "intervention": s["intervention"], "kind": r["kind"],
                                       "tick": int(t), "decisions": r["decisions_per_tick"][t],
                                       "dirty": r["dirty_per_tick"].get(t, r["dirty_per_tick"].get(str(t), 0)),
                                       "recomputed_agents": r["recomputed_per_tick"].get(t, r["recomputed_per_tick"].get(str(t), 0))})
            elif s["kind"] == "variance":
                var.append({"workload": s["workload"], "num_agents": s["num_agents"],
                            "intervention_seed": s["intervention_seed"], "replication": s["replication"],
                            "mode": s["mode"], "label": r["label"], "q_fact": r["q_fact"], "q_cf": r["q_cf"],
                            "effect": r["effect"], "computed": r["metrics"]["computed"]})
        traj = self.trajectories(jobs)
        # Sanity check of the invariant on the campaign itself: all policies give the same answer.
        answers: dict[tuple, set] = {}
        for row in runs:
            if row["policy_params"]:
                continue  # approximate answers may differ by design
            answers.setdefault((row["workload"], row["num_agents"], row["seed"], row["intervention"]), set()).add(repr(row["q_cf"]))
        bad = [k for k, v in answers.items() if len(v) > 1]
        if bad:
            raise SystemExit(f"policies disagree on the counterfactual answer for {bad[:5]}")
        for name, rows in (("runs.csv", runs), ("curves.csv", curves), ("variance.csv", var), ("trajectory.csv", traj)):
            if not rows:
                continue
            path = self.out / name
            tmp = path.with_suffix(".csv.tmp")
            with open(tmp, "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
            os.replace(tmp, path)
            print(f"wrote {path} ({len(rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", default="cf,variance", help="comma list: cf (= speedup,cutoffs,baselines), variance")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--data", default=os.environ.get("UCRONIA_DATA", str(pathlib.Path.home() / "ucronia_data")))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true", help="rebuild the CSVs from the job files present, run nothing")
    args = ap.parse_args()
    cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
    only = set(args.only.split(","))
    runner = Runner(cfg, pathlib.Path(args.out), pathlib.Path(args.data), args.dry_run or args.aggregate_only)
    if args.aggregate_only:
        runner.aggregate()
        return
    if only & CF_EXPERIMENTS:
        for key, spec in runner.cf_jobs():
            runner.run_job(key, spec, lambda spec=spec: runner.run_cf(spec))
    if "variance" in only:
        for key, spec in runner.variance_jobs():
            runner.run_job(key, spec, lambda spec=spec: runner.run_variance(spec))
    print(f"jobs run: {runner.done}, skipped (already done): {runner.skipped}")
    if not args.dry_run:
        write_json(runner.out / "config.json", {"config": cfg, "config_hash": key_of(cfg)})
        runner.aggregate()


if __name__ == "__main__":
    main()
