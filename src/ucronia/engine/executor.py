"""The tick loop shared by all engines. Implemented in M1 (factual / full) and M3 (counterfactual).

Algorithm (one run)
-------------------
Inputs: workload W, backend B, RunConfig (run_seed, num_ticks), policy P,
interventions Δ (empty for a factual run), and for counterfactual policies the
factual RunResult F.

    if P.needs_factual: store <- F.store.fork_at(t0); copy F.log for ticks < t0
    else:               store <- StateStore(W.tables()); store.load(W.initial_rows())
    D <- ∅
    for t in range(t_start, num_ticks):
        apply interventions scheduled at t           (store.apply, collect keys)
        if counterfactual: D <- dirty.advance(D, changed keys, store.view(), F.store.view_at(t))
        for agent in W.agents():                     (sorted)
            # schedule: reuse F's slot list iff F's schedule read-set is clean
            if P allows reuse and not D.intersects(F.log.schedule_reads(t, agent)):
                  slots <- F's slots at (t, agent); schedule_read_set <- F's
            else: reader <- ContextReader(store.view()); slots <- W.slots(agent, t, reader)
                  schedule_read_set <- reader.close()
            for slot in slots:
                # REUSE_CLEAN: F has this key and its slot read-set is clean
                if P allows reuse and F has key and not D.intersects(F record.read_set):
                    reuse F's record unchanged (read-set inherited); continue
                reader <- ContextReader(store.view())
                request <- W.prepare(DecisionKey(t, agent, slot), reader)
                read_set <- reader.close() ∪ schedule_read_set
                prompt <- render_prompt(request); h <- prompt_hash(B.backend_id, prompt, ids)
                if REUSE_HASH applies (F has the same key and hash): reuse F's scores/choice,
                    but record the *new* read-set (reads may differ, prompt does not)
                else: enqueue ScoringRequest
        score all enqueued requests in ONE backend batch (batching is free
        because scores are batch-invariant and noise is order-independent)
        choice <- decision.choose(logprobs, run_seed, agent, t, slot) for each
        append DecisionRecords (sorted by DecisionKey)
        writes <- W.transition(t, decisions sorted by key, store.view())
        changed <- store.apply(t, writes)
    return RunResult(store, log, metrics)

Debug mode (``debug=True``): hash the workload object before/after each tick
(no mutation), run every transition twice, assert option ids are stable
strings, re-run ``slots``/``prepare`` on a view restricted to the recorded
read-set, and for *every* REUSE_CLEAN decision re-run
``prepare`` on the counterfactual state and assert the prompt hash equals the
factual one (Theorem 1, checked online).

Counterfactual policies require the factual ``run_seed`` (coupled noise): a
reused choice is only valid under the same noise. Independent-noise
counterfactuals are ``full`` runs with another seed.

Exact mode refuses backends with ``deterministic == False``.
"""

from __future__ import annotations

import os
import pickle
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

from .. import canonical, persist
from ..backends.base import ScoringBackend, ScoringRequest
from ..context import ContextReader
from ..decision import choose, labels_for, prompt_hash, render_prompt
from ..log import DecisionLog
from ..metrics import RunMetrics
from ..sims.base import Workload
from ..state import StateStore, StateView
from ..types import (
    DecisionKey,
    DecisionRecord,
    Intervention,
    Key,
    Origin,
    PartitionRead,
    PointRead,
    ReadSet,
    Row,
    RunConfig,
    TableSpec,
    TupleRef,
    Write,
)
from . import approx
from .dirty import DirtySet, advance
from .policies import Policy


class ReadSetViolation(AssertionError):
    """Debug mode: a workload's decision does not depend only on its recorded reads."""


@dataclass
class RunResult:
    config: RunConfig
    policy: str
    store: StateStore
    log: DecisionLog
    metrics: RunMetrics = field(default_factory=RunMetrics)
    interventions: tuple[Intervention, ...] = ()


def execute(
    workload: Workload,
    backend: ScoringBackend,
    config: RunConfig,
    policy: Policy,
    interventions: Sequence[Intervention] = (),
    factual: RunResult | None = None,
    *,
    exact: bool = True,
    debug: bool = False,
    checkpoint: str | None = None,
    audit: bool = False,
) -> RunResult:
    """Run one simulation. With ``checkpoint`` (a file path), the loop state
    is saved atomically after every tick and an interrupted run with the same
    inputs resumes from its last completed tick; the file is removed when the
    run completes. Resuming gives the same result as an uninterrupted run
    (every tick is a deterministic function of the saved state).

    Approximate policies (``policy.approx``, engine/approx.py, D22) need
    ``exact=False``. With ``audit=True`` every skipped decision is also scored
    (not used by the run) to count local errors; that time is excluded from
    ``wall_time_s``."""
    is_approx = getattr(policy, "approx", False)
    if is_approx and exact:
        raise ValueError(f"policy {policy.name!r} is approximate: call execute(..., exact=False)")
    if exact and not backend.deterministic:
        raise ValueError(f"exact mode needs a deterministic backend, got {backend.backend_id}")
    interventions = tuple(interventions)
    by_tick: dict[int, list[Intervention]] = defaultdict(list)
    for iv in interventions:
        if not 0 <= iv.tick < config.num_ticks:
            raise ValueError(f"intervention at tick {iv.tick} outside [0, {config.num_ticks})")
        by_tick[iv.tick].append(iv)

    t_wall = time.perf_counter()
    metrics = RunMetrics()
    log = DecisionLog()
    agents = sorted(workload.agents())
    specs = {s.name: s for s in workload.tables()}

    if policy.needs_factual:
        if factual is None:
            raise ValueError(f"policy {policy.name!r} needs the factual run")
        if factual.interventions:
            raise ValueError("the factual run must have no interventions")
        if not factual.store.keep_history:
            raise ValueError("the factual store must keep its history")
        if factual.config.num_ticks != config.num_ticks or factual.config.run_seed != config.run_seed:
            raise ValueError("counterfactual policies need the factual run_seed and num_ticks (coupled noise)")
        # Nothing before the first intervention can differ: replay it.
        t0 = min(by_tick) if by_tick else config.num_ticks
        store = factual.store.fork_at(t0)
        for rec in factual.log:
            if rec.key.tick < t0:
                log.add(replace(rec, origin=Origin.REPLAYED))
        for t in range(t0):
            for agent in agents:
                log.set_schedule_reads(t, agent, factual.log.schedule_reads(t, agent))
        metrics.replayed = len(log)
        metrics.decisions_total = len(log)
    else:
        t0 = 0
        store = StateStore(workload.tables())
        store.load(workload.initial_rows())
    flog = factual.log if policy.needs_factual else None

    fingerprint = _fingerprint(workload) if debug else None
    dirty_refs: set[TupleRef] = set()
    changed_since: set[TupleRef] = set()  # keys changed in either run since dirty_refs was computed

    approx_state = policy.begin(t0, config.num_ticks) if is_approx else None

    t_start = t0
    ckpt_key = None
    if checkpoint is not None:
        ckpt_key = _checkpoint_key(workload, backend, config, policy, interventions, factual)
        if os.path.exists(checkpoint):
            saved = persist.load(checkpoint)
            if saved["key"] == ckpt_key:
                t_start, store, log, metrics = saved["t_next"], saved["store"], saved["log"], saved["metrics"]
                dirty_refs, changed_since = saved["dirty_refs"], saved["changed_since"]
                approx_state = saved.get("approx_state", approx_state)
                t_wall -= metrics.wall_time_s + metrics.checkpoint_time_s + metrics.audit_time_s  # keep accumulating across resumptions

    for t in range(t_start, config.num_ticks):
        for iv in by_tick.get(t, ()):
            store.apply(t, iv.writes, advance=False)
            changed_since |= {TupleRef(w.table, tuple(w.key)) for w in iv.writes}
        view = store.view()
        counting = _CountingView(view)

        dirty = None
        if policy.reuse_clean:
            t_d = time.perf_counter()
            metrics.dirty_checks += len(dirty_refs) + len(changed_since)
            dirty_refs = advance(dirty_refs, changed_since, view, factual.store.view_at(t))
            dirty = DirtySet(dirty_refs, specs)
            metrics.dirty_size_per_tick[t] = len(dirty)
            metrics.dirty_time_s += time.perf_counter() - t_d

        pending: list[tuple[DecisionKey, str, tuple[str, ...], ReadSet]] = []
        requests: list[ScoringRequest] = []
        records: dict[DecisionKey, DecisionRecord] = {}  # reused records, merged with computed ones
        computed_agents: set[int] = set()
        t_prep = time.perf_counter()
        for agent in agents:
            # ---- schedule
            fsched = flog.schedule_reads(t, agent) if flog is not None else None
            if dirty is not None and not dirty.intersects(fsched):
                slots = flog.slots_of(t, agent)
                schedule_reads = fsched
                metrics.schedule_reused += 1
            else:
                reader = ContextReader(counting)
                slots = tuple(workload.slots(agent, t, reader))
                schedule_reads = reader.close()
                metrics.slots_calls += 1
                if debug:
                    _check_slots(workload, agent, t, view, schedule_reads, slots)
                if len(set(slots)) != len(slots):
                    raise ValueError(f"agent {agent} tick {t}: duplicate slots {slots}")
            log.set_schedule_reads(t, agent, schedule_reads)

            for slot in sorted(slots):
                key = DecisionKey(t, agent, slot)
                frec = flog.get(key) if flog is not None else None
                # ---- REUSE_CLEAN: not even prepared
                if dirty is not None and frec is not None and not dirty.intersects(frec.read_set):
                    if debug:
                        _check_clean_reuse(workload, key, view, frec, backend.backend_id)
                    records[key] = replace(frec, origin=Origin.REUSED_CLEAN)
                    metrics.reused_clean += 1
                    continue
                # ---- prepare
                reader = ContextReader(counting)
                request = workload.prepare(key, reader)
                slot_reads = reader.close()
                metrics.prepare_calls += 1
                if request.key != key:
                    raise ValueError(f"prepare({key}) returned a request for {request.key}")
                prompt = render_prompt(request)
                h = prompt_hash(backend.backend_id, prompt, request.option_ids)
                if debug:
                    _check_options(request.option_ids, key)
                    _check_prepare(workload, key, view, slot_reads, h, backend.backend_id)
                read_set = slot_reads | schedule_reads
                # ---- REUSE_HASH: same prompt, same scores and choice
                if policy.reuse_hash and frec is not None and frec.prompt_hash == h:
                    records[key] = replace(frec, read_set=read_set, origin=Origin.REUSED_HASH)
                    metrics.reused_hash += 1
                    continue
                # ---- COMPUTE
                pending.append((key, h, request.option_ids, read_set))
                requests.append(ScoringRequest(prompt, labels_for(len(request.options))))
                computed_agents.add(agent)
        metrics.prepare_time_s += time.perf_counter() - t_prep

        plan = None
        if is_approx and pending:
            t_ap = time.perf_counter()
            plan = approx.plan_tick(policy, approx_state, workload, backend, config.run_seed, t, pending, requests,
                                    flog, factual.store.view_at(t), dirty)
            metrics.backend_time_s += plan.backend_time_s
            metrics.approx_time_s += time.perf_counter() - t_ap - plan.backend_time_s
            metrics.approx_prepare_calls += plan.prepare_calls
            metrics.calibration_calls += len(plan.calibrated)
            metrics.forced += plan.forced
            for i in sorted(plan.skip):
                key, h, ids, read_set = pending[i]
                frec = flog.get(key)
                records[key] = DecisionRecord(key, h, frec.option_ids, frec.logprobs, frec.choice, read_set,
                                              Origin.SKIPPED)
            metrics.skipped += len(plan.skip)
            if audit and plan.skip:
                t_au = time.perf_counter()
                idx = sorted(plan.skip)
                for i, res in zip(idx, backend.score([requests[i] for i in idx])):
                    key, _, ids, _ = pending[i]
                    y = choose(dict(zip(ids, res.logprobs)), config.run_seed, key.agent, key.tick, key.slot)
                    metrics.audit_errors += int(y != records[key].choice)
                metrics.audit_skipped += len(idx)
                metrics.audit_time_s += time.perf_counter() - t_au
            todo = [i for i in range(len(pending)) if i not in plan.calibrated and i not in plan.skip]
        else:
            todo = list(range(len(pending)))

        t_backend = time.perf_counter()
        fresh = backend.score([requests[i] for i in todo]) if todo else []
        metrics.backend_time_s += time.perf_counter() - t_backend
        if len(fresh) != len(todo):
            raise RuntimeError(f"backend returned {len(fresh)} results for {len(todo)} requests")
        scored = dict(zip(todo, fresh))
        if plan is not None:
            scored.update(plan.calibrated)
        computed_pending = [(pending[i], scored[i]) for i in sorted(scored)]
        if plan is not None:
            computed_agents = {pending[i][0].agent for i in scored}
        for (key, h, ids, read_set), res in computed_pending:
            if len(res.logprobs) != len(ids):
                raise RuntimeError(f"{key}: {len(res.logprobs)} scores for {len(ids)} options")
            choice = choose(dict(zip(ids, res.logprobs)), config.run_seed, key.agent, key.tick, key.slot)
            records[key] = DecisionRecord(key, h, ids, tuple(res.logprobs), choice, read_set, Origin.COMPUTED)
            metrics.prompt_tokens += res.prompt_tokens
            if flog is not None:
                frec = flog.get(key)
                if frec is not None and frec.choice == choice:
                    metrics.early_cutoff += 1
        metrics.computed += len(computed_pending)
        metrics.decisions_total += len(records)
        metrics.recomputed_agents_per_tick[t] = len(computed_agents)

        decisions: dict[DecisionKey, str] = {}
        for key in sorted(records):
            log.add(records[key])
            decisions[key] = records[key].choice

        # ---- transition: always recomputed in full
        t_trans = time.perf_counter()
        writes = list(workload.transition(t, decisions, view))
        if debug:
            again = list(workload.transition(t, decisions, view))
            if _writes_digest(writes) != _writes_digest(again):
                raise ReadSetViolation(f"tick {t}: transition is not deterministic")
        cf_changed = store.apply(t, writes)
        metrics.transition_time_s += time.perf_counter() - t_trans
        if policy.reuse_clean:
            changed_since = set(cf_changed) | set(factual.store.changed_at(t))
        metrics.state_reads += counting.reads

        if debug:
            now = _fingerprint(workload)
            if now != fingerprint:
                raise ReadSetViolation(f"tick {t}: the workload object was mutated during the tick")
        if checkpoint is not None:
            t_ck = time.perf_counter()
            metrics.wall_time_s = t_ck - t_wall - metrics.checkpoint_time_s - metrics.audit_time_s
            persist.save({"key": ckpt_key, "t_next": t + 1, "store": store, "log": log, "metrics": metrics,
                          "dirty_refs": dirty_refs, "changed_since": changed_since,
                          "approx_state": approx_state}, checkpoint)
            metrics.checkpoint_time_s += time.perf_counter() - t_ck

    metrics.wall_time_s = time.perf_counter() - t_wall - metrics.checkpoint_time_s - metrics.audit_time_s
    if checkpoint is not None and os.path.exists(checkpoint):
        os.remove(checkpoint)
    return RunResult(config, policy.name, store, log, metrics, interventions)


def _checkpoint_key(workload, backend, config, policy, interventions, factual) -> str:
    """Identifies the inputs of a run; a checkpoint is resumed only if equal."""
    return canonical.hexdigest((
        workload.name, dict(workload.params), backend.backend_id, config.run_seed, config.num_ticks,
        policy.name,
        [(iv.tick, [(w.table, w.key, None if w.row is None else dict(w.row)) for w in iv.writes]) for iv in interventions],
        None if factual is None else (factual.config.run_seed, len(factual.log)),
    ))


class _CountingView:
    """Counts tuples touched through the readers (metrics.state_reads)."""

    __slots__ = ("_view", "reads")

    def __init__(self, view: StateView) -> None:
        self._view = view
        self.reads = 0

    def spec(self, table: str) -> TableSpec:
        return self._view.spec(table)

    def get(self, table: str, key: Key) -> Row | None:
        self.reads += 1
        return self._view.get(table, key)

    def scan(self, table: str, partition: Key | None = None):
        rows = self._view.scan(table, partition)
        self.reads += max(1, len(rows))
        return rows


# --------------------------------------------------------------------------
# Debug-mode checks
# --------------------------------------------------------------------------


class _RestrictedView:
    """A view that answers only reads covered by a recorded read-set.

    Re-running ``slots``/``prepare`` on it checks read-set completeness
    online: if the decision depended on anything but the recorded reads
    (state outside them, hidden RNG, iteration order of unordered sets,
    mutable workload state), the re-run either reads outside the set, which
    raises, or produces a different prompt.
    """

    def __init__(self, view: StateView, read_set: ReadSet) -> None:
        self._view = view
        self._points = {(e.table, e.key) for e in read_set if isinstance(e, PointRead)}
        self._parts = {(e.table, e.partition) for e in read_set if isinstance(e, PartitionRead)}

    def spec(self, table: str) -> TableSpec:
        return self._view.spec(table)

    def get(self, table: str, key: Key) -> Row | None:
        key = tuple(key)
        part = self._view.spec(table).partition_of(key)
        if (table, key) in self._points or (table, part) in self._parts or (table, None) in self._parts:
            return self._view.get(table, key)
        raise ReadSetViolation(f"re-run read {table}{key}, which the first run did not record")

    def scan(self, table: str, partition: Key | None = None):
        part = None if partition is None else tuple(partition)
        if (table, part) in self._parts or (table, None) in self._parts:
            return self._view.scan(table, part)
        raise ReadSetViolation(f"re-run scanned {table}[{part}], which the first run did not record")


def _check_prepare(workload: Workload, key: DecisionKey, view: StateView, reads: ReadSet, h: str, backend_id: str) -> None:
    reader = ContextReader(_RestrictedView(view, reads))
    request = workload.prepare(key, reader)
    again = reader.close()
    h2 = prompt_hash(backend_id, render_prompt(request), request.option_ids)
    if h2 != h:
        raise ReadSetViolation(f"{key}: prepare is not a function of its recorded reads (prompt changed)")
    if again != reads:
        raise ReadSetViolation(f"{key}: prepare issued different reads on re-run")


def _check_clean_reuse(workload: Workload, key: DecisionKey, view: StateView, frec: DecisionRecord, backend_id: str) -> None:
    """Theorem 1, checked online: a decision reused without preparing it
    must render exactly the factual prompt in the counterfactual state."""
    reader = ContextReader(view)
    request = workload.prepare(key, reader)
    reader.close()
    if prompt_hash(backend_id, render_prompt(request), request.option_ids) != frec.prompt_hash:
        raise ReadSetViolation(f"{key}: reused as clean, but its counterfactual prompt differs from the factual one")


def _check_slots(workload: Workload, agent: int, tick: int, view: StateView, reads: ReadSet, slots: tuple) -> None:
    reader = ContextReader(_RestrictedView(view, reads))
    again = tuple(workload.slots(agent, tick, reader))
    if again != slots or reader.close() != reads:
        raise ReadSetViolation(f"agent {agent} tick {tick}: slots() is not a function of its recorded reads")
    for s in slots:
        if not isinstance(s, str):
            raise ReadSetViolation(f"agent {agent} tick {tick}: slot id {s!r} is not a string")


def _check_options(option_ids: tuple, key: DecisionKey) -> None:
    for oid in option_ids:
        if not isinstance(oid, str) or not oid:
            raise ReadSetViolation(f"{key}: option id {oid!r} is not a non-empty string")


def _fingerprint(workload: Workload) -> bytes:
    return pickle.dumps(vars(workload), protocol=pickle.HIGHEST_PROTOCOL)


def _writes_digest(writes: list[Write]) -> bytes:
    return canonical.digest(
        [(w.table, w.key, None if w.row is None else dict(w.row)) for w in writes]
    )
