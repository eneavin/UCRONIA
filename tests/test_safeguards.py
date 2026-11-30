"""Exactness safeguards and output-sensitive bookkeeping.

* the incremental dirty set equals the reference formula (``advance``);
* the inverse read-set index returns exactly the decisions whose read-set
  intersects the dirty set;
* a prompt-hash collision is caught by prompt verification (and would
  otherwise corrupt the result);
* the runtime reuse audit detects a non-deterministic backend;
* per-tick traces of a counterfactual policy equal those of the full re-run.
"""

import random
from dataclasses import replace

import pytest
from hypothesis import given, settings, strategies as st

from ucronia.backends import MockBackend
from ucronia.engine import run_counterfactual, run_factual
from ucronia.engine import executor as ex
from ucronia.engine.dirty import DirtySet, IncrementalDirty, advance
from ucronia.queries import final_state_digest
from ucronia.sims.registry import make
from ucronia.types import PartitionRead, PointRead, RunConfig, TableSpec, TupleRef

from conftest import DictView

B = MockBackend(temperature=0.5)
SPEC = TableSpec("t", ("p", "k"), ("v",), partition_fields=("p",))


def cfg(seed=0, ticks=6):
    return RunConfig(run_seed=seed, num_ticks=ticks, backend_id=B.backend_id)


# ---- incremental dirty set ----------------------------------------------------

values = st.one_of(st.none(), st.integers(0, 2))
step = st.dictionaries(st.tuples(st.integers(0, 2), st.integers(0, 3)), st.tuples(values, values), max_size=6)


def view(rows):
    return DictView([SPEC], {"t": [{"p": p, "k": k, "v": v} for (p, k), v in rows.items() if v is not None]})


@settings(max_examples=200, deadline=None)
@given(steps=st.lists(step, min_size=1, max_size=8))
def test_incremental_dirty_equals_reference(steps):
    cf, fact = {}, {}
    ref: set = set()
    inc = IncrementalDirty({"t": SPEC})
    for writes in steps:
        changed = set()
        for key, (a, b) in writes.items():
            cf[key], fact[key] = a, b
            changed.add(TupleRef("t", key))
        vc, vf = view(cf), view(fact)
        ref = advance(ref, changed, vc, vf)
        n = inc.update(changed, vc, vf)
        assert n == len(changed)  # O(changes): only changed keys are compared
        assert inc.refs == ref
        full = DirtySet(ref, {"t": SPEC})
        for p in range(3):
            assert inc.hits(PartitionRead("t", (p,))) == full.hits(PartitionRead("t", (p,)))
        assert inc.hits(PartitionRead("t", None)) == full.hits(PartitionRead("t", None))
        for key in [(p, k) for p in range(3) for k in range(4)]:
            assert inc.hits(PointRead("t", key)) == full.hits(PointRead("t", key))


# ---- inverse index ------------------------------------------------------------


@pytest.mark.parametrize("name", ["commute", "opinion", "market", "memory"])
def test_index_matches_brute_force(name):
    w = make(name, {"seed": 3, "num_agents": 15})
    fact = run_factual(w, B, cfg(3))
    specs = {s.name: s for s in w.tables()}
    rng = random.Random(0)
    refs = set()
    for table in specs:
        rows = fact.store.view().scan(table)
        refs |= {TupleRef(table, k) for k, _ in rng.sample(list(rows), min(3, len(rows)))}
    dirty = IncrementalDirty(specs)
    dirty.refs = set(refs)
    for r in refs:
        for p in dirty._part_keys(r):
            dirty._parts[p] = dirty._parts.get(p, 0) + 1
    for t in range(6):
        agents, keys = fact.log.candidates(t, dirty.refs, dirty.dirty_partitions())
        assert keys == {r.key for r in fact.log.at_tick(t) if dirty.intersects(r.read_set)}
        assert agents == {a for a in w.agents() if dirty.intersects(fact.log.schedule_reads(t, a))}


# ---- prompt verification --------------------------------------------------------


def test_hash_collision_is_caught(monkeypatch):
    w = make("commute", {"seed": 1, "num_agents": 20})
    fact = run_factual(w, B, cfg(1))
    delta = [w.sample_intervention(random.Random(5), 2)]
    ref = run_counterfactual(fact, w, B, delta, policy="full")
    # every prompt now hashes to the factual hash of its key: a worst-case collision
    real = ex.prompt_hash
    fhash = {r.key: r.prompt_hash for r in fact.log}
    current = {}
    orig_prepare = type(w).prepare

    def prepare(self, key, reader):
        current["key"] = key
        return orig_prepare(self, key, reader)

    monkeypatch.setattr(type(w), "prepare", prepare)
    monkeypatch.setattr(ex, "prompt_hash", lambda b, p, o: fhash.get(current.get("key"), real(b, p, o)))
    safe = run_counterfactual(fact, w, B, delta, policy="prompt_cache")
    assert safe.metrics.hash_collisions > 0
    assert [(r.key, r.option_ids, r.logprobs, r.choice) for r in safe.log] == \
        [(r.key, r.option_ids, r.logprobs, r.choice) for r in ref.log]
    unsafe = run_counterfactual(fact, w, B, delta, policy="prompt_cache", verify_prompts=False)
    assert [r.choice for r in unsafe.log] != [r.choice for r in ref.log] or \
        final_state_digest(unsafe) != final_state_digest(ref)


# ---- runtime reuse audit ----------------------------------------------------------


class DriftingBackend(MockBackend):
    """Deterministic for the factual run, then perturbed: simulates a backend
    whose scores depend on something outside the prompt."""

    drift = False

    def score(self, requests):
        out = super().score(requests)
        if self.drift:
            out = [replace(r, logprobs=(r.logprobs[0] + 1e-6,) + tuple(r.logprobs[1:])) for r in out]
        return out


def test_reuse_audit():
    w = make("opinion", {"seed": 2, "num_agents": 30})
    fact = run_factual(w, B, cfg(2))
    delta = [w.sample_intervention(random.Random(1), 2)]
    ok = run_counterfactual(fact, w, B, delta, policy="ucronia", reuse_audit=0.5)
    m = ok.metrics
    assert m.reuse_audited > 0 and m.reuse_audit_score_mismatch == 0 and m.reuse_audit_prompt_mismatch == 0
    drifting = DriftingBackend(temperature=0.5)
    drifting.drift = True
    bad = run_counterfactual(fact, w, drifting, delta, policy="ucronia", reuse_audit=0.5)
    assert bad.metrics.reuse_audit_score_mismatch > 0


# ---- per-tick traces ----------------------------------------------------------------


@pytest.mark.parametrize("name", ["hello", "commute", "opinion", "market", "memory"])
def test_traces_equal_full_rerun(name):
    w = make(name, {"seed": 4, "num_agents": 15})
    fact = run_factual(w, B, cfg(4))
    delta = [w.sample_intervention(random.Random(2), 2)]
    ref = run_counterfactual(fact, w, B, delta, policy="full", trace=True)
    for pol in ("fork", "prompt_cache", "ucronia"):
        got = run_counterfactual(fact, w, B, delta, policy=pol, trace=True)
        assert got.trace and all(got.trace[t] == ref.trace[t] for t in got.trace), pol
