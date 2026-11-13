"""Workload contracts (property-based) and the online read-set completeness
check of debug mode."""

import random
import re

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from ucronia.backends import MockBackend
from ucronia.context import ContextReader
from ucronia.decision import render_prompt
from ucronia.engine import run_counterfactual, run_factual
from ucronia.engine.executor import ReadSetViolation
from ucronia.sims.hello import HelloWorkload
from ucronia.sims.registry import make
from ucronia.state import StateStore
from ucronia.types import DecisionKey, RunConfig

FLOAT_IN_TEXT = re.compile(r"\d\.\d")

params_st = {
    "hello": st.fixed_dictionaries({"num_agents": st.integers(2, 12), "seed": st.integers(0, 10**6)}),
    "commute": st.fixed_dictionaries({
        "num_agents": st.integers(2, 20), "seed": st.integers(0, 10**6),
        "grid": st.integers(3, 5), "routes_per_agent": st.integers(1, 4), "slots": st.integers(1, 3),
    }),
    "opinion": st.fixed_dictionaries({
        "num_agents": st.integers(4, 20), "seed": st.integers(0, 10**6),
        "graph": st.sampled_from(["small_world", "scale_free"]), "feed_size": st.integers(1, 5),
    }),
    "market": st.fixed_dictionaries({"num_agents": st.integers(2, 20), "seed": st.integers(0, 10**6)}),
    "memory": st.fixed_dictionaries({
        "num_agents": st.integers(2, 20), "seed": st.integers(0, 10**6), "num_places": st.integers(2, 8),
        "memory_size": st.integers(0, 12), "emb_dim": st.integers(1, 32), "top_k": st.integers(1, 6),
        "observe": st.integers(0, 3),
    }),
}


def _store(w):
    s = StateStore(w.tables())
    s.load(w.initial_rows())
    return s


@pytest.mark.parametrize("name", list(params_st))
@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(data=st.data())
def test_workload_contract(name, data):
    params = data.draw(params_st[name])
    w = make(name, params)
    specs = w.tables()
    for spec in specs:
        assert set(spec.partition_fields) <= set(spec.key_fields)
    # initial state is a deterministic function of params
    assert repr(w.initial_rows()) == repr(make(name, params).initial_rows())
    s = _store(w)
    view = s.view()
    decisions = {}
    for a in w.agents():
        r = ContextReader(view)
        slots = w.slots(a, 0, r)
        r.close()
        for slot in slots:
            key = DecisionKey(0, a, slot)
            r1, r2 = ContextReader(view), ContextReader(view)
            req1, req2 = w.prepare(key, r1), w.prepare(key, r2)
            assert render_prompt(req1) == render_prompt(req2)
            assert r1.close() == r2.close()
            ids = req1.option_ids
            assert 1 <= len(ids) <= 26 and all(isinstance(i, str) and i for i in ids)
            assert not FLOAT_IN_TEXT.search(render_prompt(req1)), "floats must be discretized"
            decisions[key] = data.draw(st.sampled_from(ids))
    # transition is deterministic and produces schema-valid writes
    w1 = list(w.transition(0, decisions, view))
    w2 = list(w.transition(0, decisions, view))
    assert repr(w1) == repr(w2)
    s.apply(0, w1)
    # interventions are valid writes at any tick
    iv = w.sample_intervention(random.Random(data.draw(st.integers(0, 1000))), 1)
    s.apply(1, iv.writes, advance=False)


@pytest.mark.parametrize("name", ["hello", "commute", "opinion", "market", "memory"])
@settings(max_examples=8, deadline=None)
@given(seed=st.integers(0, 10**6), run_seed=st.integers(0, 10**6), iv_seed=st.integers(0, 10**6))
def test_debug_runs_pass_online_checks(name, seed, run_seed, iv_seed):
    """Factual and full counterfactual runs in debug mode: every decision is
    re-prepared on a view restricted to its recorded read-set."""
    w, b = make(name, {"seed": seed, "num_agents": 15}), MockBackend(temperature=0.5)
    cfg = RunConfig(run_seed=run_seed, num_ticks=4, backend_id=b.backend_id)
    fact = run_factual(w, b, cfg, debug=True)
    rng = random.Random(iv_seed)
    iv = w.sample_intervention(rng, rng.randrange(0, 4))
    run_counterfactual(fact, w, b, [iv], policy="full", debug=True)


# ---- deliberately broken workloads: debug mode must catch them -------------

_CALLS = {"n": 0}


class HiddenCounterWorkload(HelloWorkload):
    """prepare depends on a module-level counter (not on its reads)."""

    def prepare(self, key, reader):
        req = super().prepare(key, reader)
        _CALLS["n"] += 1
        return type(req)(key=key, context=req.context + f"\nVisit {_CALLS['n']}.", options=req.options)


class UnrecordedReadWorkload(HelloWorkload):
    """prepare reads another agent's tuple only every other time."""

    def prepare(self, key, reader):
        _CALLS["n"] += 1
        if _CALLS["n"] % 2:
            reader.get("agent", ((key.agent + 1) % self.params["num_agents"],))
        return super().prepare(key, reader)


class MutatingWorkload(HelloWorkload):
    """transition mutates the workload object."""

    def transition(self, tick, decisions, view):
        self.params["num_agents"] = self.params["num_agents"]  # same value: no mutation
        self.cache = tick                                     # new attribute: mutation
        return super().transition(tick, decisions, view)


@pytest.mark.parametrize("cls", [HiddenCounterWorkload, UnrecordedReadWorkload, MutatingWorkload])
def test_debug_mode_catches_broken_workloads(cls):
    w, b = cls({"num_agents": 4, "seed": 0}), MockBackend()
    cfg = RunConfig(run_seed=0, num_ticks=3, backend_id=b.backend_id)
    run_factual(w, b, cfg)  # without debug the bug goes unnoticed
    with pytest.raises(ReadSetViolation):
        run_factual(cls({"num_agents": 4, "seed": 0}), b, cfg, debug=True)


def test_exact_mode_refuses_non_deterministic_backends():
    class Flaky(MockBackend):
        @property
        def deterministic(self):
            return False

    w, b = make("hello", {}), Flaky()
    cfg = RunConfig(run_seed=0, num_ticks=1, backend_id=b.backend_id)
    with pytest.raises(ValueError):
        run_factual(w, b, cfg)
    run_factual(w, b, cfg, exact=False)


def test_interventions_change_the_full_counterfactual():
    w, b = make("hello", {"num_agents": 6}), MockBackend()
    cfg = RunConfig(run_seed=0, num_ticks=4, backend_id=b.backend_id)
    fact = run_factual(w, b, cfg)
    iv = w.sample_intervention(random.Random(0), 2)
    cf = run_counterfactual(fact, w, b, [iv], policy="full")
    assert [r.semantic() for r in cf.log.at_tick(1)] == [r.semantic() for r in fact.log.at_tick(1)]
    with pytest.raises(ValueError):
        run_counterfactual(fact, w, b, [w.sample_intervention(random.Random(0), 9)], policy="full")
