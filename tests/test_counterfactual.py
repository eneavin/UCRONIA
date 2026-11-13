"""Counterfactual engines: random and adversarial interventions.

Every test checks THE invariant (log and final state equal to the full
counterfactual re-run) with debug mode on, so each REUSE_CLEAN decision is
also re-prepared and compared online (Theorem 1)."""

import random

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from ucronia.backends import MockBackend
from ucronia.context import ContextReader
from ucronia.engine import run_counterfactual, run_factual
from ucronia.engine.executor import ReadSetViolation
from ucronia.queries import final_state_digest
from ucronia.sims.base import Workload
from ucronia.sims.hello import HelloWorkload
from ucronia.sims.registry import make
from ucronia.types import (
    DecisionRequest, Intervention, Option, Origin, RunConfig, TableSpec, Write, frozen_row,
)

POLICIES = ("fork", "prompt_cache", "ucronia")
B = MockBackend(temperature=0.5)


def cfg(seed=0, ticks=6):
    return RunConfig(run_seed=seed, num_ticks=ticks, backend_id=B.backend_id)


def check_all(w, fact, delta):
    ref = run_counterfactual(fact, w, B, delta, policy="full", debug=True)
    out = {}
    for pol in POLICIES:
        got = run_counterfactual(fact, w, B, delta, policy=pol, debug=True)
        assert got.log.semantic_equal(ref.log), pol
        assert final_state_digest(got) == final_state_digest(ref), pol
        m = got.metrics
        assert m.decisions_total == len(got.log) == len(ref.log)
        assert m.replayed + m.reused_clean + m.reused_hash + m.computed == m.decisions_total
        assert sum(r.origin == Origin.COMPUTED for r in got.log) == m.computed
        assert sum(r.origin == Origin.REUSED_CLEAN for r in got.log) == m.reused_clean
        assert m.early_cutoff <= m.computed and m.prepare_calls >= m.computed
        out[pol] = got
    # Q1: with fixed noise prompt_cache and ucronia make exactly the same backend calls
    assert out["prompt_cache"].metrics.computed == out["ucronia"].metrics.computed
    assert out["ucronia"].metrics.prepare_calls <= out["prompt_cache"].metrics.prepare_calls
    return ref, out


# ---- random interventions (hypothesis) ---------------------------------------


@pytest.mark.parametrize("name", ["hello", "commute", "opinion", "market", "memory"])
@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), iv_seed=st.integers(0, 10**6), n_iv=st.integers(1, 3),
       ticks=st.integers(1, 6))
def test_random_interventions(name, seed, iv_seed, n_iv, ticks):
    w = make(name, {"seed": seed, "num_agents": 12})
    fact = run_factual(w, B, cfg(seed, ticks))
    rng = random.Random(iv_seed)
    delta = [w.sample_intervention(rng, rng.randrange(ticks)) for _ in range(n_iv)]
    check_all(w, fact, delta)


# ---- adversarial cases -------------------------------------------------------


class BoardWorkload(Workload):
    """Agents scan a shared notice-board partition of their group. A
    counterfactual insert into a scanned partition (a phantom) must be seen."""

    name = "board"
    coupling = "aggregate"

    def __init__(self, params=None):
        super().__init__({"num_agents": 6, **(params or {})})

    def tables(self):
        return (
            TableSpec("note", ("group", "n"), ("text",), partition_fields=("group",)),
            TableSpec("mood", ("agent",), ("value",)),
        )

    def initial_rows(self):
        return {"note": [frozen_row({"group": 0, "n": 0, "text": "hello"})],
                "mood": [frozen_row({"agent": a, "value": "calm"}) for a in self.agents()]}

    def agents(self):
        return tuple(range(self.params["num_agents"]))

    def prepare(self, key, reader):
        group = key.agent % 2
        notes = [r["text"] for _, r in reader.scan("note", (group,))]
        mood = reader.get("mood", (key.agent,))["value"]
        return DecisionRequest(key, f"Board: {notes}. You feel {mood}.",
                               (Option("calm", "Stay calm"), Option("upset", "Get upset")))

    def transition(self, tick, decisions, view):
        return [Write("mood", (k.agent,), frozen_row({"agent": k.agent, "value": c})) for k, c in decisions.items()]

    def sample_intervention(self, rng, tick):
        return Intervention(tick, (Write("note", (1, 7), frozen_row({"group": 1, "n": 7, "text": "panic"})),))


def test_phantom_insert_into_scanned_partition():
    w = BoardWorkload()
    fact = run_factual(w, B, cfg(ticks=4))
    delta = [w.sample_intervention(None, 1)]
    ref, out = check_all(w, fact, delta)
    # group 1 (odd agents) read a partition that gained a row: none may be reused clean at tick 1
    for r in out["ucronia"].log.at_tick(1):
        if r.key.agent % 2 == 1:
            assert r.origin != Origin.REUSED_CLEAN
    assert any(r.origin == Origin.REUSED_CLEAN for r in out["ucronia"].log.at_tick(1) if r.key.agent % 2 == 0)


def test_delete_of_a_scanned_tuple():
    w = BoardWorkload()
    fact = run_factual(w, B, cfg(ticks=4))
    check_all(w, fact, [Intervention(2, (Write("note", (0, 0), None),))])


@pytest.mark.parametrize("kind", ["remove_post", "rewire"])
def test_deletes_in_opinion(kind):
    w = make("opinion", {"seed": 5, "num_agents": 20})
    fact = run_factual(w, B, cfg(ticks=5))
    rng = random.Random(0)
    iv = w.sample_intervention(rng, 2)
    while not iv.label.startswith(kind):
        iv = w.sample_intervention(rng, 2)
    check_all(w, fact, [iv])


def test_reconvergence_empties_the_dirty_set():
    """hello: rewriting an agent's memory to its own factual value at the next
    tick dirties nothing; to the other side, the change may die out."""
    w = HelloWorkload({"num_agents": 8, "seed": 0})
    fact = run_factual(w, B, cfg(ticks=8))
    seen = False
    for a in range(8):
        for side in ("left", "right"):
            delta = [Intervention(3, (Write("agent", (a,), frozen_row({"agent": a, "last": side})),))]
            _, out = check_all(w, fact, delta)
            sizes = out["ucronia"].metrics.dirty_size_per_tick
            if sizes.get(3, 0) > 0 and sizes.get(7, 1) == 0:
                seen = True
    assert seen, "expected at least one intervention whose effect dies out"


def test_noop_intervention_reuses_everything():
    w = make("hello", {"num_agents": 6})
    fact = run_factual(w, B, cfg())
    row = fact.store.view_at(2).get("agent", (0,))
    _, out = check_all(w, fact, [Intervention(2, (Write("agent", (0,), row),))])
    m = out["ucronia"].metrics
    assert m.computed == 0 and m.prepare_calls == 0 and m.reused_clean == 4 * 6


@pytest.mark.parametrize("kind", ["close_edge", "add_transit"])
def test_interventions_that_remove_or_add_options(kind):
    w = make("commute", {"seed": 2, "num_agents": 20})
    fact = run_factual(w, B, cfg(ticks=5))
    rng = random.Random(1)
    iv = w.sample_intervention(rng, 1)
    while not iv.label.startswith(kind):
        iv = w.sample_intervention(rng, 1)
    ref, _ = check_all(w, fact, [iv])
    fopts = {r.key: r.option_ids for r in fact.log}
    assert any(r.option_ids != fopts[r.key] for r in ref.log), "the option sets should change"


@pytest.mark.parametrize("name", ["hello", "commute", "opinion", "market", "memory"])
def test_intervention_at_first_and_last_tick(name):
    w = make(name, {"seed": 4, "num_agents": 10})
    fact = run_factual(w, B, cfg(ticks=5))
    for t in (0, 4):
        check_all(w, fact, [w.sample_intervention(random.Random(t), t)])


def test_no_interventions_replays_everything():
    w = make("opinion", {"num_agents": 10})
    fact = run_factual(w, B, cfg())
    for pol in POLICIES:
        got = run_counterfactual(fact, w, B, [], policy=pol)
        assert got.log.semantic_equal(fact.log) and got.metrics.replayed == len(fact.log)


def test_counterfactual_policies_need_coupled_noise():
    w = make("hello", {})
    fact = run_factual(w, B, cfg(seed=1))
    from ucronia.engine.executor import execute
    from ucronia.engine.policies import IncrementalPolicy
    with pytest.raises(ValueError):
        execute(w, B, cfg(seed=2), IncrementalPolicy(), [w.sample_intervention(random.Random(0), 1)], fact)


# ---- the online check catches a dependency outside the read-set ------------

_LEAK = {}


class LeakyWorkload(HelloWorkload):
    """The transition leaks the crowd counts into a module global that
    prepare renders: invisible to the read-set (and to the restricted-view
    check, since the re-run sees the same global), but the counterfactual
    state differs, so reusing a decision as clean is wrong."""

    def transition(self, tick, decisions, view):
        writes = super().transition(tick, decisions, view)
        _LEAK["left"] = sum(1 for c in decisions.values() if c == "left")
        return writes

    def prepare(self, key, reader):
        req = super().prepare(key, reader)
        return DecisionRequest(key, req.context + f"\nLeft walkers: {_LEAK.get('left', 0)}.", req.options)


def test_debug_catches_unrecorded_dependency_on_clean_reuse():
    w = LeakyWorkload({"num_agents": 8, "seed": 0})
    fact = run_factual(w, B, cfg(ticks=6))
    with pytest.raises(ReadSetViolation):
        for t0 in range(5):
            run_counterfactual(fact, w, B, [w.sample_intervention(random.Random(t0), 1)], policy="ucronia", debug=True)
