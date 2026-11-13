"""Persistence and resumable runs."""

import random

import pytest

from ucronia import persist
from ucronia.backends import MockBackend
from ucronia.engine import run_counterfactual, run_factual
from ucronia.engine.executor import execute
from ucronia.engine.policies import FullPolicy, IncrementalPolicy
from ucronia.queries import final_state_digest
from ucronia.sims.registry import make
from ucronia.types import RunConfig


class Interrupt(Exception):
    pass


def crashing(workload, at_tick):
    """The same workload (same name and params), whose transition raises at ``at_tick``."""
    cls = type(workload)

    class Crashing(cls):
        def transition(self, tick, decisions, view):
            if tick == at_tick:
                raise Interrupt
            return super().transition(tick, decisions, view)

    return Crashing(workload.params)


class CrashingBackend(MockBackend):
    """Same scores (and backend_id) as MockBackend; raises on the n-th batch."""

    def __init__(self, crash_at, **kw):
        super().__init__(**kw)
        self.calls, self.crash_at = 0, crash_at

    def score(self, requests):
        self.calls += 1
        if self.calls == self.crash_at:
            raise Interrupt
        return super().score(requests)


def test_run_pickle_round_trip(tmp_path):
    w, b = make("commute", {"seed": 1, "num_agents": 10}), MockBackend()
    f = run_factual(w, b, RunConfig(0, 3, b.backend_id))
    persist.save(f, tmp_path / "f.pkl")
    g = persist.load(tmp_path / "f.pkl")
    assert g.log.semantic_equal(f.log) and final_state_digest(g) == final_state_digest(f)
    assert list(tmp_path.iterdir()) == [tmp_path / "f.pkl"]  # no temporary files left


@pytest.mark.parametrize("policy_cls", [FullPolicy, IncrementalPolicy])
@pytest.mark.parametrize("crash_at", [1, 3, 5])
def test_interrupted_run_resumes_to_the_same_result(tmp_path, policy_cls, crash_at):
    w, b = make("opinion", {"seed": 3, "num_agents": 20}), MockBackend(temperature=0.5)
    cfg = RunConfig(0, 6, b.backend_id)
    fact = run_factual(w, b, cfg)
    iv = [w.sample_intervention(random.Random(2), 1)]
    ref = run_counterfactual(fact, w, b, iv, policy=policy_cls.name)
    ck = tmp_path / "ck.pkl"
    factual = fact if policy_cls.needs_factual else None
    with pytest.raises(Interrupt):
        execute(crashing(w, crash_at), b, cfg, policy_cls(), iv, factual, checkpoint=str(ck))
    got = execute(w, b, cfg, policy_cls(), iv, factual, checkpoint=str(ck))
    assert got.log.semantic_equal(ref.log) and final_state_digest(got) == final_state_digest(ref)
    assert got.metrics.computed == ref.metrics.computed and not ck.exists()


def test_checkpoint_of_other_inputs_is_ignored(tmp_path):
    w, b = make("hello", {"num_agents": 5}), MockBackend()
    ck = tmp_path / "ck.pkl"
    with pytest.raises(Interrupt):
        execute(w, CrashingBackend(3), RunConfig(0, 5, b.backend_id), FullPolicy(), checkpoint=str(ck))
    other = execute(w, b, RunConfig(1, 5, b.backend_id), FullPolicy(), checkpoint=str(ck))
    assert other.log.semantic_equal(run_factual(w, b, RunConfig(1, 5, b.backend_id)).log)
