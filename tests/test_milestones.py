"""Executable specification of the milestones. Each test is skipped until its
milestone; remove the skip when implementing and make it pass."""

import random

import pytest

from ucronia.backends import MockBackend
from ucronia.sims.registry import make
from ucronia.types import RunConfig


CF_WORKLOADS = ["hello", "commute", "opinion", "market", "memory"]


def cfg(seed=0, ticks=6):
    return RunConfig(run_seed=seed, num_ticks=ticks, backend_id=MockBackend().backend_id)


@pytest.mark.parametrize("name", ["hello", "commute", "opinion", "market", "memory"])
def test_two_full_runs_are_identical(name):
    from ucronia.canonical import encode
    from ucronia.engine import run_factual

    w, b = make(name, {"seed": 1}), MockBackend()
    a, c = run_factual(w, b, cfg()), run_factual(make(name, {"seed": 1}), b, cfg())
    assert a.log.semantic_equal(c.log)
    for table in a.store.tables:
        dump = lambda r: encode([(k, dict(row)) for k, row in r.store.view().scan(table)])  # noqa: E731
        assert dump(a) == dump(c), table


@pytest.mark.parametrize("name", CF_WORKLOADS)
@pytest.mark.parametrize("policy", ["fork", "prompt_cache", "ucronia"])
@pytest.mark.parametrize("trial", range(5))
def test_counterfactual_equivalence(name, policy, trial):
    """THE invariant: every counterfactual engine == full counterfactual re-run."""
    from ucronia.engine import run_counterfactual, run_factual

    rng = random.Random(trial)
    w, b = make(name, {"seed": trial}), MockBackend(temperature=0.5)
    fact = run_factual(w, b, cfg(seed=trial))
    delta = [w.sample_intervention(rng, rng.randrange(1, 5))]
    ref = run_counterfactual(fact, w, b, delta, policy="full")
    got = run_counterfactual(fact, w, b, delta, policy=policy, debug=True)
    assert got.log.semantic_equal(ref.log)
    # final state equal as well, compared through the canonical DuckDB export
    from ucronia.queries import export

    a, c = export(got), export(ref)
    for spec in w.tables():
        q = f"SELECT * FROM state_{spec.name} ORDER BY ALL"
        assert a.execute(q).fetchall() == c.execute(q).fetchall(), spec.name
