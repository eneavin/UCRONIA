"""Counterfactual queries.

A counterfactual query is: a factual run, interventions Δ, and an aggregate
query Q (SQL over the exported tables). The answer is ``Q(fact)`` and
``Q(cf)``, plus the cost metrics of the engine used. Q runs on an in-memory
DuckDB database holding ``state_<table>``, ``history_<table>``,
``decisions`` and ``decisions_schedule`` of one run (see state.py, log.py).

Planned later: batches of queries sharing
re-executions (multi-query), and approximate answers with error bounds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import duckdb

from . import canonical

from .metrics import RunMetrics
from .types import Intervention


@dataclass(frozen=True)
class CounterfactualQuery:
    interventions: tuple[Intervention, ...]
    sql: str                       # or a name from Workload.queries()
    label: str = ""


@dataclass
class Answer:
    factual: list[tuple[Any, ...]]
    counterfactual: list[tuple[Any, ...]]
    metrics: RunMetrics = field(default_factory=RunMetrics)


def export(result, con=None):
    """Export one RunResult to a (new, in-memory) DuckDB connection."""
    con = con if con is not None else duckdb.connect()
    result.store.export(con)
    result.log.export(con)
    return con


def run_sql(result, sql: str) -> list[tuple[Any, ...]]:
    con = export(result)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def final_state_digest(result) -> str:
    """Canonical digest of a run's final state (every table, sorted by key)."""
    view = result.store.view()
    return canonical.hexdigest([
        (t, [(k, dict(r)) for k, r in view.scan(t)]) for t in result.store.tables
    ])


def answer(factual, workload, backend, query: CounterfactualQuery, policy: str = "ucronia", **kw) -> Answer:
    from .engine import run_counterfactual

    sql = workload.queries().get(query.sql, query.sql)
    cf = run_counterfactual(factual, workload, backend, query.interventions, policy=policy, **kw)
    return Answer(factual=run_sql(factual, sql), counterfactual=run_sql(cf, sql), metrics=cf.metrics)


def answer_many(factual, workload, backend, queries: Sequence[CounterfactualQuery], policy: str = "ucronia", **kw) -> list[Answer]:
    """Naive loop for now; multi-query optimization is future work."""
    return [answer(factual, workload, backend, q, policy=policy, **kw) for q in queries]
