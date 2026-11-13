"""DuckDB export round-trip of the state history and the decision log."""

import duckdb
import pytest

from ucronia.backends import MockBackend
from ucronia.engine import run_factual
from ucronia.log import encode_read_set
from ucronia.sims.registry import make
from ucronia.types import RunConfig


def _tuplify(v):
    return tuple(_tuplify(x) for x in v) if isinstance(v, list) else v


@pytest.mark.parametrize("name", ["hello", "commute", "opinion", "market", "memory"])
def test_state_and_log_round_trip(name):
    w, b = make(name, {"seed": 2, "num_agents": 12}), MockBackend()
    res = run_factual(w, b, RunConfig(run_seed=0, num_ticks=4, backend_id=b.backend_id))
    con = duckdb.connect()
    res.store.export(con)
    res.log.export(con)

    for spec in w.tables():
        fields = spec.key_fields + spec.value_fields
        cols = ", ".join(f'"{f}"' for f in fields)
        # Final state.
        rows = con.execute(f"SELECT {cols} FROM state_{spec.name}").fetchall()
        got = sorted(tuple(_tuplify(v) for v in r) for r in rows)
        want = sorted(tuple(row[f] for f in fields) for _, row in res.store.view().scan(spec.name))
        assert got == want, spec.name
        # Every historical version.
        for t in range(res.store.tick + 1):
            rows = con.execute(
                f"SELECT {cols} FROM history_{spec.name} WHERE valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)",
                [t, t],
            ).fetchall()
            got = sorted(tuple(_tuplify(v) for v in r) for r in rows)
            want = sorted(tuple(row[f] for f in fields) for _, row in res.store.view_at(t).scan(spec.name))
            assert got == want, (spec.name, t)

    rows = con.execute(
        "SELECT tick, agent, slot, prompt_hash, option_ids, logprobs, choice, origin, read_set FROM decisions"
    ).fetchall()
    assert len(rows) == len(res.log)
    for tick, agent, slot, h, ids, lps, choice, origin, rs in rows:
        rec = next(r for r in res.log if (r.key.tick, r.key.agent, r.key.slot) == (tick, agent, slot))
        assert (h, tuple(ids), tuple(lps), choice, origin) == (
            rec.prompt_hash, rec.option_ids, rec.logprobs, rec.choice, rec.origin.value)
        assert rs == encode_read_set(rec.read_set)
    n_sched = con.execute("SELECT count(*) FROM decisions_schedule").fetchone()[0]
    assert n_sched == len(w.agents()) * res.config.num_ticks


def test_named_queries_run():
    for name in ("hello", "commute", "opinion", "market", "memory"):
        w, b = make(name, {"seed": 0}), MockBackend()
        res = run_factual(w, b, RunConfig(run_seed=0, num_ticks=3, backend_id=b.backend_id))
        con = duckdb.connect()
        res.store.export(con)
        res.log.export(con)
        for sql in w.queries().values():
            assert con.execute(sql).fetchall()
