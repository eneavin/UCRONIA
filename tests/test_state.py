"""StateStore semantics: versions, changed_at, identical writes, deletes,
interventions, fork_at, snapshots."""

import pytest
from hypothesis import given, settings, strategies as st

from ucronia.state import StateStore
from ucronia.types import TableSpec, TupleRef, Write

SPECS = (
    TableSpec("agent", ("agent",), ("x",)),
    TableSpec("post", ("author", "n"), ("text",), partition_fields=("author",)),
)


def store():
    s = StateStore(SPECS)
    s.load({
        "agent": [{"agent": 0, "x": 10}, {"agent": 1, "x": 11}],
        "post": [{"author": 1, "n": 0, "text": "hi"}, {"author": 2, "n": 0, "text": "hey"}],
    })
    return s


def agent(a, x):
    return Write("agent", (a,), {"agent": a, "x": x})


def post(a, n, text):
    return Write("post", (a, n), {"author": a, "n": n, "text": text})


def test_versions_and_view_at():
    s = store()
    assert s.apply(0, [agent(0, 20)]) == {TupleRef("agent", (0,))}
    assert s.apply(1, [agent(0, 30)]) == {TupleRef("agent", (0,))}
    assert s.tick == 2
    assert [s.view_at(t).get("agent", (0,))["x"] for t in range(3)] == [10, 20, 30]
    assert s.view().get("agent", (0,))["x"] == 30
    with pytest.raises(ValueError):
        s.view_at(3)


def test_identical_writes_are_not_changes():
    s = store()
    assert s.apply(0, [agent(0, 10), agent(1, 11)]) == frozenset()
    assert s.changed_at(0) == frozenset()
    # Multiple writes to one key in one tick: the last one counts.
    assert s.apply(1, [agent(0, 99), agent(0, 10)]) == frozenset()


def test_changed_at_is_recorded_per_transition():
    s = store()
    s.apply(0, [agent(0, 1)])
    s.apply(1, [post(1, 1, "new")])
    assert s.changed_at(0) == {TupleRef("agent", (0,))}
    assert s.changed_at(1) == {TupleRef("post", (1, 1))}
    with pytest.raises(KeyError):
        s.changed_at(2)


def test_deletes_and_reinserts():
    s = store()
    assert s.apply(0, [Write("post", (1, 0), None)]) == {TupleRef("post", (1, 0))}
    assert s.view().get("post", (1, 0)) is None
    assert s.apply(1, [Write("post", (1, 0), None)]) == frozenset()  # delete of absent key
    s.apply(2, [post(1, 0, "back")])
    assert s.view_at(0).get("post", (1, 0))["text"] == "hi"
    assert s.view_at(1).get("post", (1, 0)) is None
    assert s.view_at(3).get("post", (1, 0))["text"] == "back"


def test_scans_are_sorted_and_see_phantoms():
    s = store()
    s.apply(0, [post(1, 5, "b"), post(1, 2, "a"), post(3, 0, "c")])
    assert [k for k, _ in s.view().scan("post", (1,))] == [(1, 0), (1, 2), (1, 5)]
    assert [k for k, _ in s.view_at(0).scan("post", (1,))] == [(1, 0)]
    assert [k for k, _ in s.view().scan("post")] == [(1, 0), (1, 2), (1, 5), (2, 0), (3, 0)]
    assert s.view_at(0).scan("post", (3,)) == ()
    assert s.view().scan("post", (99,)) == ()


def test_intervention_modifies_current_version_without_advancing():
    s = store()
    s.apply(0, [agent(0, 20)])
    changed = s.apply(1, [agent(1, 0)], advance=False)
    assert changed == {TupleRef("agent", (1,))} and s.tick == 1
    assert s.view_at(1).get("agent", (1,))["x"] == 0
    assert s.view_at(0).get("agent", (1,))["x"] == 11
    with pytest.raises(KeyError):
        s.changed_at(1)  # interventions are not transitions


def test_apply_checks_tick_and_rows():
    s = store()
    with pytest.raises(ValueError):
        s.apply(1, [agent(0, 1)])
    with pytest.raises(ValueError):
        s.apply(0, [Write("agent", (0,), {"agent": 0})])  # missing field
    with pytest.raises(ValueError):
        s.apply(0, [Write("agent", (0,), {"agent": 1, "x": 3})])  # key mismatch


def test_rows_are_read_only():
    s = store()
    with pytest.raises(TypeError):
        s.view().get("agent", (0,))["x"] = 3


def test_views_are_snapshots():
    s = store()
    v0 = s.view()
    s.apply(0, [agent(0, 20), post(1, 1, "x")])
    assert v0.get("agent", (0,))["x"] == 10
    assert [k for k, _ in v0.scan("post", (1,))] == [(1, 0)]


def test_fork_at():
    s = store()
    s.apply(0, [agent(0, 20)])
    s.apply(1, [agent(0, 30), Write("post", (2, 0), None)])
    f = s.fork_at(1)
    assert f.tick == 1 and not f.keep_history
    assert f.view().get("agent", (0,))["x"] == 20
    assert f.view().get("post", (2, 0))["text"] == "hey"
    # The fork evolves independently and keeps no history.
    f.apply(1, [agent(0, 5)])
    assert f.view().get("agent", (0,))["x"] == 5
    assert s.view_at(2).get("agent", (0,))["x"] == 30
    with pytest.raises(ValueError):
        f.view_at(1)


writes_st = st.lists(
    st.tuples(st.integers(0, 3), st.one_of(st.none(), st.integers(0, 2))), max_size=6
)


@settings(max_examples=60, deadline=None)
@given(st.lists(writes_st, min_size=1, max_size=6))
def test_history_matches_a_naive_replay(ticks):
    """view_at(t) equals a plain dict replay; changed_at equals the diff."""
    s = StateStore(SPECS[:1])
    s.load({"agent": []})
    naive = [{}]
    for t, ws in enumerate(ticks):
        cur = dict(naive[-1])
        writes = []
        for a, x in ws:
            writes.append(Write("agent", (a,), None if x is None else {"agent": a, "x": x}))
            if x is None:
                cur.pop(a, None)
            else:
                cur[a] = x
        changed = s.apply(t, writes)
        prev = naive[-1]
        assert changed == {TupleRef("agent", (a,)) for a in set(prev) | set(cur) if prev.get(a) != cur.get(a)}
        naive.append(cur)
    for t, expected in enumerate(naive):
        got = {k[0]: r["x"] for k, r in s.view_at(t).scan("agent")}
        assert got == expected
