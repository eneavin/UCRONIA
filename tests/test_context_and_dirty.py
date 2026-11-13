import pytest

from ucronia.context import ContextReader
from ucronia.engine.dirty import DirtySet, advance
from ucronia.types import PartitionRead, PointRead, TableSpec, TupleRef

SPECS = (
    TableSpec("agent", ("agent",), ("x",)),
    TableSpec("post", ("author", "n"), ("text",), partition_fields=("author",)),
)


def view(dict_view, posts=((1, 0, "hi"), (1, 1, "yo"), (2, 0, "hey")), x0=10):
    return dict_view(
        SPECS,
        {
            "agent": [{"agent": 0, "x": x0}, {"agent": 1, "x": 11}],
            "post": [{"author": a, "n": n, "text": t} for a, n, t in posts],
        },
    )


def test_reader_records_points_misses_and_partitions(dict_view):
    r = ContextReader(view(dict_view))
    assert r.get("agent", (0,))["x"] == 10
    assert r.get("agent", (99,)) is None
    assert [k for k, _ in r.scan("post", (1,))] == [(1, 0), (1, 1)]
    rs = r.close()
    assert rs == {PointRead("agent", (0,)), PointRead("agent", (99,)), PartitionRead("post", (1,))}


def test_reader_is_closed_and_rows_are_read_only(dict_view):
    r = ContextReader(view(dict_view))
    row = r.get("agent", (0,))
    with pytest.raises(TypeError):
        row["x"] = 3
    r.close()
    with pytest.raises(RuntimeError):
        r.get("agent", (0,))


def test_dirty_set_intersection():
    d = DirtySet([TupleRef("post", (2, 5))], {s.name: s for s in SPECS})
    assert d.intersects({PartitionRead("post", (2,))})
    assert d.intersects({PartitionRead("post", None)})
    assert not d.intersects({PartitionRead("post", (1,))})
    assert not d.intersects({PointRead("post", (2, 0))})
    assert d.intersects({PointRead("post", (2, 5))})  # a miss that became an insert


def test_advance_detects_phantom_insert_and_reconvergence(dict_view):
    fact = view(dict_view)
    cf = view(dict_view, posts=((1, 0, "hi"), (1, 1, "yo"), (2, 0, "hey"), (2, 1, "new")))
    d = advance(set(), {TupleRef("post", (2, 1))}, cf, fact)
    assert d == {TupleRef("post", (2, 1))}
    # Same value again in both runs: the key leaves the dirty set.
    assert advance(d, set(), fact, fact) == set()


def test_advance_ignores_writes_of_identical_values(dict_view):
    fact, cf = view(dict_view), view(dict_view)
    assert advance(set(), {TupleRef("agent", (0,))}, cf, fact) == set()
    cf2 = view(dict_view, x0=12)
    assert advance(set(), {TupleRef("agent", (0,))}, cf2, fact) == {TupleRef("agent", (0,))}
