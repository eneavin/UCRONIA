import pytest
from hypothesis import given, strategies as st

from ucronia import canonical

scalars = st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text()
values = st.recursive(scalars, lambda c: st.lists(c, max_size=4).map(tuple), max_leaves=12)


@given(values)
def test_encoding_is_deterministic(v):
    assert canonical.encode(v) == canonical.encode(v)


def test_types_are_distinguished():
    encs = {canonical.encode(v) for v in (1, 1.0, True, "1", (1,))}
    assert len(encs) == 5


def test_signed_zero_and_nan():
    assert canonical.encode(0.0) != canonical.encode(-0.0)
    with pytest.raises(ValueError):
        canonical.encode(float("nan"))


def test_mapping_order_does_not_matter():
    assert canonical.encode({"a": 1, "b": 2}) == canonical.encode({"b": 2, "a": 1})


def test_unsupported_type_rejected():
    with pytest.raises(TypeError):
        canonical.encode({1, 2})


rows = st.dictionaries(st.sampled_from(["a", "b", "c"]), values, max_size=3)


@given(values, values)
def test_equal_matches_encoding_equality(a, b):
    assert canonical.equal(a, b) == (canonical.encode(a) == canonical.encode(b))
    assert canonical.equal(a, a)


@given(rows, rows)
def test_equal_on_rows_matches_encoding_equality(a, b):
    assert canonical.equal(a, b) == (canonical.encode(a) == canonical.encode(b))


def test_equal_edge_cases():
    assert not canonical.equal(1, 1.0) and not canonical.equal(1, True) and not canonical.equal(0.0, -0.0)
    assert not canonical.equal((1,), [1.0]) and canonical.equal((1, "x"), [1, "x"])
    with pytest.raises(ValueError):
        canonical.equal(float("nan"), 1.0)
