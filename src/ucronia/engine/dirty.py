"""Dirty sets: which tuples differ between the counterfactual and the factual run.

Definition. ``D_t = { k : cf_t[k] != fact_t[k] }`` over the state *as read by
the decisions of tick t* (i.e. after interventions of tick t). Equality is
canonical equality, absence included (absent != present).

Maintenance in O(changes), not O(state):

    D_t0      = { k in writes(Δ_t0) : cf_t0[k] != fact_t0[k] }
    D_{t+1}   = { k in D_t ∪ ΔCF_t ∪ ΔF_t ∪ writes(Δ_{t+1}) : cf_{t+1}[k] != fact_{t+1}[k] }

where ΔCF_t / ΔF_t are the keys whose value changed in tick t's transition of
each run. A key outside that union had equal values at t and was untouched by
both runs, so it is still equal. Keys can leave D (the counterfactual
*reconverges*), which the formula handles by re-checking equality.

A decision is a *candidate* for re-execution iff its factual read-set
intersects D_t (point reads by key, partition reads by partition).
"""

from __future__ import annotations

from typing import Iterable, Mapping

from .. import canonical
from ..state import StateView
from ..types import PartitionRead, PointRead, ReadEntry, TableSpec, TupleRef


def same_value(a, b) -> bool:
    """Canonical equality of two rows (or None)."""
    if a is None or b is None:
        return a is None and b is None
    return canonical.equal(a, b)


class DirtySet:
    """An immutable set of differing tuples, indexed for read-set intersection."""

    __slots__ = ("refs", "_points", "_parts")

    def __init__(self, refs: Iterable[TupleRef], specs: Mapping[str, TableSpec]) -> None:
        self.refs = frozenset(refs)
        self._points = {(r.table, r.key) for r in self.refs}
        parts = set()
        for r in self.refs:
            parts.add((r.table, None))
            parts.add((r.table, specs[r.table].partition_of(r.key)))
        self._parts = parts

    def __len__(self) -> int:
        return len(self.refs)

    def __bool__(self) -> bool:
        return bool(self.refs)

    def hits(self, entry: ReadEntry) -> bool:
        if isinstance(entry, PointRead):
            return (entry.table, entry.key) in self._points
        if isinstance(entry, PartitionRead):
            return (entry.table, entry.partition) in self._parts
        raise TypeError(entry)

    def intersects(self, read_set: Iterable[ReadEntry]) -> bool:
        return any(self.hits(e) for e in read_set)


def advance(
    previous: Iterable[TupleRef],
    changed: Iterable[TupleRef],
    cf_view: StateView,
    factual_view: StateView,
) -> set[TupleRef]:
    """One step of the maintenance formula. ``changed`` is the union of the
    keys changed in either run (and by interventions) since ``previous`` was
    computed; the views are the two states to compare."""
    candidates = set(previous) | set(changed)
    return {
        r
        for r in candidates
        if not same_value(cf_view.get(r.table, r.key), factual_view.get(r.table, r.key))
    }
