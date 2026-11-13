"""ContextReader: the only door between the state and a decision.

A workload's ``slots()`` and ``prepare()`` receive a ContextReader, never the
store. Every read is recorded:

* ``get(table, key)`` records a :class:`PointRead` (also on a miss);
* ``scan(table, partition)`` records a :class:`PartitionRead` (a predicate
  read, phantom-safe).

The recorded read-set is the decision's provenance. The incremental engine's
correctness rests on *read-set completeness*: a decision depends only on the
values returned through this reader, the decision key and the workload's
static parameters. Rows are returned as
read-only mappings.
"""

from __future__ import annotations

from typing import Sequence

from .state import StateView
from .types import Key, PartitionRead, PointRead, ReadEntry, Row


class ContextReader:
    def __init__(self, view: StateView) -> None:
        self._view = view
        self._reads: set[ReadEntry] = set()
        self._closed = False

    def get(self, table: str, key: Key) -> Row | None:
        self._check_open()
        key = tuple(key)
        self._reads.add(PointRead(table, key))
        return self._view.get(table, key)

    def scan(self, table: str, partition: Key | None = None) -> Sequence[tuple[Key, Row]]:
        self._check_open()
        part = None if partition is None else tuple(partition)
        self._reads.add(PartitionRead(table, part))
        return self._view.scan(table, part)

    def close(self) -> frozenset[ReadEntry]:
        """End the decision and return its read-set. Any further read raises,
        which catches workloads that keep a reader beyond its decision."""
        self._closed = True
        return frozenset(self._reads)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("ContextReader used after close(): reads would escape provenance")
