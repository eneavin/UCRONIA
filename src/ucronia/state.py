"""Simulation state: relational tables with per-tick versioning.

Hot path vs. analytics: during a run the state lives in an
in-memory, dict-based, versioned store, because the engine performs one
Python-level read per tuple per decision and a DuckDB round trip per read
would dominate run time. DuckDB is the analytical layer: at the end of a run
(or on demand) the history and the decision log are exported to DuckDB
tables, and aggregate queries are plain SQL over them.

Versioning model: tick ``t`` state is the state *before* the decisions of
tick ``t`` (after interventions scheduled at ``t``). ``apply(t, writes)``
produces tick ``t + 1`` state. Every key keeps the list of
``(tick_from, row_or_None)`` versions, so ``view_at(t)`` is a cheap lookup.
"""

from __future__ import annotations

from bisect import bisect_right
from types import MappingProxyType
from typing import Iterable, Mapping, Protocol, Sequence

from . import canonical
from .duck import create_table
from .types import Key, Row, TableSpec, Tick, TupleRef, Write, frozen_row


class StateView(Protocol):
    """Read-only access to one state version. This is all a workload's
    transition function and the ContextReader may use."""

    def spec(self, table: str) -> TableSpec: ...

    def get(self, table: str, key: Key) -> Row | None:
        """Row for ``key`` or ``None`` if absent."""
        ...

    def scan(self, table: str, partition: Key | None = None) -> Sequence[tuple[Key, Row]]:
        """All ``(key, row)`` of a partition (or of the whole table if
        ``partition is None``), sorted by key in natural tuple order. Keys of
        a table must therefore be mutually comparable."""
        ...




class StateStore:
    """Versioned in-memory store.

    Operations (the engine depends on exactly these):

    * ``StateStore(specs)`` – empty store for the given tables.
    * ``load(rows_by_table)`` – initial tick-0 state.
    * ``view() -> StateView`` – current (latest) version.
    * ``view_at(tick) -> StateView`` – version as of the start of ``tick``.
    * ``apply(tick, writes, *, advance=True) -> frozenset[TupleRef]`` – apply
      the writes of ``tick`` and return the keys whose value *actually
      changed* (a write of an identical row is not a change). Equality is
      canonical equality (canonical.encode). With ``advance=True`` (a
      transition) the writes produce version ``tick + 1`` and the store
      advances; with ``advance=False`` (an intervention scheduled at
      ``tick``) they modify version ``tick`` in place, before any decision of
      ``tick`` reads it. ``tick`` must be the current tick.
    * ``changed_at(tick) -> frozenset[TupleRef]`` – keys changed by tick
      ``tick``'s transition (used by the dirty-set maintenance in
      engine/dirty.py).
    * ``fork_at(tick) -> StateStore`` – a new store whose current state is a
      copy of ``view_at(tick)``; history before ``tick`` is not copied.
    * ``export(con, prefix)`` – write ``<prefix>history_<table>`` (with
      ``valid_from``, ``valid_to`` columns; ``valid_to`` is exclusive and NULL
      for versions still valid) and ``<prefix>state_<table>`` (final
      version) into a DuckDB connection.

    Memory: the factual run keeps full history (needed for counterfactuals);
    a forked store keeps only its current version plus the per-tick change
    sets, so ``view_at`` on it only accepts the current tick.

    Views are snapshots: a view of tick ``t`` keeps returning tick-``t``
    values after the store advances (served from history), or raises if the
    store keeps no history.
    """

    def __init__(self, specs: Iterable[TableSpec], *, keep_history: bool = True) -> None:
        self._specs: dict[str, TableSpec] = {s.name: s for s in specs}
        self._keep_history = keep_history
        self._tick: Tick = 0
        self._loaded = False
        # current version: table -> key -> row (present keys only)
        self._cur: dict[str, dict[Key, Row]] = {t: {} for t in self._specs}
        # current partition index: table -> partition -> set of present keys
        self._cur_parts: dict[str, dict[Key, set[Key]]] = {t: {} for t in self._specs}
        # history: table -> key -> [(tick_from, row_or_None)], tick_from increasing
        self._versions: dict[str, dict[Key, list[tuple[Tick, Row | None]]]] = {t: {} for t in self._specs}
        # every key that ever existed, by partition (for historical scans)
        self._ever_parts: dict[str, dict[Key, set[Key]]] = {t: {} for t in self._specs}
        self._changes: dict[Tick, frozenset[TupleRef]] = {}
        # sorted scan results of the current version, invalidated on change
        self._scan_cache: dict[tuple[str, Key | None], tuple[tuple[Key, Row], ...]] = {}

    def spec(self, table: str) -> TableSpec:
        return self._specs[table]

    @property
    def tables(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))

    @property
    def tick(self) -> Tick:
        """The current version: the tick whose decisions read ``view()``."""
        return self._tick

    @property
    def keep_history(self) -> bool:
        return self._keep_history

    # ---- loading -------------------------------------------------------

    def load(self, rows_by_table: Mapping[str, Iterable[Row]]) -> None:
        if self._loaded:
            raise RuntimeError("load() called twice")
        unknown = set(rows_by_table) - set(self._specs)
        if unknown:
            raise KeyError(f"unknown tables {sorted(unknown)}")
        for table, rows in rows_by_table.items():
            spec = self._specs[table]
            for r in rows:
                row = self._checked_row(spec, None, r)
                key = spec.key_of(row)
                if key in self._cur[table]:
                    raise KeyError(f"{table}: duplicate key {key} in initial rows")
                self._set(table, key, row, 0)
        self._loaded = True

    # ---- views -----------------------------------------------------------

    def view(self) -> StateView:
        return _View(self, self._tick)

    def view_at(self, tick: Tick) -> StateView:
        if tick < 0 or tick > self._tick:
            raise ValueError(f"no version for tick {tick} (current tick {self._tick})")
        if tick != self._tick and not self._keep_history:
            raise ValueError(f"store keeps no history; only tick {self._tick} is available")
        return _View(self, tick)

    # ---- writes ----------------------------------------------------------

    def apply(self, tick: Tick, writes: Iterable[Write], *, advance: bool = True) -> frozenset[TupleRef]:
        if tick != self._tick:
            raise ValueError(f"apply for tick {tick}, but the store is at tick {self._tick}")
        # Last write per key wins; compare final value to the current one.
        final: dict[tuple[str, Key], Row | None] = {}
        for w in writes:
            spec = self._specs[w.table]
            key = tuple(w.key)
            row = None if w.row is None else self._checked_row(spec, key, w.row)
            final[(w.table, key)] = row
        version = tick + 1 if advance else tick
        changed = set()
        for (table, key), row in final.items():
            if not _same(self._cur[table].get(key), row):
                self._set(table, key, row, version)
                changed.add(TupleRef(table, key))
        changed_f = frozenset(changed)
        if advance:
            self._changes[tick] = changed_f
            self._tick = tick + 1
        return changed_f

    def changed_at(self, tick: Tick) -> frozenset[TupleRef]:
        if tick not in self._changes:
            raise KeyError(f"no transition recorded for tick {tick}")
        return self._changes[tick]

    def fork_at(self, tick: Tick) -> "StateStore":
        src = self.view_at(tick)
        new = StateStore(self._specs.values(), keep_history=False)
        new._tick = tick
        for table in self._specs:
            for key, row in src.scan(table):
                new._set(table, key, row, tick)
        new._loaded = True
        return new

    # ---- export ------------------------------------------------------------

    def export(self, con, prefix: str = "") -> None:  # con: duckdb.DuckDBPyConnection
        import pyarrow as pa

        for table in self.tables:
            spec = self._specs[table]
            fields = spec.key_fields + spec.value_fields
            hist: dict[str, list] = {f: [] for f in fields + ("valid_from", "valid_to")}
            for key in sorted(self._versions[table]):
                vs = self._versions[table][key]
                for i, (t_from, row) in enumerate(vs):
                    if row is None:
                        continue
                    t_to = vs[i + 1][0] if i + 1 < len(vs) else None
                    for f in fields:
                        hist[f].append(row[f])
                    hist["valid_from"].append(t_from)
                    hist["valid_to"].append(t_to)
            state: dict[str, list] = {f: [] for f in fields}
            for _, row in self.view().scan(table):
                for f in fields:
                    state[f].append(row[f])
            create_table(con, f"{prefix}history_{table}", pa.table(hist))
            create_table(con, f"{prefix}state_{table}", pa.table(state))

    # ---- internals ---------------------------------------------------------

    def _checked_row(self, spec: TableSpec, key: Key | None, row: Row) -> Row:
        fields = set(spec.key_fields) | set(spec.value_fields)
        if set(row) != fields:
            raise ValueError(f"{spec.name}: row fields {sorted(row)} != schema {sorted(fields)}")
        if key is not None and spec.key_of(row) != key:
            raise ValueError(f"{spec.name}: write key {key} != row key {spec.key_of(row)}")
        return row if isinstance(row, MappingProxyType) else frozen_row(row)

    def _set(self, table: str, key: Key, row: Row | None, version: Tick) -> None:
        spec = self._specs[table]
        part = spec.partition_of(key)
        cur, parts = self._cur[table], self._cur_parts[table]
        if row is None:
            cur.pop(key, None)
            members = parts.get(part)
            if members is not None:
                members.discard(key)
        else:
            if key not in cur:
                parts.setdefault(part, set()).add(key)
            cur[key] = row
            self._ever_parts[table].setdefault(part, set()).add(key)
        self._scan_cache.pop((table, part), None)
        self._scan_cache.pop((table, None), None)
        vs = self._versions[table].setdefault(key, [])
        if not self._keep_history:
            vs.clear()
        if vs and vs[-1][0] == version:
            vs[-1] = (version, row)
        else:
            vs.append((version, row))

    def _get_at(self, table: str, key: Key, tick: Tick) -> Row | None:
        if tick == self._tick:
            return self._cur[table].get(key)
        if not self._keep_history:
            raise ValueError("stale view: the store advanced and keeps no history")
        vs = self._versions[table].get(key)
        if not vs:
            return None
        i = bisect_right(vs, tick, key=lambda v: v[0])
        return vs[i - 1][1] if i > 0 else None

    def _scan_at(self, table: str, partition: Key | None, tick: Tick) -> tuple[tuple[Key, Row], ...]:
        if tick == self._tick:
            ck = (table, partition)
            hit = self._scan_cache.get(ck)
            if hit is None:
                cur = self._cur[table]
                keys = cur.keys() if partition is None else self._cur_parts[table].get(partition, ())
                hit = tuple((k, cur[k]) for k in sorted(keys))
                self._scan_cache[ck] = hit
            return hit
        if partition is None:
            keys = set().union(*self._ever_parts[table].values()) if self._ever_parts[table] else set()
        else:
            keys = self._ever_parts[table].get(partition, set())
        out = []
        for k in sorted(keys):
            row = self._get_at(table, k, tick)
            if row is not None:
                out.append((k, row))
        return tuple(out)


class _View:
    """A snapshot of one version of a StateStore."""

    __slots__ = ("_store", "_tick")

    def __init__(self, store: StateStore, tick: Tick) -> None:
        self._store = store
        self._tick = tick

    @property
    def tick(self) -> Tick:
        return self._tick

    def spec(self, table: str) -> TableSpec:
        return self._store.spec(table)

    def get(self, table: str, key: Key) -> Row | None:
        return self._store._get_at(table, tuple(key), self._tick)

    def scan(self, table: str, partition: Key | None = None) -> Sequence[tuple[Key, Row]]:
        part = None if partition is None else tuple(partition)
        return self._store._scan_at(table, part, self._tick)


def _same(a: Row | None, b: Row | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return canonical.equal(a, b)

