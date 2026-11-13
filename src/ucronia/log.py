"""Decision log: one DecisionRecord per (tick, agent, slot), plus the agent's
schedule read-set per (tick, agent).

In memory during a run (dict keyed by DecisionKey); exported to DuckDB as
table ``decisions`` (key columns, prompt_hash, option_ids, logprobs, choice,
origin, read_set encoded as a sorted list of strings) and
``<table>_schedule`` (tick, agent, read_set) for queries and analysis.

Read entries are encoded as ``"point|<table>|<key>"`` and
``"part|<table>|<partition or *>"``, with keys rendered by ``repr`` (keys
hold only ints, strings, bools, None and tuples, whose repr is stable).
"""

from __future__ import annotations

from typing import Iterator

from .duck import create_table
from .types import AgentId, DecisionKey, DecisionRecord, PartitionRead, PointRead, ReadEntry, ReadSet, Tick


class DecisionLog:
    def __init__(self) -> None:
        self._records: dict[DecisionKey, DecisionRecord] = {}
        self._schedule_reads: dict[tuple[Tick, AgentId], ReadSet] = {}
        self._by_agent: dict[tuple[Tick, AgentId], list[tuple[Tick, AgentId, str]]] = {}

    def add(self, record: DecisionRecord) -> None:
        if record.key in self._records:
            raise KeyError(f"duplicate decision {record.key}")
        self._records[record.key] = record
        k = record.key
        self._by_agent.setdefault((k.tick, k.agent), []).append((k.tick, k.agent, k.slot))

    def set_schedule_reads(self, tick: Tick, agent: AgentId, reads: ReadSet) -> None:
        self._schedule_reads[(tick, agent)] = reads

    def get(self, key: DecisionKey) -> DecisionRecord | None:
        return self._records.get(key)

    def schedule_reads(self, tick: Tick, agent: AgentId) -> ReadSet:
        return self._schedule_reads.get((tick, agent), frozenset())

    def slots_of(self, tick: Tick, agent: AgentId) -> tuple[str, ...]:
        """Sorted slot ids of ``agent`` at ``tick`` (empty if it had none)."""
        return tuple(sorted(s for (t, a, s) in self._by_agent.get((tick, agent), ())))

    def at_tick(self, tick: Tick) -> list[DecisionRecord]:
        return [r for k, r in sorted(self._records.items()) if k.tick == tick]

    def __iter__(self) -> Iterator[DecisionRecord]:
        return (self._records[k] for k in sorted(self._records))

    def __len__(self) -> int:
        return len(self._records)

    def semantic_equal(self, other: "DecisionLog") -> bool:
        """Equivalence used by the correctness tests: same keys, same
        (prompt hash, options, scores, choice); origin and read-sets ignored
        (read-sets of reused decisions are inherited)."""
        if self._records.keys() != other._records.keys():
            return False
        return all(r.semantic() == other._records[k].semantic() for k, r in self._records.items())

    def export(self, con, table: str = "decisions") -> None:  # con: duckdb.DuckDBPyConnection
        import pyarrow as pa

        cols: dict[str, list] = {c: [] for c in (
            "tick", "agent", "slot", "prompt_hash", "option_ids", "logprobs", "choice", "origin", "read_set")}
        for r in self:
            cols["tick"].append(r.key.tick)
            cols["agent"].append(r.key.agent)
            cols["slot"].append(r.key.slot)
            cols["prompt_hash"].append(r.prompt_hash)
            cols["option_ids"].append(list(r.option_ids))
            cols["logprobs"].append(list(r.logprobs))
            cols["choice"].append(r.choice)
            cols["origin"].append(r.origin.value)
            cols["read_set"].append(encode_read_set(r.read_set))
        schema = pa.schema([
            ("tick", pa.int64()), ("agent", pa.int64()), ("slot", pa.string()),
            ("prompt_hash", pa.string()), ("option_ids", pa.list_(pa.string())),
            ("logprobs", pa.list_(pa.float64())), ("choice", pa.string()),
            ("origin", pa.string()), ("read_set", pa.list_(pa.string())),
        ])
        create_table(con, table, pa.table(cols, schema=schema))
        sched: dict[str, list] = {"tick": [], "agent": [], "read_set": []}
        for (t, a) in sorted(self._schedule_reads):
            sched["tick"].append(t)
            sched["agent"].append(a)
            sched["read_set"].append(encode_read_set(self._schedule_reads[(t, a)]))
        sched_schema = pa.schema([("tick", pa.int64()), ("agent", pa.int64()), ("read_set", pa.list_(pa.string()))])
        create_table(con, f"{table}_schedule", pa.table(sched, schema=sched_schema))


def encode_read_entry(e: ReadEntry) -> str:
    if isinstance(e, PointRead):
        return f"point|{e.table}|{e.key!r}"
    if isinstance(e, PartitionRead):
        return f"part|{e.table}|{'*' if e.partition is None else repr(e.partition)}"
    raise TypeError(e)


def encode_read_set(read_set: ReadSet) -> list[str]:
    return sorted(encode_read_entry(e) for e in read_set)

