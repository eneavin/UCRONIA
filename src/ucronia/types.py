"""Core value types shared by every UCRONIA module.

Everything here is immutable and hashable. These types are the contract
between workloads, the engine and the backends; change them only together.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Mapping, Union

# --------------------------------------------------------------------------
# Scalar values and keys
# --------------------------------------------------------------------------

#: A value that may appear in a state tuple. Restricted to types with a
#: canonical, platform-independent encoding (see canonical.py).
Value = Union[None, bool, int, float, str, tuple]

#: Primary key of a tuple: a tuple of scalar values, in key-field order.
Key = tuple

#: A state row: field name -> value. Rows returned by the state store are
#: read-only views (MappingProxyType); workloads must never mutate them.
Row = Mapping[str, Value]

AgentId = int
SlotId = str
OptionId = str
Tick = int


def frozen_row(row: Mapping[str, Value]) -> Row:
    """Return a read-only copy of ``row``."""
    return MappingProxyType(dict(row))


# --------------------------------------------------------------------------
# Tuple addressing and provenance
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TupleRef:
    """Address of a single state tuple."""

    table: str
    key: Key


@dataclass(frozen=True, slots=True)
class PointRead:
    """A read of one tuple by primary key.

    Recorded even when the tuple does not exist (a *miss*), so that a
    counterfactual insertion of that key is detected.
    """

    table: str
    key: Key


@dataclass(frozen=True, slots=True)
class PartitionRead:
    """A read of all tuples of a partition (``partition is None``: whole table).

    This is a *predicate* read: it depends on the set of tuples in the
    partition, not only on the tuples that happened to be returned. It is
    what makes read-sets safe against phantoms.
    """

    table: str
    partition: Key | None


ReadEntry = Union[PointRead, PartitionRead]
ReadSet = frozenset  # frozenset[ReadEntry]


# --------------------------------------------------------------------------
# Decisions
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Option:
    """One enumerated choice. ``option_id`` is stable across runs and
    counterfactuals; the Gumbel noise is keyed by it, never by position."""

    option_id: OptionId
    text: str


@dataclass(frozen=True, slots=True, order=True)
class DecisionKey:
    """Identity of one decision. Ordering is the canonical processing order."""

    tick: Tick
    agent: AgentId
    slot: SlotId


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    """What a workload produces for one decision: the rendered context and
    the available options. Options are stored sorted by ``option_id``."""

    key: DecisionKey
    context: str
    options: tuple[Option, ...]

    def __post_init__(self) -> None:
        ids = [o.option_id for o in self.options]
        if len(ids) == 0:
            raise ValueError(f"{self.key}: a decision needs at least one option")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{self.key}: duplicate option ids {ids}")
        if ids != sorted(ids):
            object.__setattr__(
                self, "options", tuple(sorted(self.options, key=lambda o: o.option_id))
            )

    @property
    def option_ids(self) -> tuple[OptionId, ...]:
        return tuple(o.option_id for o in self.options)


class Origin(str, Enum):
    """How a decision in a counterfactual log was obtained (for metrics only;
    ignored by equivalence checks)."""

    COMPUTED = "computed"          # backend was called
    REUSED_HASH = "reused_hash"    # prompt re-rendered, hash equal to factual -> reused
    REUSED_CLEAN = "reused_clean"  # read-set untouched by the intervention -> reused without rendering
    REPLAYED = "replayed"          # tick before t0, copied from the factual run
    SKIPPED = "skipped"            # approximate mode only: candidate not computed, factual choice reused


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    """One row of the decision log."""

    key: DecisionKey
    prompt_hash: str
    option_ids: tuple[OptionId, ...]
    logprobs: tuple[float, ...]      # aligned with option_ids
    choice: OptionId
    read_set: ReadSet                # reads of prepare() for this slot
    origin: Origin = Origin.COMPUTED

    def semantic(self) -> tuple:
        """The part of the record that must be bit-identical between engines."""
        return (self.key, self.prompt_hash, self.option_ids, self.logprobs, self.choice)


# --------------------------------------------------------------------------
# State changes
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Write:
    """Upsert (``row`` is a mapping) or delete (``row is None``) of one tuple."""

    table: str
    key: Key
    row: Row | None


@dataclass(frozen=True, slots=True)
class Intervention:
    """A counterfactual change Δ: writes applied at the *start* of ``tick``,
    before any agent of that tick reads the state.

    Persistent policies (e.g. "edge closed from day 5 on") must be modelled as
    state that the workload's transition does not overwrite (e.g. a
    ``closed`` flag), not as a write that the next transition would undo.
    """

    tick: Tick
    writes: tuple[Write, ...]
    label: str = ""


@dataclass(frozen=True, slots=True)
class TableSpec:
    """Schema of one state table.

    ``partition_fields`` must be a subset of ``key_fields``, so that the
    partition of a tuple is derivable from its key alone (cheap dirty-set
    computation).
    """

    name: str
    key_fields: tuple[str, ...]
    value_fields: tuple[str, ...]
    partition_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        missing = set(self.partition_fields) - set(self.key_fields)
        if missing:
            raise ValueError(f"{self.name}: partition fields {missing} not in key fields")

    def partition_of(self, key: Key) -> Key:
        idx = [self.key_fields.index(f) for f in self.partition_fields]
        return tuple(key[i] for i in idx)

    def key_of(self, row: Mapping[str, Value]) -> Key:
        return tuple(row[f] for f in self.key_fields)


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Parameters that identify a run. Two runs with the same config, the
    same workload parameters and the same backend must be bit-identical."""

    run_seed: int
    num_ticks: int
    backend_id: str
    workload_params: Mapping[str, Value] = field(default_factory=dict)
