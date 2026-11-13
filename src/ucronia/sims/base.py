"""Generic workload interface. The engine depends only on this module.

A workload is a *static* description of a simulation: its schema, initial
state, agents, how each decision's context is built, and a deterministic
transition. All dynamic information lives in the state store. A workload
object must not be mutated during a run (debug mode checks this by hashing
the object before and after each tick).

Execution model (synchronous ticks): at tick ``t`` every
agent decides on the state as of the start of ``t``; decisions of the same
tick do not see each other; ``transition`` then maps all decisions of ``t``
to the writes that produce state ``t + 1``.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import ClassVar, Iterable, Mapping, Sequence

from ..context import ContextReader
from ..state import StateView
from ..types import (
    AgentId,
    DecisionKey,
    DecisionRequest,
    Intervention,
    OptionId,
    Row,
    SlotId,
    TableSpec,
    Tick,
    Value,
    Write,
)

DEFAULT_SLOT: SlotId = "main"


class Workload(ABC):
    #: Registry name, used in configs.
    name: ClassVar[str]
    #: Coupling structure, reported in experiments: "none", "aggregate",
    #: "network" or "global".
    coupling: ClassVar[str]

    def __init__(self, params: Mapping[str, Value]) -> None:
        self.params = dict(params)

    # ---- schema and initial state ------------------------------------

    @abstractmethod
    def tables(self) -> Sequence[TableSpec]:
        """State tables. Aggregates (loads, prices, counters) are tables too,
        so they enter provenance like any other tuple."""

    @abstractmethod
    def initial_rows(self) -> Mapping[str, Sequence[Row]]:
        """Tick-0 state. Must be a deterministic function of ``params``
        (use ``params['seed']`` for any randomness, never global RNG)."""

    @abstractmethod
    def agents(self) -> Sequence[AgentId]:
        """The (static) agent population."""

    # ---- decisions -----------------------------------------------------

    def slots(self, agent: AgentId, tick: Tick, reader: ContextReader) -> Sequence[SlotId]:
        """Decision slots of ``agent`` at ``tick``. May read state (e.g. a
        banned account has no slots); reads are recorded as the agent's
        schedule read-set. Default: one slot every tick."""
        return (DEFAULT_SLOT,)

    @abstractmethod
    def prepare(self, key: DecisionKey, reader: ContextReader) -> DecisionRequest:
        """Build the decision context and options for one slot.

        Rules (read-set completeness):
        * read state *only* through ``reader``;
        * depend only on ``key``, the values read and ``self.params``;
        * render canonically: deterministic order, no timestamps, discretize
          continuous quantities (see :func:`level`), never format floats
          directly into the prompt.
        Options may themselves depend on state (e.g. a new transit line).
        """

    # ---- dynamics ----------------------------------------------------------

    @abstractmethod
    def transition(
        self, tick: Tick, decisions: Mapping[DecisionKey, OptionId], view: StateView
    ) -> Iterable[Write]:
        """Deterministic map from the decisions of ``tick`` (iterated by the
        engine in sorted key order) and the state at the start of ``tick`` to
        the writes producing state ``tick + 1``. It may read anything from
        ``view``: it is recomputed in full every tick by every engine, so its
        reads need no provenance."""

    # ---- queries and interventions ----------------------------------

    def queries(self) -> Mapping[str, str]:
        """Named aggregate queries, as DuckDB SQL over the exported tables
        ``state_<table>``, ``history_<table>`` and ``decisions``."""
        return {}

    @abstractmethod
    def sample_intervention(self, rng: random.Random, tick: Tick) -> Intervention:
        """A random, valid intervention at ``tick``; used by the
        property-based equivalence tests and by the experiment harness."""


# --------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------


def level(x: float, thresholds: Sequence[float], names: Sequence[str]) -> str:
    """Discretize ``x``: ``names[i]`` for the first threshold ``x < t_i``,
    the last name otherwise. Using coarse levels in prompts is what lets
    small upstream changes leave a prompt unchanged (exact cutoff)."""
    if len(names) != len(thresholds) + 1:
        raise ValueError("need len(names) == len(thresholds) + 1")
    for t, name in zip(thresholds, names):
        if x < t:
            return name
    return names[-1]
