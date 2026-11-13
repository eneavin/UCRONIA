"""Hello-world workload: the reference implementation of the interface.

N agents choose ``left`` or ``right`` every tick. They see how crowded each
side was at the previous tick (a shared aggregate, discretized) and their own
previous choice. Crowding feeds back into the next choices, so a change to one
agent can propagate to others through the shared counter: the smallest example
of aggregate coupling. Kept deliberately tiny; it is used by the tests.
"""

from __future__ import annotations

import random
from typing import Mapping, Sequence

from ..context import ContextReader
from ..state import StateView
from ..types import (
    AgentId,
    DecisionKey,
    DecisionRequest,
    Intervention,
    OptionId,
    Option,
    Row,
    TableSpec,
    Tick,
    Write,
    frozen_row,
)
from .base import Workload, level

SIDES = ("left", "right")


class HelloWorkload(Workload):
    name = "hello"
    coupling = "aggregate"

    def __init__(self, params: Mapping) -> None:
        super().__init__({"num_agents": 4, "seed": 0, **params})

    def tables(self) -> Sequence[TableSpec]:
        return (
            TableSpec("agent", key_fields=("agent",), value_fields=("last",)),
            TableSpec("crowd", key_fields=("side",), value_fields=("count",)),
        )

    def initial_rows(self) -> Mapping[str, Sequence[Row]]:
        rng = random.Random(self.params["seed"])
        agents = [frozen_row({"agent": a, "last": rng.choice(SIDES)}) for a in self.agents()]
        counts = {s: sum(1 for r in agents if r["last"] == s) for s in SIDES}
        crowd = [frozen_row({"side": s, "count": counts[s]}) for s in SIDES]
        return {"agent": agents, "crowd": crowd}

    def agents(self) -> Sequence[AgentId]:
        return tuple(range(self.params["num_agents"]))

    def prepare(self, key: DecisionKey, reader: ContextReader) -> DecisionRequest:
        n = self.params["num_agents"]
        me = reader.get("agent", (key.agent,))
        crowd = {k[0]: r["count"] for k, r in reader.scan("crowd")}
        lines = ["You walk to work every day and pick a side of the street."]
        for side in SIDES:
            share = crowd.get(side, 0) / n
            lines.append(f"Yesterday the {side} side was {level(share, (0.34, 0.67), ('quiet', 'busy', 'crowded'))}.")
        if me is not None:
            lines.append(f"Yesterday you walked on the {me['last']} side.")
        return DecisionRequest(
            key=key,
            context="\n".join(lines),
            options=tuple(Option(s, f"Walk on the {s} side") for s in SIDES),
        )

    def transition(
        self, tick: Tick, decisions: Mapping[DecisionKey, OptionId], view: StateView
    ) -> list[Write]:
        writes = [Write("agent", (k.agent,), frozen_row({"agent": k.agent, "last": c})) for k, c in decisions.items()]
        for side in SIDES:
            count = sum(1 for c in decisions.values() if c == side)
            writes.append(Write("crowd", (side,), frozen_row({"side": side, "count": count})))
        return writes

    def queries(self) -> Mapping[str, str]:
        return {
            "left_share_final": "SELECT count(*) FILTER (WHERE last = 'left') * 1.0 / count(*) AS left_share FROM state_agent",
        }

    def sample_intervention(self, rng: random.Random, tick: Tick) -> Intervention:
        a = rng.choice(self.agents())
        side = rng.choice(SIDES)
        return Intervention(
            tick=tick,
            writes=(Write("agent", (a,), frozen_row({"agent": a, "last": side})),),
            label=f"agent {a} remembers {side}",
        )
