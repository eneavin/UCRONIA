"""Workload 5 — ``memory``: generative-agents-style memory streams (P1).

Each agent keeps a growing memory stream; every decision retrieves the top-k
memories by similarity, importance and recency. Context construction is
therefore realistic and its cost grows with the stream: this
is the workload where building contexts, not only calling the LLM, matters.

Schema
------
* ``place(place)``             name, open (bool)
* ``agent(agent)``             place (int)
* ``memory(agent, tick, n)``   text, importance (int 1..9), emb (tuple of ints)
                               partition: (agent,)

Backstory memories have tick ``-1``. Memories written by the transition of
tick ``t`` have tick ``t`` and ``n < 1000``; memories planted by an
intervention at tick ``t`` have ``n >= 1000``, so keys never collide.

Embeddings
----------
``emb`` is computed once, when the memory is inserted (initial rows,
transition, intervention), by :func:`embed`: a signed hashing of the text's
tokens into ``emb_dim`` integer buckets (``ucronia.hashembed``). It is deterministic on every
platform and needs no model.

Decision
--------
One slot per tick: where to go next. Options: ``go_<place>`` for every open
place. Context = own row + the place table + the agent's memory partition
(partition read). The query vector embeds the current place and time of
day; each memory scores ``3 * dot(q, emb) + importance - min(age, 20) // 2``
(integers); the top ``top_k`` (score desc, key asc) are rendered with a
coarse age level. A divergent memory that does not make the top-k leaves
the prompt unchanged (exact cutoff).

Transition
----------
Agents move to the chosen place (if it is closed they stay). Each agent
remembers where it went. At each place the agents present are ordered on a
ring by a per-(tick, place, agent) hash; each agent observes the next
``observe`` agents on the ring and remembers them. Moving one agent changes
the observations of its ring neighbours only, at the old and new place.

Interventions
-------------
``plant_memory`` (a rumour about a place, for one agent), ``forget``
(delete one backstory memory), ``close_place`` (every agent reads the place
table: a global intervention), ``move_agent``.

Queries
-------
Visits per place, visits to the first place (scalar), final crowding.
"""

from __future__ import annotations

import random
from typing import Mapping, Sequence

from .. import canonical
from ..hashembed import embed
from ..context import ContextReader
from ..state import StateView
from ..types import (
    AgentId,
    DecisionKey,
    DecisionRequest,
    Intervention,
    Option,
    OptionId,
    Row,
    TableSpec,
    Tick,
    Write,
    frozen_row,
)
from .base import Workload, level

PLACES = ("cafe", "park", "library", "market", "gym", "plaza", "museum", "harbour")
TIMES = ("morning", "midday", "afternoon", "evening")
INJECTED = 1000


def _dot(a: Sequence[int], b: Sequence[int]) -> int:
    return sum(x * y for x, y in zip(a, b))


class MemoryWorkload(Workload):
    name = "memory"
    coupling = "network"

    def __init__(self, params: Mapping) -> None:
        super().__init__({
            "num_agents": 20, "num_places": 6, "memory_size": 20, "emb_dim": 32,
            "top_k": 5, "observe": 2, "seed": 0, **params,
        })
        p = self.params
        if not 2 <= p["num_places"] <= len(PLACES):
            raise ValueError(f"num_places must be in [2, {len(PLACES)}]")
        if p["num_agents"] < 2 or p["top_k"] < 1 or p["emb_dim"] < 1:
            raise ValueError("need num_agents >= 2, top_k >= 1, emb_dim >= 1")

    # ---- helpers ---------------------------------------------------------------

    def _places(self) -> tuple[str, ...]:
        return PLACES[: self.params["num_places"]]

    def _memory_row(self, agent: AgentId, tick: int, n: int, text: str, importance: int) -> Row:
        return frozen_row({"agent": agent, "tick": tick, "n": n, "text": text, "importance": importance,
                           "emb": embed(text, self.params["emb_dim"])})

    def _backstory(self, rng: random.Random, agent: AgentId) -> list[tuple[str, int]]:
        places, n = self._places(), self.params["num_agents"]
        out = []
        for _ in range(self.params["memory_size"]):
            pl, other = rng.choice(places), rng.randrange(n)
            kind = rng.randrange(4)
            if kind == 0:
                text = f"You enjoy spending time at the {pl}."
            elif kind == 1:
                text = f"You once had a long talk with agent{other} at the {pl}."
            elif kind == 2:
                text = f"You find the {pl} too crowded in the {rng.choice(TIMES)}."
            else:
                text = f"You promised agent{other} to meet at the {pl} some {rng.choice(TIMES)}."
            out.append((text, rng.randint(1, 9)))
        return out

    # ---- schema and initial state ----------------------------------------------

    def tables(self) -> Sequence[TableSpec]:
        return (
            TableSpec("place", ("place",), ("name", "open")),
            TableSpec("agent", ("agent",), ("place",)),
            TableSpec("memory", ("agent", "tick", "n"), ("text", "importance", "emb"), partition_fields=("agent",)),
        )

    def initial_rows(self) -> Mapping[str, Sequence[Row]]:
        rng = random.Random(self.params["seed"])
        places = self._places()
        agents, memories = [], []
        for a in self.agents():
            agents.append(frozen_row({"agent": a, "place": rng.randrange(len(places))}))
            for n, (text, imp) in enumerate(self._backstory(rng, a)):
                memories.append(self._memory_row(a, -1, n, text, imp))
        return {
            "place": [frozen_row({"place": i, "name": pl, "open": True}) for i, pl in enumerate(places)],
            "agent": agents,
            "memory": memories,
        }

    def agents(self) -> Sequence[AgentId]:
        return tuple(range(self.params["num_agents"]))

    # ---- decisions ---------------------------------------------------------------

    def prepare(self, key: DecisionKey, reader: ContextReader) -> DecisionRequest:
        p = self.params
        here = reader.get("agent", (key.agent,))["place"]
        places = {k[0]: r for k, r in reader.scan("place")}
        tod = TIMES[key.tick % len(TIMES)]
        q = embed(f"at the {places[here]['name']} in the {tod}", p["emb_dim"])
        scored = []
        for mkey, m in reader.scan("memory", (key.agent,)):
            age = key.tick - m["tick"]
            scored.append((-(3 * _dot(q, m["emb"]) + m["importance"] - min(age, 20) // 2), mkey, m, age))
        scored.sort(key=lambda s: (s[0], s[1]))
        lines = [
            f"You are agent{key.agent}, living in a small town. It is {tod}.",
            f"You are at the {places[here]['name']}.",
            "What you remember:",
        ]
        for _, _, m, age in scored[: p["top_k"]]:
            when = level(age, (2, 6), ("just now", "recently", "a while ago"))
            lines.append(f"- ({when}) {m['text']}")
        if len(scored) == 0:
            lines.append("- (nothing)")
        options = tuple(Option(f"go_{r['name']}", f"Go to the {r['name']}")
                        for _, r in sorted(places.items()) if r["open"])
        if not options:
            options = (Option("stay", "Stay where you are"),)
        return DecisionRequest(key=key, context="\n".join(lines), options=options)

    # ---- dynamics -------------------------------------------------------------------

    def transition(self, tick: Tick, decisions: Mapping[DecisionKey, OptionId], view: StateView) -> list[Write]:
        places = {k[0]: r for k, r in view.scan("place")}
        by_name = {r["name"]: i for i, r in places.items() if r["open"]}
        where = {k[0]: r["place"] for k, r in view.scan("agent")}
        writes: list[Write] = []
        for key, choice in decisions.items():
            a = key.agent
            dest = by_name.get(choice[3:]) if choice.startswith("go_") else None
            if dest is not None and dest != where[a]:
                where[a] = dest
                writes.append(Write("agent", (a,), frozen_row({"agent": a, "place": dest})))
        new: dict[AgentId, list[tuple[str, int]]] = {}
        for key in decisions:
            a = key.agent
            new.setdefault(a, []).append((f"You went to the {places[where[a]]['name']} in the {TIMES[tick % len(TIMES)]}.", 1))
        present: dict[int, list[tuple[str, AgentId]]] = {}
        for a, pl in where.items():
            present.setdefault(pl, []).append((canonical.hexdigest(("ring", self.params["seed"], tick, pl, a), size=8), a))
        for pl, members in sorted(present.items()):
            ring = [a for _, a in sorted(members)]
            name = places[pl]["name"]
            for i, a in enumerate(ring):
                for j in range(1, min(self.params["observe"], len(ring) - 1) + 1):
                    b = ring[(i + j) % len(ring)]
                    new.setdefault(a, []).append((f"You saw agent{b} at the {name}.", 2))
        for a in sorted(new):
            for n, (text, imp) in enumerate(new[a]):
                writes.append(Write("memory", (a, tick, n), self._memory_row(a, tick, n, text, imp)))
        return writes

    # ---- queries and interventions ----------------------------------------------------

    def queries(self) -> Mapping[str, str]:
        first = f"go_{self._places()[0]}"
        return {
            "visits_per_place": (
                "SELECT choice, count(*) AS n FROM decisions GROUP BY choice ORDER BY choice"
            ),
            "visits_first_place": f"SELECT count(*) FILTER (WHERE choice = '{first}') AS visits FROM decisions",
            "max_crowd": (
                "SELECT max(n) AS max_crowd FROM (SELECT place, count(*) AS n FROM state_agent GROUP BY place)"
            ),
        }

    def sample_intervention(self, rng: random.Random, tick: Tick) -> Intervention:
        kind = rng.choice(("plant_memory", "forget", "close_place", "move_agent"))
        a = rng.choice(self.agents())
        places = self._places()
        if kind == "plant_memory":
            pl = rng.choice(places)
            text = f"You heard there will be free music at the {pl} in the {TIMES[(tick + 1) % len(TIMES)]}."
            return Intervention(tick, (Write("memory", (a, tick, INJECTED), self._memory_row(a, tick, INJECTED, text, 8)),),
                                f"rumour about the {pl} to agent{a}")
        if kind == "forget" and self.params["memory_size"] > 0:
            n = rng.randrange(self.params["memory_size"])
            return Intervention(tick, (Write("memory", (a, -1, n), None),), f"agent{a} forgets backstory {n}")
        if kind == "close_place":
            i = rng.randrange(len(places))
            return Intervention(tick, (Write("place", (i,), frozen_row({"place": i, "name": places[i], "open": False})),),
                                f"close the {places[i]}")
        i = rng.randrange(len(places))
        return Intervention(tick, (Write("agent", (a,), frozen_row({"agent": a, "place": i})),), f"move agent{a} to the {places[i]}")
