"""Workload 1 — ``commute``: aggregate / spatial coupling.

Agents are coupled only through shared aggregates (edge loads -> congestion
levels). A local intervention (one closed edge) should affect few agents
directly; propagation happens through congestion on alternative routes.

Road network: a ``grid x grid`` lattice, nodes ``r * grid + c``, one
directed edge per neighbour pair in each direction. Departures happen in
``slots`` discrete time slots; congestion is per (edge, departure slot).

Schema
------
* ``edge(u, v)``             capacity, free_time, closed     (static unless intervened)
* ``load(u, v, dep)``        flow, time                      (written by transition; analytics only)
* ``congestion(u, v, dep)``  level                           (written by transition; read by decisions)
* ``agent(agent)``           home, work, persona, last_level (memory written by transition)
* ``route(agent, route)``    edges (tuple of (u, v)), mode, base_time      partition: (agent,)
* ``trip(agent)``            option, mode, time              (written by transition; analytics only)
* ``message(agent)``         text                            (broadcast interventions)

Discretizing in the transition (``congestion.level``) rather than only at
rendering keeps the dirty set coarse: a flow change that leaves the level
unchanged does not dirty the tuple decisions read. Likewise ``load`` and
``trip`` hold the continuous quantities for queries and are never read by
``prepare``.

Decision
--------
One slot per day. Options: ``"<route>@<dep>"`` for every route whose edges
are all open (route x departure slot), plus ``"home"`` (work from home),
always available. Context = persona, yesterday's travel-time level, for each
candidate route its number of segments and the count of segments per
congestion level at that departure slot (point reads of ``congestion`` and
``edge`` tuples), and any message. Routes are read as the agent's ``route``
partition, so an added transit route is a partition change.

Transition
----------
Edge flows per departure slot from chosen car routes; BPR travel time
``free_time * (1 + alpha * (flow / capacity) ** 4)`` (written as a product,
not ``**``, so it is bit-identical across platforms). Transit routes take
``base_time``; ``home`` takes no trip. Each agent's experienced level is the
ratio of travel time to the free-flow time of the chosen route.

Interventions
-------------
``close_edge``, ``reduce_capacity`` (halved), ``add_transit`` (insert route
rows for the agents living in one grid row), ``broadcast`` (insert message
rows for a random subset). All are persistent: the transition never writes
``edge``, ``route`` or ``message``.

Queries
-------
Mean travel time per persona, mode share, flow on the most loaded edge.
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
    Option,
    OptionId,
    Row,
    TableSpec,
    Tick,
    Write,
    frozen_row,
)
from .base import Workload, level

PERSONAS = (
    "a punctual office worker who hates being late",
    "a flexible freelancer who dislikes traffic",
    "a parent who drops the children at school first",
    "a student on a tight budget",
)
CONGESTION_LEVELS = ("free", "moderate", "heavy", "jammed")
CONGESTION_THRESHOLDS = (0.5, 0.9, 1.3)          # flow / capacity
TIME_LEVELS = ("fast", "normal", "slow", "very slow")
TIME_THRESHOLDS = (1.1, 1.5, 2.5)                # travel time / free-flow time
HOME = "home"
MESSAGES = (
    "City notice: roadworks downtown this week, expect delays.",
    "City notice: public transport is free this week.",
    "Your employer asks everyone to avoid the morning peak.",
)


class CommuteWorkload(Workload):
    name = "commute"
    coupling = "aggregate"

    def __init__(self, params: Mapping) -> None:
        super().__init__({
            "num_agents": 50, "grid": 5, "routes_per_agent": 4, "slots": 2, "seed": 0,
            "capacity": 6, "free_time": 2, "alpha": 0.15, "transit_time": 12,
            **params,
        })
        p = self.params
        if p["grid"] < 3:
            raise ValueError("grid must be >= 3")
        if p["slots"] < 1 or p["slots"] > 4:
            raise ValueError("slots must be in [1, 4]")
        if 1 + (p["routes_per_agent"] + 1) * p["slots"] > 26:
            raise ValueError("too many options: 1 + (routes_per_agent + 1) * slots must be <= 26")
        # Departure slot names: static, derived from params only.
        self._deps = tuple(f"d{i}" for i in range(p["slots"]))

    # ---- static structure ------------------------------------------------

    def _node(self, r: int, c: int) -> int:
        return r * self.params["grid"] + c

    def _edges(self) -> list[tuple[int, int]]:
        g = self.params["grid"]
        out = []
        for r in range(g):
            for c in range(g):
                if c + 1 < g:
                    out += [(self._node(r, c), self._node(r, c + 1)), (self._node(r, c + 1), self._node(r, c))]
                if r + 1 < g:
                    out += [(self._node(r, c), self._node(r + 1, c)), (self._node(r + 1, c), self._node(r, c))]
        return sorted(out)

    def _random_path(self, rng: random.Random, home: int, work: int) -> tuple[tuple[int, int], ...]:
        """A random monotone lattice path from home to work."""
        g = self.params["grid"]
        r0, c0 = divmod(home, g)
        r1, c1 = divmod(work, g)
        dr, dc = (1 if r1 > r0 else -1), (1 if c1 > c0 else -1)
        moves = ["r"] * abs(r1 - r0) + ["c"] * abs(c1 - c0)
        rng.shuffle(moves)
        path, r, c = [], r0, c0
        for m in moves:
            nr, nc = (r + dr, c) if m == "r" else (r, c + dc)
            path.append((self._node(r, c), self._node(nr, nc)))
            r, c = nr, nc
        return tuple(path)

    def _deps_label(self, dep: str) -> str:
        return ("7:00", "7:30", "8:00", "8:30")[int(dep[1:])]

    # ---- schema and initial state ------------------------------------------

    def tables(self) -> Sequence[TableSpec]:
        return (
            TableSpec("edge", ("u", "v"), ("capacity", "free_time", "closed")),
            TableSpec("load", ("u", "v", "dep"), ("flow", "time")),
            TableSpec("congestion", ("u", "v", "dep"), ("level",)),
            TableSpec("agent", ("agent",), ("home", "work", "persona", "last_level")),
            TableSpec("route", ("agent", "route"), ("edges", "mode", "base_time"), partition_fields=("agent",)),
            TableSpec("trip", ("agent",), ("option", "mode", "time")),
            TableSpec("message", ("agent",), ("text",)),
        )

    def initial_rows(self) -> Mapping[str, Sequence[Row]]:
        p = self.params
        rng = random.Random(p["seed"])
        g = p["grid"]
        edges = self._edges()
        edge_rows = [
            frozen_row({"u": u, "v": v, "capacity": p["capacity"], "free_time": p["free_time"], "closed": False})
            for u, v in edges
        ]
        load_rows, cong_rows = [], []
        for u, v in edges:
            for d in self._deps:
                load_rows.append(frozen_row({"u": u, "v": v, "dep": d, "flow": 0, "time": float(p["free_time"])}))
                cong_rows.append(frozen_row({"u": u, "v": v, "dep": d, "level": CONGESTION_LEVELS[0]}))
        agent_rows, route_rows = [], []
        for a in self.agents():
            while True:
                home, work = rng.randrange(g * g), rng.randrange(g * g)
                hr, hc = divmod(home, g)
                wr, wc = divmod(work, g)
                if abs(hr - wr) + abs(hc - wc) >= 2:
                    break
            agent_rows.append(frozen_row({
                "agent": a, "home": home, "work": work,
                "persona": PERSONAS[rng.randrange(len(PERSONAS))], "last_level": TIME_LEVELS[1],
            }))
            paths: list[tuple] = []
            for _ in range(4 * p["routes_per_agent"]):
                path = self._random_path(rng, home, work)
                if path not in paths:
                    paths.append(path)
                if len(paths) == p["routes_per_agent"]:
                    break
            for i, path in enumerate(paths):
                route_rows.append(frozen_row({"agent": a, "route": f"r{i}", "edges": path, "mode": "car", "base_time": 0}))
        return {
            "edge": edge_rows, "load": load_rows, "congestion": cong_rows,
            "agent": agent_rows, "route": route_rows, "trip": [], "message": [],
        }

    def agents(self) -> Sequence[AgentId]:
        return tuple(range(self.params["num_agents"]))

    # ---- decisions -----------------------------------------------------------

    def prepare(self, key: DecisionKey, reader: ContextReader) -> DecisionRequest:
        me = reader.get("agent", (key.agent,))
        if me is None:
            raise ValueError(f"commute: agent {key.agent} missing")
        lines = [
            f"You are {me['persona']}. Every morning you choose how and when to travel to work.",
            f"Yesterday your commute was {me['last_level']}.",
        ]
        msg = reader.get("message", (key.agent,))
        if msg is not None:
            lines.append(f"Message received: {msg['text']}")
        options = [Option(HOME, "Work from home today")]
        lines.append("")
        lines.append("Your routes (congestion seen yesterday at each departure time):")
        for (_, route), r in reader.scan("route", (key.agent,)):
            if r["mode"] == "transit":
                for d in self._deps:
                    oid = f"{route}@{d}"
                    options.append(Option(oid, f"Take public transport ({route}), leaving at {self._deps_label(d)}"))
                lines.append(f"- {route}: public transport, about {r['base_time']} minutes, not affected by traffic.")
                continue
            if any(reader.get("edge", e)["closed"] for e in r["edges"]):
                continue  # a closed road: the route is not an option today
            n = len(r["edges"])
            for d in self._deps:
                counts = {lv: 0 for lv in CONGESTION_LEVELS}
                for (u, v) in r["edges"]:
                    counts[reader.get("congestion", (u, v, d))["level"]] += 1
                summary = ", ".join(f"{counts[lv]} {lv}" for lv in CONGESTION_LEVELS if counts[lv])
                lines.append(f"- {route} leaving at {self._deps_label(d)}: {n} road segments ({summary}).")
                options.append(Option(f"{route}@{d}", f"Drive via {route}, leaving at {self._deps_label(d)}"))
        return DecisionRequest(key=key, context="\n".join(lines), options=tuple(options))

    # ---- dynamics --------------------------------------------------------------

    def transition(self, tick: Tick, decisions: Mapping[DecisionKey, OptionId], view: StateView) -> list[Write]:
        p = self.params
        flows: dict[tuple[int, int, str], int] = {}
        trips: list[tuple[AgentId, str, Row | None, str]] = []
        for key, choice in decisions.items():
            if choice == HOME:
                trips.append((key.agent, choice, None, ""))
                continue
            route, dep = choice.split("@")
            r = view.get("route", (key.agent, route))
            trips.append((key.agent, choice, r, dep))
            if r["mode"] == "car":
                for (u, v) in r["edges"]:
                    flows[(u, v, dep)] = flows.get((u, v, dep), 0) + 1

        writes: list[Write] = []
        times: dict[tuple[int, int, str], float] = {}
        for (_, e) in view.scan("edge"):
            u, v = e["u"], e["v"]
            for d in self._deps:
                flow = flows.get((u, v, d), 0)
                x = flow / e["capacity"]
                t_edge = e["free_time"] * (1.0 + p["alpha"] * (x * x * x * x))
                times[(u, v, d)] = t_edge
                writes.append(Write("load", (u, v, d), frozen_row({"u": u, "v": v, "dep": d, "flow": flow, "time": t_edge})))
                lv = level(x, CONGESTION_THRESHOLDS, CONGESTION_LEVELS)
                writes.append(Write("congestion", (u, v, d), frozen_row({"u": u, "v": v, "dep": d, "level": lv})))

        for agent, choice, r, dep in trips:
            me = view.get("agent", (agent,))
            if r is None:
                mode, t_trip, lv = "home", 0.0, me["last_level"]
            elif r["mode"] == "transit":
                mode, t_trip = "transit", float(r["base_time"])
                lv = TIME_LEVELS[1]
            else:
                mode = "car"
                t_trip = 0.0
                free = 0.0
                for (u, v) in r["edges"]:
                    t_trip += times[(u, v, dep)]
                    free += view.get("edge", (u, v))["free_time"]
                lv = level(t_trip / free, TIME_THRESHOLDS, TIME_LEVELS)
            writes.append(Write("agent", (agent,), frozen_row({**me, "last_level": lv})))
            writes.append(Write("trip", (agent,), frozen_row({"agent": agent, "option": choice, "mode": mode, "time": t_trip})))
        return writes

    # ---- queries and interventions --------------------------------------------

    def queries(self) -> Mapping[str, str]:
        return {
            "mean_time_by_persona": (
                "SELECT a.persona, avg(t.time) AS mean_time FROM state_trip t "
                "JOIN state_agent a USING (agent) WHERE t.mode <> 'home' GROUP BY a.persona ORDER BY a.persona"
            ),
            "mode_share": "SELECT mode, count(*) AS n FROM state_trip GROUP BY mode ORDER BY mode",
            "max_edge_flow": "SELECT max(flow) AS max_flow FROM state_load",
            "mean_time": "SELECT avg(time) AS mean_time FROM state_trip WHERE mode <> 'home'",
        }

    def sample_intervention(self, rng: random.Random, tick: Tick) -> Intervention:
        p = self.params
        kind = rng.choice(("close_edge", "reduce_capacity", "add_transit", "broadcast"))
        if kind in ("close_edge", "reduce_capacity"):
            u, v = rng.choice(self._edges())
            row = {"u": u, "v": v, "capacity": p["capacity"], "free_time": p["free_time"], "closed": False}
            if kind == "close_edge":
                row["closed"] = True
            else:
                row["capacity"] = max(1, p["capacity"] // 2)
            return Intervention(tick, (Write("edge", (u, v), frozen_row(row)),), f"{kind} {u}->{v}")
        if kind == "add_transit":
            g = p["grid"]
            row_idx = rng.randrange(g)
            homes = self.initial_rows()["agent"]
            writes = tuple(
                Write("route", (a["agent"], "t0"), frozen_row({
                    "agent": a["agent"], "route": "t0", "edges": (), "mode": "transit", "base_time": p["transit_time"],
                }))
                for a in homes if a["home"] // g == row_idx
            )
            return Intervention(tick, writes, f"add_transit row {row_idx}")
        text = MESSAGES[rng.randrange(len(MESSAGES))]
        targets = sorted(rng.sample(list(self.agents()), max(1, len(self.agents()) // 10)))
        writes = tuple(Write("message", (a,), frozen_row({"agent": a, "text": text})) for a in targets)
        return Intervention(tick, writes, f"broadcast to {len(targets)} agents")
