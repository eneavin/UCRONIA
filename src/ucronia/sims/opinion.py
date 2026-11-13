"""Workload 2 — ``opinion``: network coupling.

Agents are coupled through a social graph: a change propagates along edges,
one hop per tick at most (synchronous ticks), so the affected set is bounded
by the k-hop neighbourhood of the intervention.

Schema
------
* ``follows(agent, other)``   (static graph; small-world or scale-free)   partition: (agent,)
* ``account(agent)``          stance (int in [-2, 2])
* ``status(agent)``           banned (bool); a missing row means active    (interventions only)
* ``post(author, tick)``      stance                                       partition: (author,)
* ``feed(agent, rank)``       author, post_tick   (bounded, canonically ordered sample
                              of followed accounts' latest posts; written by transition)
                              partition: (agent,)
* ``notice(agent)``           text                (fact-check labels; interventions only)

Ban and fact-check live in their own tables (not as fields of ``account``)
because an intervention is a set of full-row writes decided before the run:
it cannot know an account's current stance. Every agent starts with one post
at tick ``-1`` stating its initial stance, so feeds are non-empty from tick 0
and ``remove_post`` always has a target.

Decision
--------
One slot per tick for accounts that are not banned (``slots`` point-reads
``status``). Options: ``share`` (post your stance), ``ignore``, ``counter``
(post against the feed's dominant stance), ``shift_up`` / ``shift_down``
(move your stance; not offered at the ends of the scale). Context = own
stance + the agent's ``feed`` partition (partition read) + a point read of
each post in it (a removed post is a miss and is skipped) + any notice.

Transition
----------
Writes a post for share/counter, updates stances, and rebuilds every feed
from the latest existing post of each followed, non-banned account, ranked
by post tick (newest first) with a deterministic hash tie-break; at most
``feed_size`` items.

Interventions
-------------
``remove_post`` (delete a post), ``ban_account`` (status row),
``inject_factcheck`` (notice rows for an account and its followers),
``rewire`` (delete one follows row, insert another).

Queries
-------
Final stance distribution, number of shares per tick.
"""

from __future__ import annotations

import random
from typing import Mapping, Sequence

from .. import canonical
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
    SlotId,
    TableSpec,
    Tick,
    Write,
    frozen_row,
)
from .base import DEFAULT_SLOT, Workload

STANCES = {-2: "strongly against", -1: "against", 0: "undecided", 1: "in favour", 2: "strongly in favour"}
NOTICE = "Fact-check: several recent posts on this topic contain false claims."


class OpinionWorkload(Workload):
    name = "opinion"
    coupling = "network"

    def __init__(self, params: Mapping) -> None:
        super().__init__({
            "num_agents": 50, "graph": "small_world", "k": 4, "p_rewire": 0.1, "m": 2,
            "feed_size": 5, "seed": 0, "topic": "a congestion charge for the city centre",
            **params,
        })
        p = self.params
        if p["graph"] not in ("small_world", "scale_free"):
            raise ValueError(f"unknown graph {p['graph']!r}")
        if p["num_agents"] < 4:
            raise ValueError("num_agents must be >= 4")

    # ---- static structure ------------------------------------------------

    def _graph(self) -> list[tuple[int, int]]:
        """Directed follows edges (agent follows other), sorted. Deterministic in params."""
        p = self.params
        n = p["num_agents"]
        rng = random.Random(canonical.hexdigest(("opinion-graph", p["seed"])))
        und: set[tuple[int, int]] = set()
        if p["graph"] == "small_world":  # Watts-Strogatz
            half = max(1, p["k"] // 2)
            for a in range(n):
                for j in range(1, half + 1):
                    b = (a + j) % n
                    if rng.random() < p["p_rewire"]:
                        b = rng.randrange(n)
                        while b == a or (min(a, b), max(a, b)) in und:
                            b = rng.randrange(n)
                    und.add((min(a, b), max(a, b)))
        else:  # Barabasi-Albert
            m = max(1, p["m"])
            for a in range(m + 1):
                for b in range(a + 1, m + 1):
                    und.add((a, b))
            pool = [x for e in und for x in e]
            for a in range(m + 1, n):
                chosen: set[int] = set()
                while len(chosen) < m:
                    chosen.add(pool[rng.randrange(len(pool))])
                for b in sorted(chosen):
                    und.add((min(a, b), max(a, b)))
                    pool += [a, b]
        return sorted({(a, b) for a, b in und} | {(b, a) for a, b in und})

    def _initial_stance(self, rng: random.Random) -> int:
        return rng.choice((-2, -1, -1, 0, 0, 0, 1, 1, 2))

    # ---- schema and initial state ------------------------------------------

    def tables(self) -> Sequence[TableSpec]:
        return (
            TableSpec("follows", ("agent", "other"), (), partition_fields=("agent",)),
            TableSpec("account", ("agent",), ("stance",)),
            TableSpec("status", ("agent",), ("banned",)),
            TableSpec("post", ("author", "tick"), ("stance",), partition_fields=("author",)),
            TableSpec("feed", ("agent", "rank"), ("author", "post_tick"), partition_fields=("agent",)),
            TableSpec("notice", ("agent",), ("text",)),
        )

    def initial_rows(self) -> Mapping[str, Sequence[Row]]:
        rng = random.Random(self.params["seed"])
        stance = {a: self._initial_stance(rng) for a in self.agents()}
        follows = self._graph()
        posts = {a: [(-1, stance[a])] for a in self.agents()}
        feed_rows = []
        for a in self.agents():
            for rank, (author, pt) in enumerate(self._rank_feed(a, [o for x, o in follows if x == a], posts, set())):
                feed_rows.append(frozen_row({"agent": a, "rank": rank, "author": author, "post_tick": pt}))
        return {
            "follows": [frozen_row({"agent": a, "other": b}) for a, b in follows],
            "account": [frozen_row({"agent": a, "stance": stance[a]}) for a in self.agents()],
            "status": [],
            "post": [frozen_row({"author": a, "tick": -1, "stance": stance[a]}) for a in self.agents()],
            "feed": feed_rows,
            "notice": [],
        }

    def agents(self) -> Sequence[AgentId]:
        return tuple(range(self.params["num_agents"]))

    # ---- decisions -----------------------------------------------------------

    def slots(self, agent: AgentId, tick: Tick, reader: ContextReader) -> Sequence[SlotId]:
        st = reader.get("status", (agent,))
        return () if st is not None and st["banned"] else (DEFAULT_SLOT,)

    def prepare(self, key: DecisionKey, reader: ContextReader) -> DecisionRequest:
        topic = self.params["topic"]
        me = reader.get("account", (key.agent,))
        stance = me["stance"]
        lines = [
            f"You are user{key.agent} on a social network. The topic of the day is {topic}.",
            f"Your current position: {STANCES[stance]}.",
        ]
        notice = reader.get("notice", (key.agent,))
        if notice is not None:
            lines.append(f"Platform notice: {notice['text']}")
        lines.append("Your feed:")
        shown = 0
        for _, item in reader.scan("feed", (key.agent,)):
            post = reader.get("post", (item["author"], item["post_tick"]))
            if post is None:
                continue  # removed since the feed was built
            lines.append(f"- user{item['author']} is {STANCES[post['stance']]}.")
            shown += 1
        if shown == 0:
            lines.append("- (nothing new)")
        options = [
            Option("share", "Post your own position"),
            Option("ignore", "Scroll on without reacting"),
            Option("counter", "Reply arguing against the dominant view in your feed"),
        ]
        if stance < 2:
            options.append(Option("shift_up", "Move your position towards in favour"))
        if stance > -2:
            options.append(Option("shift_down", "Move your position towards against"))
        return DecisionRequest(key=key, context="\n".join(lines), options=tuple(options))

    # ---- dynamics --------------------------------------------------------------

    def _rank_feed(
        self,
        agent: AgentId,
        followed: Sequence[AgentId],
        posts: Mapping[AgentId, Sequence[tuple[int, int]]],
        banned: set[AgentId],
    ) -> list[tuple[AgentId, int]]:
        """Latest post of each followed, non-banned account; newest first,
        hash tie-break; at most feed_size items."""
        cands = []
        for o in followed:
            if o in banned or not posts.get(o):
                continue
            pt = max(t for t, _ in posts[o])
            tie = canonical.hexdigest(("feed", self.params["seed"], agent, o), size=8)
            cands.append((-pt, tie, o, pt))
        cands.sort()
        return [(o, pt) for _, _, o, pt in cands[: self.params["feed_size"]]]

    def transition(self, tick: Tick, decisions: Mapping[DecisionKey, OptionId], view: StateView) -> list[Write]:
        writes: list[Write] = []
        new_posts: dict[AgentId, int] = {}
        for key, choice in decisions.items():
            a = key.agent
            stance = view.get("account", (a,))["stance"]
            if choice == "share":
                new_posts[a] = stance
            elif choice == "counter":
                dom = 0
                for _, item in view.scan("feed", (a,)):
                    post = view.get("post", (item["author"], item["post_tick"]))
                    if post is not None:
                        dom += post["stance"]
                new_posts[a] = -1 if dom > 0 else (1 if dom < 0 else stance)
            elif choice == "shift_up":
                writes.append(Write("account", (a,), frozen_row({"agent": a, "stance": min(2, stance + 1)})))
            elif choice == "shift_down":
                writes.append(Write("account", (a,), frozen_row({"agent": a, "stance": max(-2, stance - 1)})))
        for a, s in sorted(new_posts.items()):
            writes.append(Write("post", (a, tick), frozen_row({"author": a, "tick": tick, "stance": s})))

        banned = {k[0] for k, r in view.scan("status") if r["banned"]}
        posts: dict[AgentId, list[tuple[int, int]]] = {}
        for (author, pt), r in view.scan("post"):
            posts.setdefault(author, []).append((pt, r["stance"]))
        for a, s in new_posts.items():
            posts.setdefault(a, []).append((tick, s))
        followed: dict[AgentId, list[AgentId]] = {}
        for (a, o), _ in view.scan("follows"):
            followed.setdefault(a, []).append(o)
        for a in self.agents():
            old = view.scan("feed", (a,))
            new = self._rank_feed(a, followed.get(a, []), posts, banned)
            for rank, (author, pt) in enumerate(new):
                writes.append(Write("feed", (a, rank), frozen_row({"agent": a, "rank": rank, "author": author, "post_tick": pt})))
            for (_, rank), _ in old:
                if rank >= len(new):
                    writes.append(Write("feed", (a, rank), None))
        return writes

    # ---- queries and interventions --------------------------------------------

    def queries(self) -> Mapping[str, str]:
        return {
            "stance_distribution": "SELECT stance, count(*) AS n FROM state_account GROUP BY stance ORDER BY stance",
            "mean_stance": "SELECT avg(stance) AS mean_stance FROM state_account",
            "shares_per_tick": (
                "SELECT tick, count(*) FILTER (WHERE choice = 'share') AS shares FROM decisions GROUP BY tick ORDER BY tick"
            ),
        }

    def sample_intervention(self, rng: random.Random, tick: Tick) -> Intervention:
        kind = rng.choice(("remove_post", "ban_account", "inject_factcheck", "rewire"))
        a = rng.choice(self.agents())
        if kind == "remove_post":
            pt = rng.choice([-1] + list(range(tick)))
            return Intervention(tick, (Write("post", (a, pt), None),), f"remove_post ({a}, {pt})")
        if kind == "ban_account":
            return Intervention(tick, (Write("status", (a,), frozen_row({"agent": a, "banned": True})),), f"ban {a}")
        graph = self._graph()
        if kind == "inject_factcheck":
            targets = sorted({a} | {x for x, o in graph if o == a})
            writes = tuple(Write("notice", (x,), frozen_row({"agent": x, "text": NOTICE})) for x in targets)
            return Intervention(tick, writes, f"factcheck around {a}")
        mine = [o for x, o in graph if x == a]
        others = [o for o in self.agents() if o != a and o not in mine]
        writes: list[Write] = []
        if mine:
            writes.append(Write("follows", (a, rng.choice(mine)), None))
        if others:
            o = rng.choice(others)
            writes.append(Write("follows", (a, o), frozen_row({"agent": a, "other": o})))
        return Intervention(tick, tuple(writes), f"rewire {a}")
