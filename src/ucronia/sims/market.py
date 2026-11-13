"""Workload 3 — ``market``: global coupling (stress test).

Every agent reads the same price tuple, so any change to the price dirties
every agent. This is the expected worst case for incremental propagation; it
measures how much the discretized rendering (price level + trend) and the
exact prompt-hash cutoff still save, and where they stop helping.

All money is integer (cents) and the tax is in basis points, so the state
and the transition are exact; prompts show only discretized levels.

Schema
------
* ``market(id)``      price, prev_price                 (single tuple, id 0; written by transition)
* ``policy(id)``      tax_bps                           (single tuple, id 0; interventions only)
* ``shock(tick)``     pct                               (price shock applied by the transition of ``tick``;
                                                         interventions only)
* ``agent(agent)``    cash, holdings, risk               (written by transition)
* ``message(agent)``  text                              (information interventions)

Tax and shocks are separate tables because an intervention is a set of
full-row writes decided before the run and cannot know the current price.

Decision
--------
One slot per tick: ``buy_small``, ``buy_large``, ``hold``, ``sell_small``,
``sell_large``; buying is offered only if affordable at the current price
(tax included), selling only up to the current holdings. Context = price
level (relative to the initial price) and trend, the tax rate, own cash and
holdings levels, risk persona, any message.

Transition
----------
Trades execute at the start-of-tick price (tax added to buys, deducted from
sells). Net demand moves the price linearly, clipped to ±``max_move_pct``;
then the shock of the tick, if any, is applied.

Interventions
-------------
``tax`` (policy row), ``supply_shock`` (shock row at the intervention tick),
``inform`` (message rows to a random 10%).

Queries
-------
Price path, Gini coefficient of final wealth.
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

RISKS = ("cautious", "balanced", "aggressive")
QTY = {"buy_small": 1, "buy_large": 5, "hold": 0, "sell_small": -1, "sell_large": -5}
MESSAGES = (
    "Analyst note: the market is expected to fall soon.",
    "Analyst note: the market is expected to rise soon.",
    "Rumour: a large investor is about to sell.",
)


class MarketWorkload(Workload):
    name = "market"
    coupling = "global"

    def __init__(self, params: Mapping) -> None:
        super().__init__({
            "num_agents": 50, "seed": 0, "price0": 10_000, "cash0": 200_000, "holdings0": 10,
            "impact_pct_per_unit": 1, "max_move_pct": 10,
            **params,
        })

    # ---- schema and initial state ------------------------------------------

    def tables(self) -> Sequence[TableSpec]:
        return (
            TableSpec("market", ("id",), ("price", "prev_price")),
            TableSpec("policy", ("id",), ("tax_bps",)),
            TableSpec("shock", ("tick",), ("pct",)),
            TableSpec("agent", ("agent",), ("cash", "holdings", "risk")),
            TableSpec("message", ("agent",), ("text",)),
        )

    def initial_rows(self) -> Mapping[str, Sequence[Row]]:
        p = self.params
        rng = random.Random(p["seed"])
        agents = []
        for a in self.agents():
            agents.append(frozen_row({
                "agent": a,
                "cash": p["cash0"] * rng.choice((1, 2, 3)) // 2,
                "holdings": rng.randrange(0, 2 * p["holdings0"] + 1),
                "risk": RISKS[rng.randrange(len(RISKS))],
            }))
        return {
            "market": [frozen_row({"id": 0, "price": p["price0"], "prev_price": p["price0"]})],
            "policy": [frozen_row({"id": 0, "tax_bps": 0})],
            "shock": [],
            "agent": agents,
            "message": [],
        }

    def agents(self) -> Sequence[AgentId]:
        return tuple(range(self.params["num_agents"]))

    # ---- decisions -----------------------------------------------------------

    @staticmethod
    def _buy_cost(qty: int, price: int, tax_bps: int) -> int:
        gross = qty * price
        return gross + gross * tax_bps // 10_000

    def prepare(self, key: DecisionKey, reader: ContextReader) -> DecisionRequest:
        p = self.params
        m = reader.get("market", (0,))
        tax = reader.get("policy", (0,))["tax_bps"]
        me = reader.get("agent", (key.agent,))
        price, prev = m["price"], m["prev_price"]
        price_lv = level(price / p["price0"], (0.7, 0.9, 1.1, 1.3), ("very low", "low", "normal", "high", "very high"))
        trend = level(price / prev, (0.95, 0.99, 1.01, 1.05),
                      ("falling sharply", "falling", "stable", "rising", "rising sharply"))
        cash_lv = level(me["cash"] / p["cash0"], (0.5, 1.5), ("little", "some", "plenty of"))
        hold_lv = level(me["holdings"], (1, 5, 15), ("no", "a few", "several", "many"))
        lines = [
            f"You are a {me['risk']} investor trading a single stock.",
            f"The price is {price_lv} compared with its usual level, and {trend} since yesterday.",
            f"A transaction tax of {tax} basis points applies to every trade." if tax else "There is no transaction tax.",
            f"You have {cash_lv} cash and {hold_lv} shares.",
        ]
        msg = reader.get("message", (key.agent,))
        if msg is not None:
            lines.append(f"News: {msg['text']}")
        options = [Option("hold", "Do nothing today")]
        for oid, text in (("buy_small", "Buy 1 share"), ("buy_large", "Buy 5 shares")):
            if self._buy_cost(QTY[oid], price, tax) <= me["cash"]:
                options.append(Option(oid, text))
        for oid, text in (("sell_small", "Sell 1 share"), ("sell_large", "Sell 5 shares")):
            if -QTY[oid] <= me["holdings"]:
                options.append(Option(oid, text))
        return DecisionRequest(key=key, context="\n".join(lines), options=tuple(options))

    # ---- dynamics --------------------------------------------------------------

    def transition(self, tick: Tick, decisions: Mapping[DecisionKey, OptionId], view: StateView) -> list[Write]:
        p = self.params
        m = view.get("market", (0,))
        tax = view.get("policy", (0,))["tax_bps"]
        price = m["price"]
        writes: list[Write] = []
        net = 0
        for key, choice in decisions.items():
            q = QTY[choice]
            if q == 0:
                continue
            me = view.get("agent", (key.agent,))
            gross = abs(q) * price
            fee = gross * tax // 10_000
            cash = me["cash"] - gross - fee if q > 0 else me["cash"] + gross - fee
            writes.append(Write("agent", (key.agent,), frozen_row({**me, "cash": cash, "holdings": me["holdings"] + q})))
            net += q
        n = max(1, len(self.agents()))
        # Linear impact: impact_pct_per_unit percent per unit of net demand per 100 agents, clipped.
        move_bp = net * p["impact_pct_per_unit"] * 100 * 100 // n
        cap = p["max_move_pct"] * 100
        move_bp = max(-cap, min(cap, move_bp))
        new = price + price * move_bp // 10_000
        shock = view.get("shock", (tick,))
        if shock is not None:
            new = new + new * shock["pct"] // 100
        new = max(1, new)
        writes.append(Write("market", (0,), frozen_row({"id": 0, "price": new, "prev_price": price})))
        return writes

    # ---- queries and interventions --------------------------------------------

    def queries(self) -> Mapping[str, str]:
        return {
            "price_path": "SELECT valid_from AS tick, price FROM history_market ORDER BY tick",
            "final_price": "SELECT price FROM state_market",
            "wealth_gini": (
                "WITH w AS (SELECT a.cash + a.holdings * m.price AS x FROM state_agent a, state_market m), "
                "s AS (SELECT count(*) AS n, avg(x) AS mu FROM w) "
                "SELECT sum(abs(w1.x - w2.x)) / (2 * s.n * s.n * s.mu) AS gini "
                "FROM w w1, w w2, s GROUP BY s.n, s.mu"
            ),
        }

    def sample_intervention(self, rng: random.Random, tick: Tick) -> Intervention:
        kind = rng.choice(("tax", "supply_shock", "inform"))
        if kind == "tax":
            bps = rng.choice((50, 100, 200, 500))
            return Intervention(tick, (Write("policy", (0,), frozen_row({"id": 0, "tax_bps": bps})),), f"tax {bps} bps")
        if kind == "supply_shock":
            pct = rng.choice((-20, -10, 10, 20))
            return Intervention(tick, (Write("shock", (tick,), frozen_row({"tick": tick, "pct": pct})),), f"shock {pct}%")
        text = MESSAGES[rng.randrange(len(MESSAGES))]
        targets = sorted(rng.sample(list(self.agents()), max(1, len(self.agents()) // 10)))
        writes = tuple(Write("message", (a,), frozen_row({"agent": a, "text": text})) for a in targets)
        return Intervention(tick, writes, f"inform {len(targets)} agents")
