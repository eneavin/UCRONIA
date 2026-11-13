"""Name -> workload class. Never imported by the engine."""

from __future__ import annotations

from typing import Mapping

from .base import Workload
from .commute import CommuteWorkload
from .hello import HelloWorkload
from .market import MarketWorkload
from .memory import MemoryWorkload
from .opinion import OpinionWorkload

REGISTRY: dict[str, type[Workload]] = {
    w.name: w for w in (HelloWorkload, CommuteWorkload, OpinionWorkload, MarketWorkload, MemoryWorkload)
}


def make(name: str, params: Mapping | None = None) -> Workload:
    return REGISTRY[name](params or {})
