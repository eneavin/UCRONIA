"""Exogenous noise of the Gumbel-max structural causal model.

Every decision draws one Gumbel(0, 1) variable per option. The variable is a
pure function of ``(run_seed, agent, tick, slot, option_id)``: no RNG state,
no dependence on processing order, batch composition or the set of other
options. This is what makes a counterfactual well defined (same noise,
different inputs) and lets the incremental engine re-evaluate one decision in
isolation.

Coupled vs independent counterfactuals: a counterfactual run that reuses the
factual ``run_seed`` is *coupled* (the SCM counterfactual); one with a fresh
seed is an independent interventional sample. Experiment 4 compares the two.
"""

from __future__ import annotations

import math

from . import canonical
from .types import AgentId, OptionId, SlotId, Tick

NOISE_VERSION = "ucronia-noise-v1"
_TWO_53 = float(1 << 53)


def uniform(run_seed: int, agent: AgentId, tick: Tick, slot: SlotId, option_id: OptionId) -> float:
    """Uniform(0, 1) variate, strictly inside the open interval."""
    d = canonical.digest((NOISE_VERSION, run_seed, agent, tick, slot, option_id), size=8)
    x = int.from_bytes(d, "big") >> 11  # 53 random bits
    return (x + 0.5) / _TWO_53


def gumbel(run_seed: int, agent: AgentId, tick: Tick, slot: SlotId, option_id: OptionId) -> float:
    """Gumbel(0, 1) variate via inverse CDF."""
    u = uniform(run_seed, agent, tick, slot, option_id)
    return -math.log(-math.log(u))


def keyed_uniform(tag: str, seed: int, agent: AgentId, tick: Tick, slot: SlotId) -> float:
    """Uniform(0, 1) variate for engine-side randomness that is *not* part of
    the SCM (approximate mode: calibration sample, random-score ablation).
    ``tag`` separates streams; nothing here ever touches a choice's noise."""
    d = canonical.digest((NOISE_VERSION, "aux", tag, seed, agent, tick, slot), size=8)
    x = int.from_bytes(d, "big") >> 11
    return (x + 0.5) / _TWO_53
