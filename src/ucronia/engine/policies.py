"""Reuse policies: the only thing that differs between engines.

The executor (executor.py) runs the same tick loop for every engine; for
each tick and agent it asks the policy what to do. Keeping one loop makes the
equivalence argument local to the policy and lets the four engines be
compared like for like.

For ticks ``t >= t0`` the possible actions on one decision are, from
cheapest to most expensive:

1. REUSE_CLEAN – take the factual record as is, without calling
   ``prepare`` (no reads, no rendering, no backend call). Valid iff the
   factual read-set (schedule + slot) does not intersect D_t.
2. REUSE_HASH  – call ``prepare``, render, hash; if the hash equals the
   factual record's hash, take the factual scores and choice. Valid because
   the choice is a function of (prompt hash, noise key).
3. COMPUTE     – call the backend and choose with Gumbel-max.

Ticks ``t < t0`` are REPLAYED from the factual run by every counterfactual
engine (state forked at t0; nothing before t0 can differ).

| policy              | t < t0   | t >= t0                                   |
|---------------------|----------|-------------------------------------------|
| FullPolicy          | compute  | compute (from tick 0, no factual needed)  |
| ForkPolicy          | replay   | compute everything                        |
| PromptCachePolicy   | replay   | prepare everything; REUSE_HASH or COMPUTE |
| IncrementalPolicy   | replay   | REUSE_CLEAN if read-set ∩ D_t = ∅, else   |
|                     |          | REUSE_HASH or COMPUTE  (UCRONIA)          |

Important: PromptCachePolicy and IncrementalPolicy make
exactly the same backend calls. UCRONIA's additional saving is in everything
that is not a backend call — context construction, state reads, rendering,
log writes — which drops from O(N·T) to O(affected), and in the affected-set
information that the approximate and multi-query modes build on.
"""

from __future__ import annotations

from enum import Enum


class Action(str, Enum):
    REPLAY = "replay"
    REUSE_CLEAN = "reuse_clean"
    REUSE_HASH = "reuse_hash"
    COMPUTE = "compute"


class Policy:
    """A reuse policy is a set of permissions; the executor applies them.

    * ``needs_factual``: start from the factual run (fork its store at t0 and
      REPLAY ticks < t0); otherwise simulate from tick 0.
    * ``reuse_hash``: after re-preparing a decision, reuse the factual scores
      and choice if the prompt hash is unchanged (REUSE_HASH).
    * ``reuse_clean``: maintain the dirty set D_t and reuse a decision
      without preparing it if its factual read-set does not intersect D_t
      (REUSE_CLEAN); also reuse the factual slot list when the agent's
      schedule read-set is clean.
    """

    name: str = "abstract"
    needs_factual: bool = True
    reuse_hash: bool = False
    reuse_clean: bool = False


class FullPolicy(Policy):
    name = "full"
    needs_factual = False


class ForkPolicy(Policy):
    name = "fork"


class PromptCachePolicy(Policy):
    name = "prompt_cache"
    reuse_hash = True


class IncrementalPolicy(Policy):
    name = "ucronia"
    reuse_hash = True
    reuse_clean = True
