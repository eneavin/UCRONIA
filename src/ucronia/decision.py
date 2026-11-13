"""Decision operator: request -> canonical prompt -> option scores -> Gumbel-max choice.

The decision of a slot is a deterministic function of
``(backend_id, rendered prompt, option ids, noise key)``. This is the
property every engine relies on; nothing else may influence a choice.
"""

from __future__ import annotations

import math
import string
from typing import Mapping, Sequence

from . import canonical, noise
from .types import AgentId, DecisionRequest, OptionId, SlotId, Tick

#: Single-character labels shown to the model, assigned in option_id order.
LABELS = string.ascii_uppercase
PROMPT_TEMPLATE_VERSION = "ucronia-prompt-v1"


def labels_for(n: int) -> tuple[str, ...]:
    if n > len(LABELS):
        raise ValueError(f"at most {len(LABELS)} options per decision, got {n}")
    return tuple(LABELS[:n])


def render_prompt(request: DecisionRequest) -> str:
    """Canonical prompt for a decision. The workload only provides the
    context text; the option block and the answer cue are fixed here so that
    every workload uses the same scoring protocol."""
    labels = labels_for(len(request.options))
    lines = [request.context.rstrip(), "", "Options:"]
    lines += [f"{lab}) {opt.text}" for lab, opt in zip(labels, request.options)]
    lines += ["", "Answer with the letter of your choice.", "Answer:"]
    return "\n".join(lines)


def prompt_hash(backend_id: str, prompt: str, option_ids: Sequence[OptionId]) -> str:
    """Hash identifying the scoring input. Equal hash => equal scores."""
    return canonical.hexdigest((PROMPT_TEMPLATE_VERSION, backend_id, prompt, tuple(option_ids)))


def normalize(logits: Sequence[float]) -> tuple[float, ...]:
    """Log-softmax, computed in a fixed order for reproducibility."""
    m = max(logits)
    z = math.fsum(math.exp(x - m) for x in logits)
    lz = m + math.log(z)
    return tuple(x - lz for x in logits)


def choose(
    logprobs: Mapping[OptionId, float],
    run_seed: int,
    agent: AgentId,
    tick: Tick,
    slot: SlotId,
) -> OptionId:
    """Gumbel-max: argmax_k (log p_k + G_k), noise keyed by option identity.

    Ties (measure zero, but possible with -inf scores) are broken by the
    smallest option_id.
    """
    best_id: OptionId | None = None
    best_val = -math.inf
    for oid in sorted(logprobs):
        val = logprobs[oid] + noise.gumbel(run_seed, agent, tick, slot, oid)
        if best_id is None or val > best_val:
            best_id, best_val = oid, val
    assert best_id is not None
    return best_id
