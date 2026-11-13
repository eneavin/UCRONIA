"""Scoring backend interface.

A backend turns a rendered prompt into one normalized log-probability per
option. It never samples: sampling is done outside the model by Gumbel-max
(decision.choose), so the backend only needs to return *deterministic* scores.

Contract (checked by experiments/check_determinism.py):
* scores for a request depend only on ``(backend_id, prompt, labels)``;
* in particular they do not depend on batch size, batch composition or order.
``backend_id`` must identify model, revision, dtype and scoring method, since
it is part of every prompt hash.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True, slots=True)
class ScoringRequest:
    prompt: str                 # output of decision.render_prompt
    labels: tuple[str, ...]     # single-token labels, aligned with the options


@dataclass(frozen=True, slots=True)
class ScoringResult:
    logprobs: tuple[float, ...]  # normalized over the labels, aligned with them
    prompt_tokens: int = 0       # for metrics
    raw: tuple[float, ...] = ()  # unnormalized label logits, for debugging/approx mode


class ScoringBackend(ABC):
    @property
    @abstractmethod
    def backend_id(self) -> str:
        """Stable identifier: model, revision, dtype, scoring method."""

    @abstractmethod
    def score(self, requests: Sequence[ScoringRequest]) -> list[ScoringResult]:
        """Score a batch. Results are aligned with ``requests``."""

    @property
    def deterministic(self) -> bool:
        """True if the backend guarantees batch-invariant, bit-reproducible
        scores (required for exact-mode equivalence claims)."""
        return False
