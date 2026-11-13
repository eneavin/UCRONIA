"""Ollama backend — DEVELOPMENT ONLY (optional, low priority).

Useful to try workloads with a real model on a laptop or on V100 nodes.
NOT valid for exact-mode experiments:
* only top-k logprobs are returned, so a label outside the top-k has no score
  (we would have to assign -inf, which changes the Gumbel-max distribution);
* no documented batch-invariant mode, so scores are not guaranteed
  reproducible;
* serves requests mostly sequentially: too slow beyond a few hundred agents.
``deterministic`` is always False; the engine refuses it in exact mode.
"""

from __future__ import annotations

from typing import Sequence

from .base import ScoringBackend, ScoringRequest, ScoringResult


class OllamaBackend(ScoringBackend):
    def __init__(self, model: str, host: str = "http://localhost:11434", top_logprobs: int = 20) -> None:
        self.model_name, self.host, self.top_logprobs = model, host, top_logprobs

    @property
    def backend_id(self) -> str:
        return f"ollama({self.model_name},top{self.top_logprobs})"

    def score(self, requests: Sequence[ScoringRequest]) -> list[ScoringResult]:
        raise NotImplementedError("optional, dev only")
