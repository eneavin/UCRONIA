"""vLLM backend for experiments.

* Set ``VLLM_BATCH_INVARIANT=1`` *before* importing vllm; requires NVIDIA
  compute capability >= 8.0 (A30/A100/L40S/H100/RTX 30xx-40xx; not V100/T4).
* Prefer models from vLLM's batch-invariance validated list
  (e.g. Qwen2.5-7B/14B-Instruct, Qwen3-8B, Llama-3.1-8B-Instruct).
* Enable automatic prefix caching: prompts of one workload share long
  prefixes (persona, instructions).
* Scoring: generate exactly one token with logprobs for the
  label tokens. Check in the installed version whether next-token logprobs can
  be restricted to given token ids (e.g. via ``allowed_token_ids`` or a logits
  processor) and whether the returned logprobs are pre- or post-processing.
  Fallback: prompt_logprobs of ``prompt + label`` per label.
* ``deterministic`` returns True only if batch invariance is active and the
  startup self-check (same prompts, batch sizes 1/8/64, shuffled) passed.
"""

from __future__ import annotations

from typing import Sequence

from .base import ScoringBackend, ScoringRequest, ScoringResult


class VLLMBackend(ScoringBackend):
    def __init__(self, model: str, dtype: str = "bfloat16", max_model_len: int = 4096, enable_prefix_caching: bool = True) -> None:
        self.model_name, self.dtype = model, dtype
        self.max_model_len, self.enable_prefix_caching = max_model_len, enable_prefix_caching

    @property
    def backend_id(self) -> str:
        return f"vllm({self.model_name},{self.dtype},batch-invariant,next-token-labels)"

    def score(self, requests: Sequence[ScoringRequest]) -> list[ScoringResult]:
        raise NotImplementedError("vLLM backend: not implemented")
