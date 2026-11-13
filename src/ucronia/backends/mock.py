"""Deterministic hash-based backend for fast CPU tests.

Logits are a pure function of ``(prompt, label)``: equal prompts give equal
scores, any change to a prompt gives unrelated scores. ``temperature``
controls how peaked the distribution is (low temperature -> decisions are
stable under noise; high -> close to uniform).
"""

from __future__ import annotations

from typing import Sequence

from .. import canonical
from ..decision import normalize
from .base import ScoringBackend, ScoringRequest, ScoringResult


class MockBackend(ScoringBackend):
    def __init__(self, temperature: float = 1.0, salt: str = "") -> None:
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.temperature = temperature
        self.salt = salt

    @property
    def backend_id(self) -> str:
        return f"mock(t={self.temperature!r},salt={self.salt!r})"

    @property
    def deterministic(self) -> bool:
        return True

    def score(self, requests: Sequence[ScoringRequest]) -> list[ScoringResult]:
        out = []
        for r in requests:
            raw = tuple(self._logit(r.prompt, lab) for lab in r.labels)
            out.append(ScoringResult(logprobs=normalize(raw), prompt_tokens=len(r.prompt.split()), raw=raw))
        return out

    def _logit(self, prompt: str, label: str) -> float:
        d = canonical.digest(("mock", self.salt, prompt, label), size=8)
        u = int.from_bytes(d, "big") / float(1 << 64)  # [0, 1)
        return (4.0 * u - 2.0) / self.temperature


class SmoothMockBackend(ScoringBackend):
    """Mock whose scores drift in proportion to how much a prompt changed. A test fixture for approximate mode on CPU:
    never a source of paper numbers.

    The logit of a label is the mean, over the prompt's lines, of a hash
    weight in [-1, 1] of (line, label), times ``scale / temperature``.
    Changing m of L lines moves every logit by at most ``2 m scale / (L t)``,
    so small edits rarely flip a choice and large ones often do.
    """

    def __init__(self, temperature: float = 1.0, salt: str = "", scale: float = 6.0) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.temperature, self.salt, self.scale = temperature, salt, scale

    @property
    def backend_id(self) -> str:
        return f"mock_smooth(t={self.temperature!r},salt={self.salt!r},scale={self.scale!r})"

    @property
    def deterministic(self) -> bool:
        return True

    def score(self, requests: Sequence[ScoringRequest]) -> list[ScoringResult]:
        out = []
        for r in requests:
            lines = [ln for ln in r.prompt.split("\n") if ln.strip()]
            raw = tuple(
                self.scale / self.temperature * sum(self._w(ln, lab) for ln in lines) / max(1, len(lines))
                for lab in r.labels
            )
            out.append(ScoringResult(logprobs=normalize(raw), prompt_tokens=len(r.prompt.split()), raw=raw))
        return out

    def _w(self, line: str, label: str) -> float:
        d = canonical.digest(("mock_smooth", self.salt, line, label), size=8)
        return 2.0 * int.from_bytes(d, "big") / float(1 << 64) - 1.0
