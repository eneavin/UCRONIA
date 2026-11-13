"""Signed feature hashing of text into integer vectors.

Deterministic on every platform, no model. Used by the ``memory`` workload
(memory embeddings) and by the semantic-caching baseline of
approximate mode.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Sequence

from . import canonical


@lru_cache(maxsize=1 << 16)
def _token_bucket(token: str, dim: int) -> tuple[int, int]:
    h = int(canonical.hexdigest(("memory-emb", token), size=8), 16)
    return h % dim, 1 if (h >> 32) & 1 else -1


def tokens(text: str) -> list[str]:
    return text.lower().replace(".", " ").replace(",", " ").split()


def embed(text: str, dim: int) -> tuple[int, ...]:
    """Signed feature hashing of the lower-case tokens of ``text``."""
    v = [0] * dim
    for tok in tokens(text):
        i, s = _token_bucket(tok, dim)
        v[i] += s
    return tuple(v)


def cosine(a: Sequence[int], b: Sequence[int]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 1.0 if na == nb else 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)
