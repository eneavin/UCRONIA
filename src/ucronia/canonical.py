"""Canonical, platform-independent encoding and hashing.

Used for noise keys, prompt hashes and state comparison. Two values encode to
the same bytes iff they are equal *and* of the same type (``1`` and ``1.0``
and ``True`` are distinct). Floats are encoded by their IEEE-754 bits, so
``0.0`` and ``-0.0`` differ and NaN is rejected.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Mapping
from typing import Any

_TAG_NONE = b"N"
_TAG_FALSE = b"F"
_TAG_TRUE = b"T"
_TAG_INT = b"I"
_TAG_FLOAT = b"D"
_TAG_STR = b"S"
_TAG_TUPLE = b"U"
_TAG_MAP = b"M"


def encode(value: Any) -> bytes:
    """Canonical byte encoding of a value made of None/bool/int/float/str,
    tuples/lists of those, and mappings with string keys (sorted)."""
    out = bytearray()
    _encode(value, out)
    return bytes(out)


def _encode(v: Any, out: bytearray) -> None:
    if v is None:
        out += _TAG_NONE
    elif v is True:
        out += _TAG_TRUE
    elif v is False:
        out += _TAG_FALSE
    elif isinstance(v, int):
        s = str(v).encode()
        out += _TAG_INT + struct.pack(">I", len(s)) + s
    elif isinstance(v, float):
        if math.isnan(v):
            raise ValueError("NaN is not allowed in canonical values")
        out += _TAG_FLOAT + struct.pack(">d", v)
    elif isinstance(v, str):
        b = v.encode("utf-8")
        out += _TAG_STR + struct.pack(">I", len(b)) + b
    elif isinstance(v, (tuple, list)):
        out += _TAG_TUPLE + struct.pack(">I", len(v))
        for x in v:
            _encode(x, out)
    elif isinstance(v, Mapping):
        keys = sorted(v.keys())
        if not all(isinstance(k, str) for k in keys):
            raise TypeError("mapping keys must be str")
        out += _TAG_MAP + struct.pack(">I", len(keys))
        for k in keys:
            _encode(k, out)
            _encode(v[k], out)
    else:
        raise TypeError(f"type {type(v).__name__} has no canonical encoding")


def equal(a: Any, b: Any) -> bool:
    """``encode(a) == encode(b)``, without encoding (hot path of state
    comparisons). Raises like ``encode`` on values it cannot encode."""
    ta, tb = type(a), type(b)
    if a is None or b is None:
        return a is None and b is None
    if ta is bool or tb is bool:
        return ta is tb and a is b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) or math.isnan(b):
            raise ValueError("NaN is not allowed in canonical values")
        return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if a.keys() != b.keys():
            return False
        if not all(isinstance(k, str) for k in a):
            raise TypeError("mapping keys must be str")
        return all(equal(a[k], b[k]) for k in a)
    # different kinds (e.g. int vs float, str vs tuple): never equal, but
    # still reject values without a canonical encoding
    encode(a)
    encode(b)
    return False


def digest(value: Any, size: int = 16) -> bytes:
    """BLAKE2b digest of the canonical encoding."""
    return hashlib.blake2b(encode(value), digest_size=size).digest()


def hexdigest(value: Any, size: int = 16) -> str:
    return digest(value, size).hex()
