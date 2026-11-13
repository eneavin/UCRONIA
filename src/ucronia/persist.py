"""Persistence of runs and of in-progress runs (checkpoints).

Pickle with one registration: state rows are read-only ``MappingProxyType``
views, which pickle as a call to ``types.frozen_row`` on a plain dict.
Writes are atomic (temporary file in the same directory, then rename), so a
killed job never leaves a truncated file behind.

Pickle files are only ever read back by this code base; never load files
from elsewhere.
"""

from __future__ import annotations

import copyreg
import os
import pickle
import tempfile
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .types import frozen_row

copyreg.pickle(MappingProxyType, lambda m: (frozen_row, (dict(m),)))


def save(obj: Any, path: str | os.PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def load(path: str | os.PathLike) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)
