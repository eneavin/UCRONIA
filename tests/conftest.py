"""Shared test helpers."""

from __future__ import annotations

from typing import Mapping, Sequence

import pytest

from ucronia.types import Key, Row, TableSpec, frozen_row


class DictView:
    """Minimal StateView over plain dicts, for unit tests that must not depend
    on the (M1) StateStore."""

    def __init__(self, specs: Sequence[TableSpec], rows: Mapping[str, Sequence[Mapping]]) -> None:
        self._specs = {s.name: s for s in specs}
        self._data: dict[str, dict[Key, Row]] = {s.name: {} for s in specs}
        for table, rs in rows.items():
            spec = self._specs[table]
            for r in rs:
                self._data[table][spec.key_of(r)] = frozen_row(r)

    def spec(self, table: str) -> TableSpec:
        return self._specs[table]

    def get(self, table: str, key: Key) -> Row | None:
        return self._data[table].get(tuple(key))

    def scan(self, table: str, partition: Key | None = None):
        spec = self._specs[table]
        items = sorted(self._data[table].items())
        if partition is None:
            return items
        return [(k, r) for k, r in items if spec.partition_of(k) == tuple(partition)]


@pytest.fixture
def dict_view():
    return DictView
