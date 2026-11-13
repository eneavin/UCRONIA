"""Small DuckDB helpers shared by the exporters (state.py, log.py)."""

from __future__ import annotations


def create_table(con, name: str, table) -> None:
    """Create or replace DuckDB table ``name`` from a pyarrow Table."""
    tmp = f"__ucronia_tmp_{name}"
    con.register(tmp, table)
    try:
        con.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM "{tmp}"')
    finally:
        con.unregister(tmp)
