"""
DuckDB connection management for drone prediction.
Provides context managers for read/write connections with proper configuration.
"""
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional
import time

import pandas as pd

import duckdb

from backend.config import settings


@contextmanager
def get_connection(
    db_path: Optional[str | Path] = None,
    read_only: bool = False,
) -> Generator[duckdb.DuckDBPyConnection, None, None]:
    """
    Context manager for DuckDB connection.

    Args:
        db_path: Path to database file. Defaults to settings.db_path.
        read_only: If True, opens in read-only mode (safe for concurrent reads).

    Yields:
        DuckDB connection with proper configuration.
    """
    path = str(db_path or settings.db_path)
    con = None
    if read_only:
        con = duckdb.connect(path, read_only=True)
    else:
        last_error = None
        for attempt in range(20):
            try:
                con = duckdb.connect(path, read_only=False)
                break
            except (duckdb.IOException, duckdb.Error) as error:
                last_error = error
                time.sleep(0.25)
        if con is None:
            raise last_error or RuntimeError(f"Не удалось открыть БД для записи: {path}")

    # Set timezone for consistent timestamp handling
    con.execute(f"SET TimeZone = '{settings.timezone}'")

    try:
        yield con
    finally:
        con.close()


@contextmanager
def get_read_connection(
    db_path: Optional[str | Path] = None,
) -> Generator[duckdb.DuckDBPyConnection, None, None]:
    """Read-only connection for API queries (concurrent-safe)."""
    with get_connection(db_path, read_only=True) as con:
        yield con


@contextmanager
def get_write_connection(
    db_path: Optional[str | Path] = None,
) -> Generator[duckdb.DuckDBPyConnection, None, None]:
    """Read-write connection for pipeline/scheduler (single writer)."""
    with get_connection(db_path, read_only=False) as con:
        yield con


def execute_query(
    query: str,
    params: Optional[list] = None,
    db_path: Optional[str | Path] = None,
    read_only: bool = True,
) -> list:
    """
    Execute a SELECT query and return results as list of tuples.

    Args:
        query: SQL query string with ? placeholders.
        params: Query parameters.
        db_path: Database path.
        read_only: Use read-only connection.

    Returns:
        List of result rows as tuples.
    """
    with get_connection(db_path, read_only) as con:
        return con.execute(query, params or []).fetchall()


def execute_query_df(
    query: str,
    params: Optional[list] = None,
    db_path: Optional[str | Path] = None,
    read_only: bool = True,
) -> pd.DataFrame:
    """
    Execute a SELECT query and return results as pandas DataFrame.

    Requires pandas to be installed.
    """
    import pandas as pd

    with get_connection(db_path, read_only) as con:
        return con.execute(query, params or []).df()


def table_exists(
    table_name: str,
    db_path: Optional[str | Path] = None,
) -> bool:
    """Check if a table exists in the database."""
    with get_connection(db_path, read_only=True) as con:
        result = con.execute(
            """
            SELECT 1 FROM information_schema.tables
            WHERE table_schema = 'main' AND table_name = ?
            """,
            [table_name],
        ).fetchone()
        return result is not None


def get_table_schema(
    table_name: str,
    db_path: Optional[str | Path] = None,
) -> list[tuple]:
    """Get column names and types for a table."""
    with get_connection(db_path, read_only=True) as con:
        return con.execute(f"DESCRIBE {table_name}").fetchall()


if __name__ == "__main__":
    # Quick test
    with get_read_connection() as con:
        tables = con.execute("SHOW TABLES").fetchall()
        print("Tables:", tables)