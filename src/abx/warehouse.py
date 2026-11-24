"""Build the DuckDB warehouse: raw -> staging -> marts, then run the SQL data tests.

Every ``.sql`` file in ``sql/staging`` and ``sql/marts`` is one model, run in file-name
order. Every file in ``sql/tests`` is a query that must return **zero rows**; a test
that returns rows stops the build (dbt-style). The small marts that the analysis
needs are exported to ``data/processed/`` and committed, so most of the report can be
rebuilt without the 300 MB download.
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb

from .config import DATA_PROCESSED, DATA_RAW, SOURCES, SQL_DIR, WAREHOUSE

log = logging.getLogger(__name__)

# marts small enough to commit (rows): exported as parquet
EXPORTS = [
    "marts.criteo_arms",
    "marts.criteo_cells",
    "marts.criteo_feature_bins",
    "marts.criteo_file_blocks",
    "marts.asos_snapshots",
    "marts.asos_final",
    "staging.asos",
]


class DataTestError(AssertionError):
    pass


def connect(path: Path | str = WAREHOUSE) -> duckdb.DuckDBPyConnection:
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute("SET enable_progress_bar = false")
    return con


def run_sql_dir(con: duckdb.DuckDBPyConnection, folder: Path) -> None:
    """Execute every model in ``folder`` in file-name order."""
    for path in sorted(folder.glob("*.sql")):
        log.info("  model %s", path.stem)
        con.execute(path.read_text(encoding="utf-8"))


def run_data_tests(con: duckdb.DuckDBPyConnection, folder: Path = SQL_DIR / "tests") -> dict:
    """Run every data test; raise if any returns rows. Returns {test: n_failing_rows}."""
    results = {}
    for path in sorted(folder.glob("*.sql")):
        n = len(con.execute(path.read_text(encoding="utf-8")).fetchall())
        results[path.stem] = n
        log.info("  test %-45s %s", path.stem, "PASS" if n == 0 else f"FAIL ({n} rows)")
    failed = {k: v for k, v in results.items() if v}
    if failed:
        raise DataTestError(f"SQL data tests failed: {failed}")
    return results


def load_raw(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("CREATE SCHEMA IF NOT EXISTS raw")
    criteo = (DATA_RAW / "criteo" / SOURCES["criteo"]["file"]).as_posix()
    asos = (DATA_RAW / "asos" / SOURCES["asos"]["file"]).as_posix()
    log.info("loading raw.criteo (13.98M rows)")
    con.execute(
        f"CREATE OR REPLACE TABLE raw.criteo AS SELECT * FROM read_csv('{criteo}', header=true)"
    )
    con.execute(f"CREATE OR REPLACE TABLE raw.asos AS SELECT * FROM read_parquet('{asos}')")


def build(path: Path | str = WAREHOUSE) -> dict:
    con = connect(path)
    load_raw(con)
    for layer in ("staging", "marts"):
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {layer}")
        log.info("building %s", layer)
        run_sql_dir(con, SQL_DIR / layer)
    log.info("running SQL data tests")
    results = run_data_tests(con)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    for table in EXPORTS:
        schema, name = table.split(".")
        out = DATA_PROCESSED / f"{name if schema == 'marts' else schema + '_' + name}.parquet"
        con.execute(f"COPY {table} TO '{out.as_posix()}' (FORMAT parquet)")
    con.close()
    return results


def read_mart(name: str):
    """Read a committed mart from ``data/processed`` (no warehouse needed)."""
    import pandas as pd

    return pd.read_parquet(DATA_PROCESSED / f"{name}.parquet")
