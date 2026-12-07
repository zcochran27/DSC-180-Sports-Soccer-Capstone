"""MotherDuck access for the transfer tables: open a connection, create the schema, upsert rows."""
from pathlib import Path

import pandas as pd

SCHEMA_SQL = Path(__file__).parent / "schema.sql"


def connect():
    from low_minute_player_analysis import common
    return common.connect()


def ensure_schema(con):
    con.execute(SCHEMA_SQL.read_text(encoding="utf-8"))


def upsert(con, table, frame, key, keep=("first_seen",)):
    """Insert rows into transfers.<table>; rows whose key exists are updated, except the `keep` columns
    (so first_seen stays the date we first saw the row). Returns the number of rows that are new."""
    if frame.empty:
        return 0
    frame = frame.drop_duplicates(key, keep="last").reset_index(drop=True)
    name = f"transfers.{table}"
    cols = list(frame.columns)
    quoted = ", ".join(f'"{c}"' for c in cols)
    key_list = ", ".join(f'"{k}"' for k in key)
    before = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
    updates = ", ".join(f'"{c}" = excluded."{c}"' for c in cols if c not in key and c not in keep)
    con.register("_upsert_rows", frame)
    try:
        conflict = f"DO UPDATE SET {updates}" if updates else "DO NOTHING"
        con.execute(f"INSERT INTO {name} ({quoted}) SELECT {quoted} FROM _upsert_rows "
                    f"ON CONFLICT ({key_list}) {conflict}")
    finally:
        con.unregister("_upsert_rows")
    return con.execute(f"SELECT count(*) FROM {name}").fetchone()[0] - before


def write_table(con, frame, name, key):
    """CREATE OR REPLACE a table from a frame and check that it holds every row once (gold_stats/store.py)."""
    con.register("_frame", frame)
    try:
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _frame")
    finally:
        con.unregister("_frame")
    n, unique = con.execute(f"SELECT count(*), count(DISTINCT ({', '.join(f'"{k}"' for k in key)})) "
                            f"FROM {name}").fetchone()
    if n != len(frame) or unique != n:
        raise RuntimeError(f"{name}: wrote {n} rows ({unique} unique keys), expected {len(frame)}")


def read(con, sql):
    return con.execute(sql).df()


def now():
    return pd.Timestamp.now(tz="UTC").tz_localize(None).floor("s")
