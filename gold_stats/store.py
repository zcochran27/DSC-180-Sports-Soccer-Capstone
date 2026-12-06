"""Write the two gold tables to MotherDuck (only after the validation gate has been reviewed).

    store.write(con, match_table, gold)
"""
MATCH_TABLE = "wyscout.player_match_adjusted_stats"
GOLD_TABLE = "wyscout.player_term_gold_stats"


def _write(con, frame, name, key):
    con.register("gold_frame", frame)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM gold_frame")
    con.unregister("gold_frame")
    n, unique = con.execute(f"SELECT count(*), count(DISTINCT ({', '.join(f'"{k}"' for k in key)})) FROM {name}").fetchone()
    if n != len(frame) or unique != n:
        raise RuntimeError(f"{name}: wrote {n} rows ({unique} unique keys), expected {len(frame)}")
    print(f"{name}: {n:,} rows, {frame.shape[1]} columns", flush=True)


def write(con, match_table, gold):
    _write(con, match_table, MATCH_TABLE, ["match_id", "player_id"])
    _write(con, gold, GOLD_TABLE, ["player_id", "year", "term"])


ARCHETYPE_DEFINITIONS = "wyscout.player_archetype_definitions"


def live_gold_keys(con):
    """(player_id, year, term) of the live gold table, to check the local gold.parquet before replacing it."""
    return con.execute(f"SELECT player_id, year, term FROM {GOLD_TABLE}").df()


def write_archetypes(con, gold_with_archetypes, definitions):
    """Replace the gold table (now with the archetype columns) and write the archetype lookup table."""
    _write(con, gold_with_archetypes, GOLD_TABLE, ["player_id", "year", "term"])
    _write(con, definitions, ARCHETYPE_DEFINITIONS, ["gender", "group", "dimension", "archetype_id"])
