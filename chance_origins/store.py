"""Write chance results to MotherDuck (schema wyscout).

Tables
  wyscout.chances        one row per chance                     PK (match_id, shot_event_id)
  wyscout.chance_events  events inside each chance, with features PK (match_id, shot_event_id, event_id)
Columns added to the existing stat tables (total_<stem> and per-90 average_<stem>, see match_stats.py)
  wyscout.player_match_stats   match_stats.PLAYER_STEMS
  wyscout.team_match_stats     match_stats.TEAM_STEMS

The stat columns are written with UPDATE (never INSERT OR REPLACE), so no other column is touched. Every
stat row of a processed match gets a value (0 when the player / team had no chance). Each processed match is
logged in wyscout.ingest_log as entity 'chances', so run_matches() can be stopped and resumed.

Reload gotcha: `python -m wyscout.load --stages match-data` rewrites stat rows for reloaded matches. Run
stale_matches(con) afterwards and re-run those matches (run_matches(con, match_ids=..., force=True)).

From a notebook:
    con = common.connect()
    store.run_matches(con)                 # every match with events not yet done
"""
import time

import pandas as pd

from chance_origins import event_data, match_stats
from chance_origins.involvement import build_tables

ENTITY = "chances"

CHANCES_DDL = """
CREATE TABLE IF NOT EXISTS wyscout.chances (
    match_id BIGINT, shot_event_id BIGINT, period VARCHAR, shot_event_num INTEGER,
    team_id BIGINT, opponent_team_id BIGINT, shot_player_id BIGINT, shot_x DOUBLE, shot_y DOUBLE,
    chance_xg DOUBLE, chance_goal BOOLEAN, chance_on_target BOOLEAN, is_own_goal BOOLEAN,
    n_shots_in_chain INTEGER, root_shot_event_id BIGINT, last_shot_event_id BIGINT,
    origin_event_id BIGINT, origin_type_primary VARCHAR, origin_category VARCHAR, origin_team_id BIGINT,
    origin_player_id BIGINT, origin_x DOUBLE, origin_y DOUBLE, origin_possession_id BIGINT,
    is_set_piece BOOLEAN, turnover BOOLEAN, turnover_player_id BIGINT, turnover_starter_id BIGINT,
    events_to_shot INTEGER, seconds_to_shot DOUBLE,
    PRIMARY KEY (match_id, shot_event_id)
)"""
CHANCE_EVENTS_DDL = """
CREATE TABLE IF NOT EXISTS wyscout.chance_events (
    match_id BIGINT, shot_event_id BIGINT, event_id BIGINT, team_id BIGINT, player_id BIGINT,
    side VARCHAR, type_primary VARCHAR, period VARCHAR, event_num INTEGER, order_in_chance INTEGER,
    events_before_shot INTEGER, seconds_before_shot DOUBLE, is_origin BOOLEAN, is_shot BOOLEAN,
    is_last_shot BOOLEAN, is_shot_assist BOOLEAN, is_turnover BOOLEAN, counts_as_touch BOOLEAN,
    is_missed_def_duel BOOLEAN, loc_x DOUBLE, loc_y DOUBLE, end_x DOUBLE, end_y DOUBLE,
    origin_category VARCHAR, chance_xg DOUBLE, chance_goal BOOLEAN,
    PRIMARY KEY (match_id, shot_event_id, event_id)
)"""

SCOPES = {
    "player": {"table": "player_match_stats", "key": "player_id", "stems": match_stats.PLAYER_STEMS},
    "team": {"table": "team_match_stats", "key": "team_id", "stems": match_stats.TEAM_STEMS},
}


def ensure_tables(con):
    con.execute(CHANCES_DDL)
    con.execute(CHANCE_EVENTS_DDL)
    for spec in SCOPES.values():
        for stem in spec["stems"]:
            for prefix in ("total_", "average_"):
                con.execute(f'ALTER TABLE wyscout.{spec["table"]} ADD COLUMN IF NOT EXISTS "{prefix}{stem}" DOUBLE')


def stat_rows(con, scope, match_ids):
    """Key columns + exposure inputs of the stat table for these matches."""
    from wyscout.rollup import EXPOSURE_STATS
    spec = SCOPES[scope]
    have = {r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema='wyscout' AND table_name=?",
        [spec["table"]]).fetchall()}
    cols = [c for s in EXPOSURE_STATS for c in (f"total_{s}", f"average_{s}") if c in have]
    if scope == "player" and "total_minutes_tagged" in have:
        cols.append("total_minutes_tagged")
    sql = (f"SELECT match_id, {spec['key']}, {', '.join(cols)} FROM wyscout.{spec['table']} "
           f"WHERE match_id IN (SELECT UNNEST(?)) AND {spec['key']} IS NOT NULL")
    return con.execute(sql, [list(match_ids)]).df()


def process_matches(con, match_ids):
    """Detect chances for these matches. Returns dict of frames: chances, chance_events, player, team."""
    events = event_data.load_events(con, match_ids)
    chances, chance_events = build_tables(events)
    out = {"chances": chances, "chance_events": chance_events, "n_events": len(events)}
    raw = {"player": match_stats.player_stats(chances, chance_events), "team": match_stats.team_stats(chances)}
    for scope, spec in SCOPES.items():
        rows = stat_rows(con, scope, match_ids)
        out[scope] = match_stats.complete(rows, raw[scope], spec["stems"], scope)
        key = ["match_id", spec["key"]]
        missing = raw[scope].merge(rows[key], on=key, how="left", indicator=True)
        out[f"{scope}_without_stat_row"] = int((missing["_merge"] == "left_only").sum())
    return out


def _insert(con, table, df):
    if df.empty:
        return
    con.register("_chance_df", df)
    try:
        cols = ", ".join(f'"{c}"' for c in df.columns)
        con.execute(f"INSERT INTO wyscout.{table} ({cols}) SELECT {cols} FROM _chance_df")
    finally:
        con.unregister("_chance_df")


def _update(con, scope, df):
    spec = SCOPES[scope]
    if df.empty:
        return
    value_cols = [c for c in df.columns if c not in ("match_id", spec["key"])]
    df = df.copy()
    df[value_cols] = df[value_cols].astype("Float64")   # NaN -> NULL
    sets = ", ".join(f'"{c}" = s."{c}"' for c in value_cols)
    con.register("_chance_stats", df)
    try:
        con.execute(f"""UPDATE wyscout.{spec['table']} AS t SET {sets} FROM _chance_stats AS s
                        WHERE t.match_id = s.match_id AND t.{spec['key']} = s.{spec['key']}""")
    finally:
        con.unregister("_chance_stats")


def write_matches(con, match_ids, result):
    """Replace these matches' rows in chances / chance_events and update the stat-table columns."""
    ids = [int(m) for m in match_ids]
    con.execute("BEGIN TRANSACTION")
    try:
        for table in ("chance_events", "chances"):
            con.execute(f"DELETE FROM wyscout.{table} WHERE match_id IN (SELECT UNNEST(?))", [ids])
        _insert(con, "chances", result["chances"])
        _insert(con, "chance_events", result["chance_events"])
        _update(con, "player", result["player"])
        _update(con, "team", result["team"])
        counts = result["chances"].groupby("match_id").size()
        log = pd.DataFrame({"entity": ENTITY, "key": [str(m) for m in ids], "status": "ok", "http_code": None,
                            "rows": [int(counts.get(m, 0)) for m in ids]})
        con.register("_chance_log", log)
        con.execute("INSERT OR REPLACE INTO wyscout.ingest_log (entity, key, status, http_code, rows) "
                    "SELECT entity, key, status, http_code, rows FROM _chance_log")
        con.unregister("_chance_log")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


def done_matches(con):
    return {int(r[0]) for r in con.execute(
        "SELECT key FROM wyscout.ingest_log WHERE entity = ? AND status = 'ok'", [ENTITY]).fetchall()}


def run_matches(con, match_ids=None, batch_size=200, force=False, write=True):
    """Detect and store chances in batches. match_ids None = every match with events. Returns a summary
    frame with one row per batch. write=False only detects (nothing is changed in the database)."""
    if write:
        ensure_tables(con)
    match_ids = event_data.matches_with_events(con) if match_ids is None else [int(m) for m in match_ids]
    if not force and write:
        done = done_matches(con)
        match_ids = [m for m in match_ids if m not in done]
    print(f"chances: {len(match_ids):,} matches to process")
    summary = []
    for start in range(0, len(match_ids), batch_size):
        batch = match_ids[start:start + batch_size]
        t0 = time.time()
        result = process_matches(con, batch)
        t1 = time.time()
        if write:
            write_matches(con, batch, result)
        summary.append({"batch": start // batch_size, "matches": len(batch), "events": result["n_events"],
                        "chances": len(result["chances"]), "chance_events": len(result["chance_events"]),
                        "players_without_stat_row": result["player_without_stat_row"],
                        "teams_without_stat_row": result["team_without_stat_row"],
                        "detect_sec": round(t1 - t0, 1), "write_sec": round(time.time() - t1, 1)})
        print(f"  {start + len(batch):,}/{len(match_ids):,} matches, {len(result['chances']):,} chances "
              f"({t1 - t0:.0f}s detect, {time.time() - t1:.0f}s write)")
    return pd.DataFrame(summary)


def stale_matches(con):
    """Matches with events whose team stat rows have no chance values (e.g. reloaded since the last run)."""
    has_col = con.execute("SELECT count(*) FROM information_schema.columns WHERE table_schema='wyscout' "
                          "AND table_name='team_match_stats' AND column_name='total_chances'").fetchone()[0]
    if not has_col:
        return event_data.matches_with_events(con)
    return [int(r[0]) for r in con.execute("""
        SELECT DISTINCT s.match_id FROM wyscout.team_match_stats s
        WHERE s.total_chances IS NULL AND s.match_id IN (SELECT DISTINCT match_id FROM wyscout.events)
        ORDER BY 1""").fetchall()]
