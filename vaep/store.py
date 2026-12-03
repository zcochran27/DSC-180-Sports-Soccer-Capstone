"""Write VAEP to MotherDuck in its own tables (the existing stat tables are not touched).

  wyscout.vaep_values               one row per credited Wyscout event (match_id, event_id is unique):
                                      credit_type 'action'       every converted action (NULL values when
                                                                 status is not 'priced')
                                      credit_type 'duel_mirror'  the defender's event of a linked ground duel:
                                                                 -vaep of the attacker's action,
                                                                 linked_event_id = the attacker's event
  wyscout.player_match_vaep_stats   match_id, player_id (+ team_id, season_id, comp_id, year, term, minutes)
  wyscout.team_match_vaep_stats     match_id, team_id (+ opponent_team_id, season_id, comp_id, year, term)
  wyscout.player_term_vaep_stats    player_id, year, term -> joins to wyscout.player_term_stats
  wyscout.team_term_vaep_stats      team_id, year, term   -> joins to wyscout.team_term_stats

The stat tables are rebuilt in full (CREATE OR REPLACE) from the local Parquet in vaep/outputs/oof/stats/,
so a match-data reload of the main stat tables does not affect them.

    con = common.connect()
    store.write_event_table(con)
    store.write_stat_tables(con)
"""
import time

import pandas as pd

from vaep import match_tables, oof_scoring, phase_stats, player_team_stats, term_tables

# column -> type of wyscout.vaep_values; PROB_COLUMNS only exist for sources with probabilities
EVENT_SCHEMA = {
    "match_id": "BIGINT", "event_id": "BIGINT", "credit_type": "VARCHAR", "linked_event_id": "BIGINT",
    "action_id": "INTEGER", "source_event_ids": "VARCHAR", "gender": "VARCHAR", "year": "INTEGER",
    "term": "VARCHAR", "period_id": "INTEGER", "time_seconds": "DOUBLE", "team_id": "BIGINT",
    "player_id": "BIGINT", "type_name": "VARCHAR", "result_name": "VARCHAR", "bodypart_name": "VARCHAR",
    "p_scores": "DOUBLE", "p_concedes": "DOUBLE", "p_scores_before": "DOUBLE", "p_concedes_before": "DOUBLE",
    "offensive_value": "DOUBLE", "defensive_value": "DOUBLE", "vaep_value": "DOUBLE", "status": "VARCHAR",
    "reset_reason": "VARCHAR", "individual_credit_eligible": "BOOLEAN", "is_goal": "BOOLEAN", "model": "VARCHAR",
}
PROB_COLUMNS = ["p_scores", "p_concedes", "p_scores_before", "p_concedes_before", "reset_reason"]


def event_columns(source=oof_scoring):
    return [c for c in EVENT_SCHEMA if source.HAS_PROBABILITIES or c not in PROB_COLUMNS]


def event_ddl(source=oof_scoring):
    cols = ", ".join(f"{c} {EVENT_SCHEMA[c]}" for c in event_columns(source))
    return f"CREATE TABLE IF NOT EXISTS wyscout.vaep_values ({cols}, PRIMARY KEY (match_id, event_id))"


# ---------------------------------------------------------------- event table

def event_rows(season, source=oof_scoring):
    """The season's action rows plus one duel_mirror row per linked defender event."""
    values = source.load_values([season])
    gender, year, term = source.season_parts(season)
    values["gender"], values["year"], values["term"] = gender, year, term
    actions = values.rename(columns={"game_id": "match_id", "source_event_id": "event_id"})
    actions["credit_type"] = "action"
    actions["linked_event_id"] = None

    links = player_team_stats.duel_counterparts(player_team_stats.priced(values),
                                                match_tables.raw_identities(season, source))
    mirror = pd.DataFrame({
        "match_id": links["game_id"], "event_id": links["counterpart_event_id"], "credit_type": "duel_mirror",
        "linked_event_id": links["source_event_id"], "action_id": links["action_id"],
        "source_event_ids": links["source_event_ids"], "gender": gender, "year": year, "term": term,
        "period_id": links["period_id"], "time_seconds": links["time_seconds"],
        "team_id": links["counterpart_team_id"], "player_id": links["counterpart_player_id"],
        "type_name": links["type_name"], "result_name": links["result_name"],
        "bodypart_name": links["bodypart_name"],
        "offensive_value": -links["defensive_value"], "defensive_value": -links["offensive_value"],
        "vaep_value": -links["vaep_value"], "status": links["status"],
        "individual_credit_eligible": True, "is_goal": False})
    if source.HAS_PROBABILITIES:
        # the defender's view: their scoring chance is the attacker's conceding chance and vice versa
        mirror["p_scores"], mirror["p_concedes"] = links["p_concedes"], links["p_scores"]
        mirror["p_scores_before"] = links["p_concedes_before"]
        mirror["p_concedes_before"] = links["p_scores_before"]
        mirror["reset_reason"] = links["reset_reason"]
    out = pd.concat([actions, mirror], ignore_index=True)
    out["model"] = source.model_name(season)
    for col in ("match_id", "event_id", "team_id", "player_id"):
        out[col] = out[col].astype("int64")
    out["linked_event_id"] = pd.to_numeric(out["linked_event_id"]).astype("Int64")
    if out.duplicated(["match_id", "event_id"]).any():
        raise ValueError(f"{season}: duplicate (match_id, event_id) in the event table")
    return out[event_columns(source)]


def write_event_table(con, seasons=None, batch_size=300, source=oof_scoring, replace=False):
    """Write each season's matches to wyscout.vaep_values (delete then insert, per batch of matches).

    replace=True drops the table first (needed when switching to a source with different columns)."""
    if replace:
        con.execute("DROP TABLE IF EXISTS wyscout.vaep_values")
    con.execute(event_ddl(source))
    columns = ", ".join(event_columns(source))
    for season in seasons or source.seasons():
        rows = event_rows(season, source)
        match_ids = sorted(rows["match_id"].unique())
        t0 = time.time()
        for start in range(0, len(match_ids), batch_size):
            ids = match_ids[start:start + batch_size]
            part = rows[rows["match_id"].isin(ids)]
            con.register("_vaep_events", part)
            try:
                con.execute("BEGIN TRANSACTION")
                con.execute("DELETE FROM wyscout.vaep_values WHERE match_id IN (SELECT UNNEST(?))",
                            [[int(m) for m in ids]])
                con.execute(f"INSERT INTO wyscout.vaep_values SELECT {columns} FROM _vaep_events")
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
            finally:
                con.unregister("_vaep_events")
        mirrors = int((rows["credit_type"] == "duel_mirror").sum())
        print(f"{season}: {len(rows):,} event rows ({mirrors:,} duel_mirror), {len(match_ids):,} matches "
              f"({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------- stat tables

STAT_TABLES = {
    "player_match_vaep_stats": ("player", "match"), "team_match_vaep_stats": ("team", "match"),
    "player_term_vaep_stats": ("player", "term"), "team_term_vaep_stats": ("team", "term"),
}
# Links added from the existing tables: player rows get team_id / season_id / comp_id / minutes from
# wyscout.player_match_stats; team rows get opponent / season_id / comp_id from wyscout.matches.
LINK_SQL = {
    "player_match_vaep_stats": """SELECT l.match_id, l.player_id, s.team_id, s.season_id, s.comp_id, l.gender, l.year, l.term,
            s.total_minutes_tagged AS minutes_tagged, l.exposure, {stats}
        FROM _vaep_local l JOIN wyscout.player_match_stats s USING (match_id, player_id)""",
    "team_match_vaep_stats": """SELECT l.match_id, l.team_id,
            CASE WHEN m.home_team_id = l.team_id THEN m.away_team_id ELSE m.home_team_id END AS opponent_team_id,
            m.season_id, m.comp_id, l.gender, l.year, l.term, l.exposure, {stats}
        FROM _vaep_local l JOIN wyscout.matches m USING (match_id)""",
    "player_term_vaep_stats": "SELECT * FROM _vaep_local",
    "team_term_vaep_stats": "SELECT * FROM _vaep_local",
}


# The database holds Fall 2021+ only (cleanup of 2026-12-03); the local tables still have the older seasons.
MIN_YEAR, TERMS = 2021, ("Fall",)


def in_db_scope(local):
    return local[(local["year"] >= MIN_YEAR) & local["term"].isin(TERMS)]


def write_stat_tables(con, source=oof_scoring):
    """CREATE OR REPLACE the four VAEP stat tables from the local match / term tables (database scope rows
    only). Returns row counts."""
    counts = {}
    for table, (scope, level) in STAT_TABLES.items():
        local = match_tables.load(scope, source) if level == "match" else term_tables.load(scope, source)
        local = in_db_scope(local)
        cols = match_tables.stat_columns(scope)
        if phase_stats.has_phase_columns(local):
            cols = cols + phase_stats.columns(scope)     # VAEP by phase of play
        stat_cols = ", ".join(f"l.{c}" for c in cols)
        con.register("_vaep_local", local)
        try:
            con.execute(f"CREATE OR REPLACE TABLE wyscout.{table} AS "
                        + LINK_SQL[table].format(stats=stat_cols) + " ORDER BY ALL")
        finally:
            con.unregister("_vaep_local")
        counts[table] = con.execute(f"SELECT count(*) FROM wyscout.{table}").fetchone()[0]
        if counts[table] != len(local):
            raise ValueError(f"{table}: {counts[table]:,} rows written, {len(local):,} local")
        print(f"wyscout.{table}: {counts[table]:,} rows")
    return counts


# ---------------------------------------------------------------- removing the earlier column write

def remove_stat_table_columns(con):
    """Undo the first write (2026-12-03): drop the VAEP columns from the existing stat tables and delete
    the 'vaep' ingest_log and stat_formulas rows."""
    for table in ("player_match_stats", "team_match_stats", "player_term_stats", "team_term_stats"):
        names = [r[0] for r in con.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_schema='wyscout' AND table_name=?",
            [table]).fetchall()]
        cols = [c for c in names if c.startswith(("total_vaep", "average_vaep"))]
        for col in cols:
            con.execute(f'ALTER TABLE wyscout.{table} DROP COLUMN "{col}"')
        print(f"wyscout.{table}: dropped {len(cols)} VAEP columns")
    n_log = con.execute("SELECT count(*) FROM wyscout.ingest_log WHERE entity = 'vaep'").fetchone()[0]
    con.execute("DELETE FROM wyscout.ingest_log WHERE entity = 'vaep'")
    n_formula = con.execute("SELECT count(*) FROM wyscout.stat_formulas WHERE origin = 'vaep'").fetchone()[0]
    con.execute("DELETE FROM wyscout.stat_formulas WHERE origin = 'vaep'")
    print(f"deleted {n_log:,} ingest_log rows and {n_formula} stat_formulas rows")
