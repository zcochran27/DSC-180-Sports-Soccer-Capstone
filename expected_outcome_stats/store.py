"""Write the expected-outcome stats onto wyscout.player_match_stats and wyscout.team_match_stats.

Same rules as chance_origins/store.py: the columns are added with ADD COLUMN IF NOT EXISTS and written with
UPDATE (never INSERT OR REPLACE), so no other column is touched. Every stat row of a processed match gets a
value: totals are 0 when the player / team had no scored pass or duel, percents are NULL when the denominator
is 0. Processed matches are logged in wyscout.ingest_log as entity 'expected_outcomes' (resumable).

Matches processed = every match with rows in wyscout.pass_completion_probs or wyscout.duel_outcome_probs.

Reload gotcha (as for chance stats): `wyscout.load --stages match-data` rewrites stat rows of reloaded matches.
Run stale_matches(con) and re-run those (run_matches(con, match_ids=..., force=True)).

    con = common.connect()
    store.run_matches(con)
"""
import time

import duckdb

import pandas as pd

from chance_origins.match_stats import row_exposure
from chance_origins.store import stat_rows
from expected_outcome_stats import stats

ENTITY = "expected_outcomes"
SCOPES = {
    "player": {"table": "player_match_stats", "key": "player_id", "stems": stats.PLAYER_STEMS,
               "percents": stats.PLAYER_PERCENTS},
    "team": {"table": "team_match_stats", "key": "team_id", "stems": stats.TEAM_STEMS,
             "percents": stats.TEAM_PERCENTS},
}


def stat_columns(scope):
    spec = SCOPES[scope]
    return ([f"{p}{s}" for s in spec["stems"] for p in ("total_", "average_")]
            + [f"percent_{p}" for p in spec["percents"]])


def ensure_columns(con):
    for scope, spec in SCOPES.items():
        for col in stat_columns(scope):
            con.execute(f'ALTER TABLE wyscout.{spec["table"]} ADD COLUMN IF NOT EXISTS "{col}" DOUBLE')


def matches_with_scores(con):
    return [int(r[0]) for r in con.execute("""
        SELECT DISTINCT match_id FROM wyscout.pass_completion_probs
        UNION SELECT DISTINCT match_id FROM wyscout.duel_outcome_probs ORDER BY 1""").fetchall()]


def complete(rows, totals, scope):
    """Values for every stat row of the matches: totals (0 if missing), per-90 averages, percents."""
    spec = SCOPES[scope]
    key = ["match_id", spec["key"]]
    cols = [f"total_{s}" for s in spec["stems"]]
    out = rows[key].merge(totals[key + cols], on=key, how="left")
    out[cols] = out[cols].fillna(0.0)
    exposure = row_exposure(rows, scope).to_numpy()
    averages = pd.DataFrame({f"average_{s}": out[f"total_{s}"].to_numpy() / exposure for s in spec["stems"]},
                            index=out.index)
    return pd.concat([out, averages, stats.percents(out, scope)], axis=1)[key + stat_columns(scope)]


def process_matches(con, match_ids):
    out = {}
    for scope in SCOPES:
        rows = stat_rows(con, scope, match_ids)
        totals = stats.match_totals(con, match_ids, scope)
        key = ["match_id", SCOPES[scope]["key"]]
        missing = totals[key].merge(rows[key], on=key, how="left", indicator=True)
        out[f"{scope}_without_stat_row"] = int((missing["_merge"] == "left_only").sum())
        out[scope] = complete(rows, totals, scope)
    return out


def _update(con, scope, df):
    spec = SCOPES[scope]
    if df.empty:
        return
    value_cols = [c for c in df.columns if c not in ("match_id", spec["key"])]
    df = df.copy()
    df[value_cols] = df[value_cols].astype("Float64")    # NaN -> NULL
    sets = ", ".join(f'"{c}" = s."{c}"' for c in value_cols)
    con.register("_xo_stats", df)
    try:
        con.execute(f"""UPDATE wyscout.{spec['table']} AS t SET {sets} FROM _xo_stats AS s
                        WHERE t.match_id = s.match_id AND t.{spec['key']} = s.{spec['key']}""")
    finally:
        con.unregister("_xo_stats")


def write_matches(con, match_ids, result):
    ids = [int(m) for m in match_ids]
    con.execute("BEGIN TRANSACTION")
    try:
        _update(con, "player", result["player"])
        _update(con, "team", result["team"])
        log = pd.DataFrame({"entity": ENTITY, "key": [str(m) for m in ids], "status": "ok", "http_code": None,
                            "rows": len(result["player"])})
        con.register("_xo_log", log)
        con.execute("INSERT OR REPLACE INTO wyscout.ingest_log (entity, key, status, http_code, rows) "
                    "SELECT entity, key, status, http_code, rows FROM _xo_log")
        con.unregister("_xo_log")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


def done_matches(con):
    return {int(r[0]) for r in con.execute(
        "SELECT key FROM wyscout.ingest_log WHERE entity = ? AND status = 'ok'", [ENTITY]).fetchall()}


def run_matches(con, match_ids=None, batch_size=1000, force=False, write=True):
    """Compute and store the stats in batches. Returns a summary frame (one row per batch)."""
    if write:
        ensure_columns(con)
    match_ids = matches_with_scores(con) if match_ids is None else [int(m) for m in match_ids]
    if not force and write:
        done = done_matches(con)
        match_ids = [m for m in match_ids if m not in done]
    print(f"expected-outcome stats: {len(match_ids):,} matches to process")
    summary = []
    for start in range(0, len(match_ids), batch_size):
        batch = match_ids[start:start + batch_size]
        for attempt in range(4):          # MotherDuck drops connections on long runs: reconnect and retry
            try:
                t0 = time.time()
                result = process_matches(con, batch)
                t1 = time.time()
                if write:
                    write_matches(con, batch, result)
                break
            except duckdb.Error as error:
                if attempt == 3:
                    raise
                print(f"  connection error ({str(error)[:120]}); reconnecting in {30 * (attempt + 1)} s")
                time.sleep(30 * (attempt + 1))
                from low_minute_player_analysis import common
                con = common.connect()
        summary.append({"batch": start // batch_size, "matches": len(batch), "player_rows": len(result["player"]),
                        "team_rows": len(result["team"]),
                        "players_without_stat_row": result["player_without_stat_row"],
                        "teams_without_stat_row": result["team_without_stat_row"],
                        "compute_sec": round(t1 - t0, 1), "write_sec": round(time.time() - t1, 1)})
        print(f"  {start + len(batch):,}/{len(match_ids):,} matches ({t1 - t0:.0f}s compute, "
              f"{time.time() - t1:.0f}s write)")
    return pd.DataFrame(summary)


def stale_matches(con):
    """Matches with scores whose team stat rows have no values (e.g. reloaded since the last run)."""
    return [int(r[0]) for r in con.execute("""
        SELECT DISTINCT s.match_id FROM wyscout.team_match_stats s
        WHERE s.total_xpass_passes IS NULL
          AND s.match_id IN (SELECT match_id FROM wyscout.pass_completion_probs
                             UNION SELECT match_id FROM wyscout.duel_outcome_probs)
        ORDER BY 1""").fetchall()]
