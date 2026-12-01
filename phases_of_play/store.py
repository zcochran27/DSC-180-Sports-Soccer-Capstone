"""Write phase-of-play labels to MotherDuck (schema wyscout). Only one live version is kept: a re-run replaces a
match's rows.

Tables
  wyscout.phases        one row per phase                              PK (match_id, phase_id)
  wyscout.event_phases  the phase of every labelled event              PK (match_id, event_id)
                        join to wyscout.events on (match_id, event_id). Non-ball rows that carry no phase
                        (game_interruption, offside, fairplay) are not stored.

Labels are segment.final_labels with DEFAULT_CONFIG (smoothed, frozen at sign-off 2026-11-30). Each processed
match is logged in wyscout.ingest_log as entity 'phases', so run_matches() can be stopped and resumed.

Reload gotcha: after `python -m wyscout.load` reloads events, run stale_matches(con) and re-run those matches
(run_matches(con, match_ids=..., force=True)).

From a notebook:
    con = common.connect()
    store.run_matches(con)                 # every match with events not yet done
"""
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from phases_of_play import event_data, segment
from phases_of_play.config import DEFAULT_CONFIG

ENTITY = "phases"

PHASES_DDL = """
CREATE TABLE IF NOT EXISTS wyscout.phases (
    match_id BIGINT, phase_id INTEGER, period VARCHAR, team_in_possession_id BIGINT, team_out_id BIGINT,
    phase VARCHAR, phase_out VARCHAR, regain_half VARCHAR, time_start DOUBLE, time_end DOUBLE, duration_s DOUBLE,
    start_x DOUBLE, start_y DOUBLE, end_x DOUBLE, end_y DOUBLE, n_events INTEGER,
    first_event_id BIGINT, last_event_id BIGINT, possession_ids BIGINT[], chain_index INTEGER,
    possession_led_to_shot BOOLEAN, possession_led_to_goal BOOLEAN, possession_xg DOUBLE,
    possession_ended_in_loss BOOLEAN, next_phase VARCHAR, next_phase_team_id BIGINT,
    PRIMARY KEY (match_id, phase_id)
)"""
EVENT_PHASES_DDL = """
CREATE TABLE IF NOT EXISTS wyscout.event_phases (
    match_id BIGINT, event_id BIGINT, phase_id INTEGER, team_in_possession_id BIGINT, phase VARCHAR,
    phase_out VARCHAR, side VARCHAR, is_disruption BOOLEAN, rule VARCHAR, smoothed BOOLEAN, regain_half VARCHAR,
    chain_index INTEGER,
    PRIMARY KEY (match_id, event_id)
)"""

EVENT_COLUMNS = ["match_id", "event_id", "phase_id", "team_in_possession_id", "phase", "phase_out", "side",
                 "is_disruption", "rule", "smoothed", "regain_half", "chain_index"]


def ensure_tables(con):
    con.execute(PHASES_DDL)
    con.execute(EVENT_PHASES_DDL)


def process_matches(con, match_ids, config=None):
    """Label these matches. Returns dict: phases, event_phases, n_events."""
    cfg = dict(DEFAULT_CONFIG, **(config or {}))
    events = event_data.load_events(con, match_ids)
    labelled = segment.final_labels(events, cfg)
    if labelled.empty:
        return {"phases": pd.DataFrame(), "event_phases": pd.DataFrame(), "n_events": 0}
    phases = segment.build_phases(labelled, cfg)
    ev = labelled[labelled["phase"].notna()].rename(columns={"phase_index": "phase_id"})
    if "smoothed" not in ev.columns:
        ev["smoothed"] = False
    ev = ev[EVENT_COLUMNS].copy()
    for c in ("phase_id", "team_in_possession_id", "chain_index"):
        ev[c] = ev[c].astype("Int64")
    phases = phases.copy()
    for c in ("team_in_possession_id", "team_out_id", "chain_index", "next_phase_team_id"):
        phases[c] = phases[c].astype("Int64")
    for c in ("possession_led_to_shot", "possession_led_to_goal", "possession_ended_in_loss"):
        phases[c] = phases[c].astype("boolean")
    phases["possession_ids"] = phases["possession_ids"].apply(lambda v: [int(x) for x in v] if v is not None else [])
    return {"phases": phases, "event_phases": ev, "n_events": len(events)}


def _insert(con, table, df):
    if df.empty:
        return
    con.register("_phase_df", df)
    try:
        cols = ", ".join(f'"{c}"' for c in df.columns)
        con.execute(f"INSERT INTO wyscout.{table} ({cols}) SELECT {cols} FROM _phase_df")
    finally:
        con.unregister("_phase_df")


def write_matches(con, match_ids, result):
    """Replace these matches' rows in phases / event_phases and log them in ingest_log."""
    ids = [int(m) for m in match_ids]
    con.execute("BEGIN TRANSACTION")
    try:
        for table in ("event_phases", "phases"):
            con.execute(f"DELETE FROM wyscout.{table} WHERE match_id IN (SELECT UNNEST(?))", [ids])
        _insert(con, "phases", result["phases"])
        _insert(con, "event_phases", result["event_phases"])
        counts = result["phases"].groupby("match_id").size() if len(result["phases"]) else pd.Series(dtype=int)
        log = pd.DataFrame({"entity": ENTITY, "key": [str(m) for m in ids], "status": "ok", "http_code": None,
                            "rows": [int(counts.get(m, 0)) for m in ids]})
        con.register("_phase_log", log)
        con.execute("INSERT OR REPLACE INTO wyscout.ingest_log (entity, key, status, http_code, rows) "
                    "SELECT entity, key, status, http_code, rows FROM _phase_log")
        con.unregister("_phase_log")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


def done_matches(con):
    return {int(r[0]) for r in con.execute(
        "SELECT key FROM wyscout.ingest_log WHERE entity = ? AND status = 'ok'", [ENTITY]).fetchall()}


_WORKER_CON = None


def _worker_init():
    """Each worker process opens its own MotherDuck connection once."""
    global _WORKER_CON
    from low_minute_player_analysis.common import connect
    _WORKER_CON = connect()


def _worker_process(batch):
    t0 = time.time()
    return batch, process_matches(_WORKER_CON, batch), time.time() - t0


def run_matches(con, match_ids=None, batch_size=100, force=False, write=True, workers=1):
    """Label and store phases in batches. match_ids None = every match with events. Returns a summary frame with
    one row per batch. write=False only labels (nothing is changed in the database).
    workers > 1 loads and labels batches in that many worker processes (each with its own connection); this
    process still writes one batch at a time, in order, so writes never overlap."""
    if write:
        ensure_tables(con)
    match_ids = event_data.matches_with_events(con) if match_ids is None else [int(m) for m in match_ids]
    if not force and write:
        done = done_matches(con)
        match_ids = [m for m in match_ids if m not in done]
    print(f"phases: {len(match_ids):,} matches to process", flush=True)
    batches = [match_ids[k:k + batch_size] for k in range(0, len(match_ids), batch_size)]
    summary, done_n, t_start = [], 0, time.time()

    def handle(b, batch, result, label_sec):
        nonlocal done_n
        t1 = time.time()
        if write:
            write_matches(con, batch, result)
        done_n += len(batch)
        summary.append({"batch": b, "matches": len(batch), "events": result["n_events"],
                        "phases": len(result["phases"]), "event_phases": len(result["event_phases"]),
                        "label_sec": round(label_sec, 1), "write_sec": round(time.time() - t1, 1)})
        print(f"  {done_n:,}/{len(match_ids):,} matches, {len(result['phases']):,} phases "
              f"({label_sec:.0f}s label, {time.time() - t1:.0f}s write, {(time.time() - t_start) / 60:.1f} min total)",
              flush=True)

    if workers <= 1:
        for b, batch in enumerate(batches):
            t0 = time.time()
            result = process_matches(con, batch)
            handle(b, batch, result, time.time() - t0)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
            for b, (batch, result, label_sec) in enumerate(pool.map(_worker_process, batches)):
                handle(b, batch, result, label_sec)
    return pd.DataFrame(summary)


def stale_matches(con):
    """Matches with events but no stored phases (new, or reloaded and not re-run)."""
    return [int(r[0]) for r in con.execute("""
        SELECT DISTINCT e.match_id FROM wyscout.events e
        WHERE e.match_id NOT IN (SELECT DISTINCT match_id FROM wyscout.event_phases)
        ORDER BY 1""").fetchall()]


CHECKS_SQL = {
    # every ball event (not game_interruption / offside / fairplay) of a stored match has exactly one phase
    "unlabelled_ball_events": """
        SELECT count(*) FROM wyscout.events e
        WHERE e.match_id IN (SELECT UNNEST(?)) AND e.type_primary NOT IN ('game_interruption', 'offside', 'fairplay')
          AND e.period <> 'P'
          AND NOT EXISTS (SELECT 1 FROM wyscout.event_phases p WHERE p.match_id = e.match_id
                          AND p.event_id = e.event_id)""",
    # event_phases rows that point at a phase that does not exist
    "orphan_event_phases": """
        SELECT count(*) FROM wyscout.event_phases ep
        WHERE ep.match_id IN (SELECT UNNEST(?)) AND NOT EXISTS (
            SELECT 1 FROM wyscout.phases p WHERE p.match_id = ep.match_id AND p.phase_id = ep.phase_id)""",
    # phase n_events equals its event_phases rows
    "n_events_mismatch": """
        SELECT count(*) FROM wyscout.phases p
        LEFT JOIN (SELECT match_id, phase_id, count(*) AS n FROM wyscout.event_phases
                   WHERE match_id IN (SELECT UNNEST(?)) GROUP BY ALL) c USING (match_id, phase_id)
        WHERE p.match_id IN (SELECT UNNEST(?)) AND coalesce(c.n, 0) <> p.n_events""",
    # side 'in' rows belong to the team in possession, 'out' rows to the other team
    "side_mismatch": """
        SELECT count(*) FROM wyscout.event_phases ep JOIN wyscout.events e
          ON e.match_id = ep.match_id AND e.event_id = ep.event_id
        WHERE ep.match_id IN (SELECT UNNEST(?)) AND ep.team_in_possession_id IS NOT NULL
          AND ((ep.side = 'in' AND e.team_id <> ep.team_in_possession_id)
            OR (ep.side = 'out' AND e.team_id = ep.team_in_possession_id))""",
}


def run_checks(con, match_ids):
    """Each check returns a count that should be 0."""
    ids = [int(m) for m in match_ids]
    out = {}
    for name, sql in CHECKS_SQL.items():
        args = [ids] * sql.count("UNNEST(?)")
        out[name] = con.execute(sql, args).fetchone()[0]
    return out
