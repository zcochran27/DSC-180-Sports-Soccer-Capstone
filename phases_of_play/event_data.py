"""Load match events from wyscout.events in the shape the phase segmenter needs.

One row per event, sorted by match, period, time and event id, with:
  - ts: match_timestamp in seconds (millisecond resolution)
  - possession_team_id / possession_types: from wyscout.possessions (NULL for the few contested rows
    Wyscout leaves outside any possession)
  - tags: type_secondary as a list
  - end_x / end_y: pass end, else carry end

Coordinates stay on Wyscout's 0-100 scale, each row in its own team's attacking frame. The shoot-out period 'P'
is dropped.

From a notebook:
    con = common.connect()
    events = event_data.load_events(con, [5754753])
"""
import pandas as pd

EVENTS_SQL = """
SELECT e.match_id, e.event_id, e.period,
       CASE e.period WHEN '1H' THEN 1 WHEN '2H' THEN 2 WHEN '1E' THEN 3 WHEN '2E' THEN 4 ELSE 5 END AS period_order,
       epoch(CAST(e.match_timestamp AS INTERVAL)) AS ts,
       e.minute, e.second,
       e.team_id, e.opponent_team_id, e.team_name, e.player_id, e.player_name,
       e.type_primary, e.type_secondary AS tags,
       e.loc_x, e.loc_y,
       coalesce(e.pass_end_location_x, e.carry_end_location_x) AS end_x,
       coalesce(e.pass_end_location_y, e.carry_end_location_y) AS end_y,
       e.pass_accurate, e.pass_length,
       e.ground_duel_duel_type, e.ground_duel_kept_possession, e.ground_duel_progressed_with_ball,
       e.ground_duel_stopped_progress, e.ground_duel_recovered_possession, e.aerial_duel_first_touch,
       e.shot_xg, e.shot_is_goal,
       e.possession_id, p.team_id AS possession_team_id, p.types AS possession_types
FROM wyscout.events e
LEFT JOIN wyscout.possessions p ON p.match_id = e.match_id AND p.possession_id = e.possession_id
WHERE e.match_id IN (SELECT UNNEST(?)) AND e.period <> 'P'
ORDER BY e.match_id, period_order, ts, e.event_id
"""

MATCHES_SQL = """
SELECT m.match_id, m.season_id, m.comp_id, c.name AS competition, c.gender, m.date_utc, m.label,
       m.home_team_id, m.away_team_id, m.home_score, m.away_score
FROM wyscout.matches m
LEFT JOIN wyscout.competitions c ON c.comp_id = m.comp_id
WHERE m.match_id IN (SELECT UNNEST(?))
"""


def load_events(con, match_ids):
    """Events of the given matches, ready for segment.label_events."""
    match_ids = [int(m) for m in match_ids]
    if not match_ids:
        return pd.DataFrame()
    events = con.execute(EVENTS_SQL, [match_ids]).df()
    # DuckDB lists arrive as numpy arrays, or NA / None when missing; make them plain lists.
    for col in ("tags", "possession_types"):
        events[col] = [_as_list(v) for v in events[col]]
    return events


def _as_list(v):
    if v is None or isinstance(v, str) or not hasattr(v, "__len__"):
        return []
    return list(v)


def load_matches(con, match_ids):
    """One row of match info (teams, score, competition, gender) per match."""
    return con.execute(MATCHES_SQL, [[int(m) for m in match_ids]]).df()


def matches_with_events(con):
    """Every match id that has events (all seasons, both genders, all competitions)."""
    return [int(r[0]) for r in con.execute(
        "SELECT DISTINCT match_id FROM wyscout.events ORDER BY match_id").fetchall()]
