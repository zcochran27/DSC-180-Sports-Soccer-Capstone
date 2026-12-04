"""Load match events from wyscout.events in the shape the chance detection needs.

One row per event, sorted by match, period, time and event id, with:
  - event_num: dense rank of match_timestamp inside (match, period), so both rows of a duel share one number
  - ts: match_timestamp in seconds
  - possession_team_id: the team that owns the event's possession (wyscout.possessions)
  - is_shot_after_corner / _free_kick / _throw_in, is_loss, is_shot_assist: from the type_secondary tags
  - is_turnover: the same rule as the earlier event pipeline (extractEvents)
  - end_x / end_y: pass end, else carry end

Coordinates stay on Wyscout's 0-100 scale like the rest of the project. The shoot-out period 'P' is dropped.

From a notebook:
    con = common.connect()
    events = event_data.load_events(con, [5123456, 5123457])
"""
import pandas as pd

EVENTS_SQL = """
SELECT e.match_id, e.event_id, e.period,
       CASE e.period WHEN '1H' THEN 1 WHEN '2H' THEN 2 WHEN '1E' THEN 3 WHEN '2E' THEN 4 ELSE 5 END AS period_order,
       epoch(CAST(e.match_timestamp AS INTERVAL)) AS ts,
       dense_rank() OVER (PARTITION BY e.match_id, e.period ORDER BY e.match_timestamp) AS event_num,
       e.team_id, e.opponent_team_id, e.player_id, e.player_position, e.type_primary,
       e.possession_id, p.team_id AS possession_team_id, e.related_event_id,
       e.loc_x, e.loc_y,
       coalesce(e.pass_end_location_x, e.carry_end_location_x) AS end_x,
       coalesce(e.pass_end_location_y, e.carry_end_location_y) AS end_y,
       e.pass_accurate, e.pass_recipient_id,
       e.ground_duel_duel_type, e.ground_duel_kept_possession, e.ground_duel_progressed_with_ball,
       e.ground_duel_stopped_progress, e.ground_duel_recovered_possession, e.ground_duel_opponent_id,
       e.aerial_duel_opponent_id,
       e.shot_xg, e.shot_is_goal, e.shot_on_target,
       coalesce(list_contains(e.type_secondary, 'shot_after_corner'), false) AS is_shot_after_corner,
       coalesce(list_contains(e.type_secondary, 'shot_after_free_kick'), false) AS is_shot_after_free_kick,
       coalesce(list_contains(e.type_secondary, 'shot_after_throw_in'), false) AS is_shot_after_throw_in,
       coalesce(list_contains(e.type_secondary, 'loss'), false) AS is_loss,
       coalesce(list_contains(e.type_secondary, 'shot_assist'), false) AS is_shot_assist
FROM wyscout.events e
LEFT JOIN wyscout.possessions p ON p.match_id = e.match_id AND p.possession_id = e.possession_id
WHERE e.match_id IN (SELECT UNNEST(?)) AND e.period <> 'P'
ORDER BY e.match_id, period_order, ts, e.event_id
"""

# Event types the earlier event pipeline counted as a giveaway when they carry the 'loss' tag.
LOSS_TYPES = {"pass", "touch", "goal_kick", "throw_in", "clearance"}


def add_turnover_flag(events):
    """is_turnover: a lost pass / touch / goal kick / throw-in / clearance, or a lost offensive duel or dribble
    (lost = 'loss' tag or possession not kept). Same rule as the earlier extractEvents."""
    loss = events["is_loss"].fillna(False).astype(bool)
    off_duel = events["ground_duel_duel_type"].isin(["offensive_duel", "dribble"])
    not_kept = events["ground_duel_kept_possession"].eq(False)
    events["is_turnover"] = (events["type_primary"].isin(LOSS_TYPES) & loss) | (off_duel & (loss | not_kept))
    return events


def load_events(con, match_ids):
    """Events of the given matches, ready for detect.detect_events."""
    match_ids = [int(m) for m in match_ids]
    if not match_ids:
        return pd.DataFrame()
    events = con.execute(EVENTS_SQL, [match_ids]).df()
    return add_turnover_flag(events)


def matches_with_events(con):
    """Every match id that has events (all seasons, both genders, all competitions)."""
    return [int(r[0]) for r in con.execute(
        "SELECT DISTINCT match_id FROM wyscout.events ORDER BY match_id").fetchall()]
