"""Build the two output tables from detected chances.

chances        one row per chance (detect.py + attribution.py)
chance_events  one row per (chance, event) for every event between the origin and the chance's LAST shot,
               in event order (period, time, event id) - not by timestamp, so two chances in the same second
               never share events by accident. This is the map from events to chances, with features.

counts_as_touch keeps the earlier event pipeline's filters:
  attacking side: pass / duel / touch / shot / restart, and not a turnover
  defending side: pass / duel / touch / restart, and not a duel that recovered the ball
is_missed_def_duel: a defending-side counted duel that is not a turnover ("missed defensive duels" in the earlier pipeline).
"""
from collections import defaultdict

import numpy as np
import pandas as pd

from chance_origins import attribution
from chance_origins.detect import SET_PIECES, detect_match, is_true, known, same, to_records

ATTACK_TOUCH_TYPES = {"pass", "duel", "touch", "shot", "free_kick", "throw_in", "goal_kick", "corner"}
DEFEND_TOUCH_TYPES = ATTACK_TOUCH_TYPES - {"shot"}

CHANCE_COLUMNS = [
    "match_id", "shot_event_id", "period", "shot_event_num", "team_id", "opponent_team_id", "shot_player_id",
    "shot_x", "shot_y", "chance_xg", "chance_goal", "chance_on_target", "is_own_goal", "n_shots_in_chain",
    "root_shot_event_id", "last_shot_event_id", "origin_event_id", "origin_type_primary", "origin_category",
    "origin_team_id", "origin_player_id", "origin_x", "origin_y", "origin_possession_id", "is_set_piece",
    "turnover", "turnover_player_id", "turnover_starter_id", "events_to_shot", "seconds_to_shot",
]
CHANCE_EVENT_COLUMNS = [
    "match_id", "shot_event_id", "event_id", "team_id", "player_id", "side", "type_primary", "period",
    "event_num", "order_in_chance", "events_before_shot", "seconds_before_shot", "is_origin", "is_shot",
    "is_last_shot", "is_shot_assist", "is_turnover", "counts_as_touch", "is_missed_def_duel",
    "loc_x", "loc_y", "end_x", "end_y", "origin_category", "chance_xg", "chance_goal",
]

INT_COLUMNS = {
    "match_id", "shot_event_id", "shot_event_num", "team_id", "opponent_team_id", "shot_player_id",
    "n_shots_in_chain", "root_shot_event_id", "last_shot_event_id", "origin_event_id", "origin_team_id",
    "origin_player_id", "origin_possession_id", "turnover_player_id", "turnover_starter_id", "events_to_shot",
    "event_id", "player_id", "event_num", "order_in_chance", "events_before_shot",
}
FLOAT_COLUMNS = {"shot_x", "shot_y", "chance_xg", "origin_x", "origin_y", "seconds_to_shot", "seconds_before_shot",
                 "loc_x", "loc_y", "end_x", "end_y"}


def typed(df):
    """Nullable dtypes so missing ids / numbers are stored as NULL (not NaN, not a failed cast)."""
    for col in df.columns:
        if col in INT_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
        elif col in FLOAT_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Float64")
    return df


def window(ctx, origin, last):
    """Rows from the origin to the last shot, inclusive, in event order."""
    start, end = origin["_pos"], last["_pos"]
    return ctx["rows"][min(start, end):end + 1]


def _num(value):
    return float(value) if known(value) else np.nan


def chance_row(ctx, match_id, chance, rows):
    shot, origin, last, category = chance["shot"], chance["origin"], chance["last"], chance["category"]
    team = shot["team_id"]
    same_tick = ctx["by_num"].get((origin["period"], origin["event_num"]), [])
    turnover, lost, won = attribution.turnover_fields(origin, category, team, rows, same_tick)
    own_goal = chance["is_own_goal"]
    same_period = origin["period"] == last["period"]
    return {
        "match_id": match_id, "shot_event_id": shot["event_id"], "period": shot["period"],
        "shot_event_num": shot["event_num"], "team_id": team, "opponent_team_id": shot.get("opponent_team_id"),
        "shot_player_id": attribution.player(shot.get("player_id")) if not own_goal else None,
        "shot_x": _num(shot.get("loc_x")), "shot_y": _num(shot.get("loc_y")),
        "chance_xg": np.nan if own_goal else _num(shot.get("shot_xg")),
        "chance_goal": True if own_goal else is_true(shot.get("shot_is_goal")),
        "chance_on_target": True if own_goal else is_true(shot.get("shot_on_target")),
        "is_own_goal": own_goal, "n_shots_in_chain": 0 if own_goal else len(chance["chain"]),
        "root_shot_event_id": chance["root"]["event_id"], "last_shot_event_id": last["event_id"],
        "origin_event_id": origin["event_id"], "origin_type_primary": origin["type_primary"],
        "origin_category": category, "origin_team_id": origin.get("team_id"),
        "origin_player_id": attribution.origin_player(origin, team),
        "origin_x": _num(origin.get("loc_x")), "origin_y": _num(origin.get("loc_y")),
        "origin_possession_id": origin.get("possession_id"),
        "is_set_piece": category in SET_PIECES,
        "turnover": turnover, "turnover_player_id": lost, "turnover_starter_id": won,
        "events_to_shot": last["event_num"] - origin["event_num"] if same_period else np.nan,
        "seconds_to_shot": _num(last.get("ts")) - _num(origin.get("ts")),
    }


def event_rows(match_id, chance, chance_info, rows):
    team, last, origin = chance["shot"]["team_id"], chance["last"], chance["origin"]
    chain_ids = {r["event_id"] for r in chance["chain"]}
    out = []
    for order, row in enumerate(rows):
        side = ("attacking" if same(row.get("team_id"), team)
                else "defending" if same(row.get("team_id"), chance["shot"].get("opponent_team_id")) else None)
        ptype = row["type_primary"]
        turnover = is_true(row.get("is_turnover"))
        if side == "attacking":
            touch = ptype in ATTACK_TOUCH_TYPES and not turnover
        elif side == "defending":
            touch = ptype in DEFEND_TOUCH_TYPES and not is_true(row.get("ground_duel_recovered_possession"))
        else:
            touch = False
        out.append({
            "match_id": match_id, "shot_event_id": chance_info["shot_event_id"], "event_id": row["event_id"],
            "team_id": row.get("team_id"), "player_id": attribution.player(row.get("player_id")), "side": side,
            "type_primary": ptype, "period": row["period"], "event_num": row["event_num"],
            "order_in_chance": order,
            "events_before_shot": last["event_num"] - row["event_num"] if row["period"] == last["period"] else np.nan,
            "seconds_before_shot": _num(last.get("ts")) - _num(row.get("ts")),
            "is_origin": row["event_id"] == origin["event_id"],
            "is_shot": row["event_id"] in chain_ids, "is_last_shot": row["event_id"] == last["event_id"],
            "is_shot_assist": is_true(row.get("is_shot_assist")), "is_turnover": turnover,
            "counts_as_touch": touch,
            "is_missed_def_duel": side == "defending" and touch and ptype == "duel" and not turnover,
            "loc_x": _num(row.get("loc_x")), "loc_y": _num(row.get("loc_y")),
            "end_x": _num(row.get("end_x")), "end_y": _num(row.get("end_y")),
            "origin_category": chance_info["origin_category"], "chance_xg": chance_info["chance_xg"],
            "chance_goal": chance_info["chance_goal"],
        })
    return out


def build_tables(events):
    """events: event_data.load_events output (any number of matches). Returns (chances, chance_events)."""
    chance_list, event_list = [], []
    by_match = defaultdict(list)
    for row in to_records(events):
        by_match[row["match_id"]].append(row)
    for match_id, match_rows in by_match.items():
        ctx, chances = detect_match(match_rows)
        for chance in chances:
            rows = window(ctx, chance["origin"], chance["last"])
            info = chance_row(ctx, match_id, chance, rows)
            chance_list.append(info)
            event_list.extend(event_rows(match_id, chance, info, rows))
    chances = typed(pd.DataFrame(chance_list, columns=CHANCE_COLUMNS))
    chance_events = typed(pd.DataFrame(event_list, columns=CHANCE_EVENT_COLUMNS))
    return chances, chance_events
