"""Player / team match stats from the expected-outcome models (wyscout.pass_completion_probs,
wyscout.duel_outcome_probs), named like the other stat columns:

  total_<stem>     count or sum of probabilities (expected count) in the match
  average_<stem>   per 90, same exposure basis as every other average_ column (chance_origins.match_stats)
  percent_<name>   0-100 rate recomputed from the totals (NULL when the denominator is 0)

Pass stems (open-play passes scored by the pass model; risky = pass_risk >= 0.5):
  xpass_passes, xpass_completed, xpass_expected_completed (= sum p_complete), xpass_completed_above_expected,
  xpass_risky_passes, xpass_risky_completed, xpass_risky_expected_completed, xpass_risky_completed_above_expected
Defender duel stems (the player's defensive_duel rows; won = recovered or stopped):
  xduel_def_duels, xduel_def_{won,recovered,stopped,beaten}, xduel_def_expected_<x>, xduel_def_<x>_above_expected
Attacker duel stems (the player's offensive_duel / dribble rows, label from the defender's row):
  xduel_att_duels, xduel_att_{beat,dispossessed,stopped} (+ expected_, _above_expected),
  xduel_dribbles, xduel_dribble_beat, xduel_dribble_expected_beat, xduel_dribble_beat_above_expected
Team rows: the same stems summed over the team's events, plus xpass_*_against (the opponent's passes against
this team). The duel stems need no _against: the opponent's defending is this team's attacking side.

Every event that has a probability counts (cohort out-of-fold values and fold-average values elsewhere;
user's choice).
"""
import numpy as np
import pandas as pd

RISKY = 0.5

PASS_STEMS = ["xpass_passes", "xpass_completed", "xpass_expected_completed", "xpass_completed_above_expected",
              "xpass_risky_passes", "xpass_risky_completed", "xpass_risky_expected_completed",
              "xpass_risky_completed_above_expected"]
_DEF = ["won", "recovered", "stopped", "beaten"]
_ATT = ["beat", "dispossessed", "stopped"]
DEF_STEMS = ["xduel_def_duels"] + [s for x in _DEF for s in (f"xduel_def_{x}", f"xduel_def_expected_{x}",
                                                             f"xduel_def_{x}_above_expected")]
ATT_STEMS = (["xduel_att_duels"] + [s for x in _ATT for s in (f"xduel_att_{x}", f"xduel_att_expected_{x}",
                                                              f"xduel_att_{x}_above_expected")]
             + ["xduel_dribbles", "xduel_dribble_beat", "xduel_dribble_expected_beat",
                "xduel_dribble_beat_above_expected"])
PLAYER_STEMS = PASS_STEMS + DEF_STEMS + ATT_STEMS
TEAM_STEMS = PLAYER_STEMS + [f"{s}_against" for s in PASS_STEMS]

# percent_<name> = 100 * total_<numerator> / total_<denominator>
_RATIOS = {
    "xpass_completion": ("xpass_completed", "xpass_passes"),
    "xpass_expected_completion": ("xpass_expected_completed", "xpass_passes"),
    "xpass_risky_share": ("xpass_risky_passes", "xpass_passes"),
    "xpass_risky_completion": ("xpass_risky_completed", "xpass_risky_passes"),
    "xpass_risky_expected_completion": ("xpass_risky_expected_completed", "xpass_risky_passes"),
    **{f"xduel_def_{x}": (f"xduel_def_{x}", "xduel_def_duels") for x in _DEF},
    **{f"xduel_def_expected_{x}": (f"xduel_def_expected_{x}", "xduel_def_duels") for x in _DEF},
    **{f"xduel_att_{x}": (f"xduel_att_{x}", "xduel_att_duels") for x in _ATT},
    **{f"xduel_att_expected_{x}": (f"xduel_att_expected_{x}", "xduel_att_duels") for x in _ATT},
    "xduel_dribble_beat": ("xduel_dribble_beat", "xduel_dribbles"),
    "xduel_dribble_expected_beat": ("xduel_dribble_expected_beat", "xduel_dribbles"),
}
# percent_<name> = percent_<actual> - percent_<expected>; mean pass risk = 100 - expected completion
_DIFFS = {
    "xpass_completion_above_expected": ("xpass_completion", "xpass_expected_completion"),
    "xpass_risky_completion_above_expected": ("xpass_risky_completion", "xpass_risky_expected_completion"),
    **{f"xduel_def_{x}_above_expected": (f"xduel_def_{x}", f"xduel_def_expected_{x}") for x in _DEF},
    **{f"xduel_att_{x}_above_expected": (f"xduel_att_{x}", f"xduel_att_expected_{x}") for x in _ATT},
    "xduel_dribble_beat_above_expected": ("xduel_dribble_beat", "xduel_dribble_expected_beat"),
}
PLAYER_PERCENTS = list(_RATIOS) + list(_DIFFS) + ["xpass_mean_risk"]
TEAM_PERCENTS = PLAYER_PERCENTS + [f"{p}_against" for p in PLAYER_PERCENTS if p.startswith("xpass_")]


def percents(totals, scope="player"):
    """percent_* columns from a frame with total_<stem> columns (match, term or any other level)."""
    out = {}
    suffixes = ["", "_against"] if scope == "team" else [""]
    for sfx in suffixes:
        for name, (num, den) in _RATIOS.items():
            if sfx and not name.startswith("xpass_"):
                continue
            n = pd.to_numeric(totals[f"total_{num}{sfx}"], errors="coerce")
            d = pd.to_numeric(totals[f"total_{den}{sfx}"], errors="coerce")
            out[f"percent_{name}{sfx}"] = 100 * n / d.where(d > 0)
        for name, (actual, expected) in _DIFFS.items():
            if sfx and not name.startswith("xpass_"):
                continue
            out[f"percent_{name}{sfx}"] = out[f"percent_{actual}{sfx}"] - out[f"percent_{expected}{sfx}"]
        out[f"percent_xpass_mean_risk{sfx}"] = 100 - out[f"percent_xpass_expected_completion{sfx}"]
    return pd.DataFrame(out, index=totals.index)


# --- SQL: per (match_id, player_id) / (match_id, team_id) totals, for a list of matches ---

_PASS_SELECT = f"""
    count(*) AS xpass_passes,
    sum(e.pass_accurate::INT) AS xpass_completed,
    sum(p.p_complete) AS xpass_expected_completed,
    sum((p.pass_risk >= {RISKY})::INT) AS xpass_risky_passes,
    sum((p.pass_risk >= {RISKY} AND e.pass_accurate)::INT) AS xpass_risky_completed,
    sum(CASE WHEN p.pass_risk >= {RISKY} THEN p.p_complete ELSE 0 END) AS xpass_risky_expected_completed"""


def passes_sql(group_col):
    """group_col: 'player_id' or 'team_id' (the passer's) or 'opponent_team_id' (for _against)."""
    return f"""
        SELECT e.match_id, e.{group_col} AS key_id, {_PASS_SELECT}
        FROM wyscout.pass_completion_probs p
        JOIN wyscout.events e ON e.match_id = p.match_id AND e.event_id = p.event_id
        WHERE p.match_id IN (SELECT UNNEST(?)) AND e.{group_col} IS NOT NULL
        GROUP BY ALL"""


_DUELS_CTE = """
    WITH d AS (
        SELECT d.match_id, d.related_event_id, d.p_beat, d.p_recovered, d.p_stopped,
               e.player_id AS def_player_id, e.team_id AS def_team_id,
               coalesce(e.ground_duel_recovered_possession, FALSE) AS recovered,
               coalesce(e.ground_duel_stopped_progress, FALSE) AND NOT coalesce(e.ground_duel_recovered_possession,
                                                                               FALSE) AS stopped
        FROM wyscout.duel_outcome_probs d
        JOIN wyscout.events e ON e.match_id = d.match_id AND e.event_id = d.event_id
        WHERE d.duel_role = 'defender' AND d.match_id IN (SELECT UNNEST(?))
    )"""


def def_duels_sql(level):
    key = "def_player_id" if level == "player" else "def_team_id"
    return f"""{_DUELS_CTE}
        SELECT match_id, {key} AS key_id,
               count(*) AS xduel_def_duels,
               sum((recovered OR stopped)::INT) AS xduel_def_won,
               sum(p_recovered + p_stopped) AS xduel_def_expected_won,
               sum(recovered::INT) AS xduel_def_recovered, sum(p_recovered) AS xduel_def_expected_recovered,
               sum(stopped::INT) AS xduel_def_stopped, sum(p_stopped) AS xduel_def_expected_stopped,
               sum((NOT recovered AND NOT stopped)::INT) AS xduel_def_beaten, sum(p_beat) AS xduel_def_expected_beaten
        FROM d WHERE {key} IS NOT NULL GROUP BY ALL"""


def att_duels_sql(level):
    key = "a.player_id" if level == "player" else "a.team_id"
    return f"""{_DUELS_CTE}
        SELECT d.match_id, {key} AS key_id,
               count(*) AS xduel_att_duels,
               sum((NOT recovered AND NOT stopped)::INT) AS xduel_att_beat, sum(p_beat) AS xduel_att_expected_beat,
               sum(recovered::INT) AS xduel_att_dispossessed, sum(p_recovered) AS xduel_att_expected_dispossessed,
               sum(stopped::INT) AS xduel_att_stopped, sum(p_stopped) AS xduel_att_expected_stopped,
               sum((a.ground_duel_duel_type = 'dribble')::INT) AS xduel_dribbles,
               sum((a.ground_duel_duel_type = 'dribble' AND NOT recovered AND NOT stopped)::INT) AS xduel_dribble_beat,
               sum(CASE WHEN a.ground_duel_duel_type = 'dribble' THEN p_beat ELSE 0 END) AS xduel_dribble_expected_beat
        FROM d
        JOIN wyscout.events a ON a.match_id = d.match_id AND a.event_id = d.related_event_id
        WHERE {key} IS NOT NULL GROUP BY ALL"""


def _above(frame, pairs):
    for actual, expected, above in pairs:
        frame[above] = frame[actual] - frame[expected]
    return frame


_ABOVE = ([("xpass_completed", "xpass_expected_completed", "xpass_completed_above_expected"),
           ("xpass_risky_completed", "xpass_risky_expected_completed", "xpass_risky_completed_above_expected")]
          + [(f"xduel_def_{x}", f"xduel_def_expected_{x}", f"xduel_def_{x}_above_expected") for x in _DEF]
          + [(f"xduel_att_{x}", f"xduel_att_expected_{x}", f"xduel_att_{x}_above_expected") for x in _ATT]
          + [("xduel_dribble_beat", "xduel_dribble_expected_beat", "xduel_dribble_beat_above_expected")])


def match_totals(con, match_ids, scope):
    """total_<stem> per (match_id, player_id) or (match_id, team_id) for these matches."""
    level = "player" if scope == "player" else "team"
    ids = [int(m) for m in match_ids]
    key = "player_id" if scope == "player" else "team_id"
    frames = [con.execute(passes_sql(key), [ids]).df(),
              con.execute(def_duels_sql(level), [ids]).df(),
              con.execute(att_duels_sql(level), [ids]).df()]
    out = None
    for f in frames:
        f = f.set_index(["match_id", "key_id"])
        out = f if out is None else out.join(f, how="outer")
    stems = PLAYER_STEMS
    if scope == "team":
        against = con.execute(passes_sql("opponent_team_id"), [ids]).df().set_index(["match_id", "key_id"])
        against.columns = [f"{c}_against" for c in against.columns]
        out = out.join(against, how="outer")
        stems = TEAM_STEMS
    out = out.astype(float).fillna(0.0)
    _above(out, _ABOVE)
    if scope == "team":
        _above(out, [(f"{a}_against", f"{e}_against", f"{b}_against") for a, e, b in _ABOVE if a.startswith("xpass")])
    out = out.reindex(columns=stems).fillna(0.0)
    out.index = out.index.set_names(["match_id", key])
    return out.add_prefix("total_").reset_index()
