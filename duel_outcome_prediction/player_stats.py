"""Expected-outcome features per duel, per player-match and per player-season.

Both players of a duel get the same probabilities, read from their own side (user: "both sides, mirrored"):

    defender                          attacker (offensive duel or dribble)
    recovered    x_recovered = p_recovered     dispossessed   x_dispossessed = p_recovered
    stopped      x_stopped   = p_stopped       att_stopped    x_att_stopped  = p_stopped
    beaten       x_beaten    = p_beat          beat           x_beat         = p_beat

<stat>_above_expected = actual - expected (a count; divide by the duels for a rate). The attacker side is also
split by duel type: dribble_* (dribbles) and offduel_* (other offensive duels).
Attacker rows need an attacker row in the pair and an outfield attacker position.
"""
import numpy as np
import pandas as pd

from duel_outcome_prediction.model import PROB_COLUMNS

KEYS = ["match_id", "season_id", "year", "player_id", "team_id"]
DEF_STATS = {"recovered": "p_recovered", "stopped": "p_stopped", "beaten": "p_beat"}
ATT_STATS = {"beat": "p_beat", "dispossessed": "p_recovered", "att_stopped": "p_stopped"}
_OUTCOME_OF = {"recovered": "recovered", "stopped": "stopped", "beaten": "beat",
               "beat": "beat", "dispossessed": "recovered", "att_stopped": "stopped"}

DUEL_COLUMNS = ["match_id", "season_id", "year", "def_event_id", "att_event_id", "def_player_id", "def_team_id",
                "group", "att_player_id", "att_team_id", "att_group", "att_duel_type", "period_order", "ts",
                "x", "y", "phase_before"]


def duel_expected(duels, oof):
    """One row per duel: ids, features, outcome, out-of-fold probabilities and fold."""
    sop_cols = [c for c in duels.columns if c.startswith(("n_events_", "dist_", "delta_x_"))]
    table = duels[[c for c in DUEL_COLUMNS if c in duels] + sop_cols + ["outcome"]].copy()
    for col in PROB_COLUMNS + ["fold"]:
        table[col] = oof[col].to_numpy()
    return table.reset_index(drop=True)


def _side(table, player, team, stats, prefix, n_name):
    frame = table[["match_id", "season_id", "year", player, team, "outcome"] + PROB_COLUMNS].rename(
        columns={player: "player_id", team: "team_id"})
    out = pd.DataFrame({k: frame[k] for k in KEYS})
    out[n_name] = 1
    for stat, prob in stats.items():
        out[f"{prefix}{stat}"] = frame["outcome"].eq(_OUTCOME_OF[stat]).astype(int)
        out[f"{prefix}x_{stat}"] = frame[prob]
    return out.groupby(KEYS, dropna=False).sum().reset_index()


def _add_above(frame, stats, prefix=""):
    for stat in stats:
        frame[f"{prefix}{stat}_above_expected"] = frame[f"{prefix}{stat}"] - frame[f"{prefix}x_{stat}"]
    return frame


def player_match(duel_table):
    """Player-match expected vs actual duel outcomes (defender side + attacker side, outer-joined)."""
    t = duel_table
    defenders = _add_above(_side(t, "def_player_id", "def_team_id", DEF_STATS, "", "def_duels"), DEF_STATS)
    att_rows = t.loc[t["att_player_id"].notna() & t["att_group"].notna() & t["att_group"].ne("GK")]
    attackers = _add_above(_side(att_rows, "att_player_id", "att_team_id", ATT_STATS, "", "att_duels"), ATT_STATS)
    parts = [defenders, attackers]
    for duel_type, prefix in (("dribble", "dribble_"), ("offensive_duel", "offduel_")):
        rows = att_rows.loc[att_rows["att_duel_type"].eq(duel_type)]
        parts.append(_add_above(_side(rows, "att_player_id", "att_team_id", ATT_STATS, prefix, f"{prefix}duels"),
                                ATT_STATS, prefix))
    out = parts[0]
    for part in parts[1:]:
        out = out.merge(part, on=KEYS, how="outer")
    value_cols = out.columns.difference(KEYS)
    out[value_cols] = out[value_cols].fillna(0)
    count_cols = [c for c in value_cols if not c.startswith(("x_", "dribble_x_", "offduel_x_"))
                  and not c.endswith("_above_expected")]
    out[count_cols] = out[count_cols].astype(int)
    return out.sort_values(KEYS).reset_index(drop=True)


def player_season(player_match_table):
    """Season sums per player and team, with actual and expected rates per duel."""
    keys = ["season_id", "year", "player_id", "team_id"]
    sums = player_match_table.drop(columns="match_id").groupby(keys, dropna=False).sum()
    sums.insert(0, "matches", player_match_table.groupby(keys, dropna=False)["match_id"].nunique())
    for n_col, stats, prefix in (("def_duels", DEF_STATS, ""), ("att_duels", ATT_STATS, ""),
                                 ("dribble_duels", ATT_STATS, "dribble_"), ("offduel_duels", ATT_STATS, "offduel_")):
        n = sums[n_col].replace(0, np.nan)
        for stat in stats:
            sums[f"{prefix}{stat}_rate"] = sums[f"{prefix}{stat}"] / n
            sums[f"{prefix}x_{stat}_rate"] = sums[f"{prefix}x_{stat}"] / n
            sums[f"{prefix}{stat}_rate_above_expected"] = sums[f"{prefix}{stat}_rate"] - sums[f"{prefix}x_{stat}_rate"]
    return sums.reset_index()
