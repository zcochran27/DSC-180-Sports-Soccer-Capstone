"""Phase of play BEFORE the duel (user's choice).

The phase on the duel row itself leaks the result: phases_of_play labels a defender who wins the ball as side
'in'. So the feature comes from the last event of the same match and period whose timestamp is strictly before the
duel's (both rows of the duel share its timestamp, so neither can be picked):

    phase_before = '<phase>_att'   the attacker's team had the ball in that phase
                   '<phase>_def'   the defender's team had it
                   'chaotic_none'  no team in possession (contested / loose ball)
                   'none'          no earlier event in the period, or the event has no phase label
"""
import numpy as np
import pandas as pd

from duel_outcome_prediction import config
from duel_outcome_prediction.sop import segment_keys


def phase_before(events, duels, team_col="att_team_id", sides=("att", "def"), levels=None):
    """Categorical phase_before per duel row (same index as duels).

    events: match_id, period_order, ts, event_id, phase, team_in_possession_id
    duels:  match_id, period_order, ts, team_col
    sides:  suffix when team_col's team had the ball / the other team had it (other actions can pass e.g.
            team_col="team_id", sides=("own", "opp") with matching levels).
    """
    levels = levels or config.PHASE_BEFORE_LEVELS
    ev = events.loc[events["ts"].notna(), ["match_id", "period_order", "ts", "event_id", "phase",
                                            "team_in_possession_id"]]
    ev = ev.sort_values(["match_id", "period_order", "ts", "event_id"], kind="stable").reset_index(drop=True)
    segments = {k: i for i, k in enumerate(pd.MultiIndex.from_frame(
        ev[["match_id", "period_order"]].drop_duplicates()))}
    keys, seg = segment_keys(ev, segments)
    duel_keys, duel_seg = segment_keys(duels, segments)

    known = np.isfinite(duel_keys)
    prev = np.searchsorted(keys, np.where(known, duel_keys, -np.inf), side="left") - 1
    ok = known & (prev >= 0)
    ok &= np.where(ok, seg[np.clip(prev, 0, None)] == duel_seg, False)    # same match and period
    idx = np.clip(prev, 0, None)

    phase = ev["phase"].to_numpy(object)[idx]
    team = ev["team_in_possession_id"].astype("float64").to_numpy()[idx]
    att = duels[team_col].astype("float64").to_numpy()
    side = np.where(np.isnan(team), "none", np.where(team == att, sides[0], sides[1]))
    label = np.where(pd.isna(phase), "none", np.char.add(np.char.add(phase.astype(str), "_"), side))
    label = np.where(ok, label, "none")
    result = pd.Series(label, index=duels.index)
    result = result.where(result.isin(levels), "none")
    return pd.Categorical(result, categories=levels)
