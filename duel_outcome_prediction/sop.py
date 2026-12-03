"""Speed-of-play (SOP) features: what the ball did in the 30 s / 60 s before each duel.

Window = events of the same match and period with a timestamp strictly before the duel's (so neither row of the
duel itself, nor anything at the same instant, is in it) and at most W seconds earlier. Events without a location
or a team are skipped.

Each event's location is put in one fixed frame per match (the home team's attacking frame: away events are
flipped 100 - x, 100 - y) and turned into metres (105 x 68). For a window with events e_1 .. e_n and the duel d:
  n_events_W   = n
  dist_W       = path length e_1 -> e_2 -> ... -> e_n -> d  (0 when n = 0)
  delta_x_W    = x(d) - x(e_1) from the DEFENDING team's view: positive = the ball moved away from the
                 defender's goal, negative = the opponent pushed toward it (0 when n = 0)
  n_events_ratio_30v60 = (n_30 / 30) / (n_60 / 60)   rate in the last 30 s vs the last 60 s (NaN when n_60 = 0)
  dist_ratio_30v60     = dist_30 / dist_60                                         (NaN when dist_60 = 0)
  delta_x_diff_30v60   = delta_x_30 - delta_x_60
"""
import numpy as np
import pandas as pd

from duel_outcome_prediction import config

_SEGMENT_SCALE = 1e5     # key = segment * scale + ts; must exceed the longest match clock + window (s)


def fixed_frame_metres(loc_x, loc_y, is_home):
    """Event location (own team's frame, 0-100) -> the home team's frame in metres."""
    loc_x, loc_y = np.asarray(loc_x, float), np.asarray(loc_y, float)
    home = np.asarray(is_home, bool)
    fx = np.where(home, loc_x, 100 - loc_x) * config.METRES_X
    fy = np.where(home, loc_y, 100 - loc_y) * config.METRES_Y
    return fx, fy


def segment_keys(frame, segments):
    """Sortable key per row: segment number (match, period) * scale + ts. NaN when the segment is unknown."""
    seg = pd.MultiIndex.from_frame(frame[["match_id", "period_order"]]).map(segments)
    seg = np.asarray(seg, float)
    return seg * _SEGMENT_SCALE + frame["ts"].to_numpy(float), seg


def _path_events(events):
    ok = events["loc_x"].notna() & events["loc_y"].notna() & events["team_id"].notna() & events["ts"].notna()
    path = events.loc[ok, ["match_id", "period_order", "ts", "loc_x", "loc_y", "is_home"]]
    return path.sort_values(["match_id", "period_order", "ts"], kind="stable").reset_index(drop=True)


def window_stats(keys, fx, fy, cum, duel_keys, duel_fx, duel_fy, def_sign, window):
    """n, dist, delta_x for one window length. keys / fx / fy / cum = sorted path events (cum = cumulative step
    distance within the segment); duel_* = one entry per duel (NaN key = no events for that segment)."""
    known = np.isfinite(duel_keys)
    safe = np.where(known, duel_keys, -np.inf)
    end = np.searchsorted(keys, safe, side="left")
    start = np.searchsorted(keys, safe - window, side="left")
    n = np.where(known, end - start, 0)
    has = n > 0
    first = np.where(has, start, 0)
    last = np.where(has, end - 1, 0)
    inner = np.where(has, cum[last] - cum[first], 0.0)          # e_1 -> ... -> e_n (same segment)
    to_duel = np.where(has, np.hypot(duel_fx - fx[last], duel_fy - fy[last]), 0.0)
    dist = inner + to_duel
    delta_x = np.where(has, (duel_fx - fx[first]) * def_sign, 0.0)
    return n, dist, delta_x


def sop_features(events, duels, home_col="def_is_home"):
    """All 9 SOP features for each duel row (same index as duels).

    events: match_id, period_order, ts, team_id, is_home, loc_x, loc_y (any order)
    duels:  match_id, period_order, ts, x_raw, y_raw (0-100, in the reference team's frame) and home_col =
            whether the reference team is at home. Reference team = the defender for duels (delta_x > 0 = away
            from the defender's goal); for other actions pass the actor's team (delta_x > 0 = toward the
            opponent's goal).
    """
    path = _path_events(events)
    segments = {k: i for i, k in enumerate(pd.MultiIndex.from_frame(
        path[["match_id", "period_order"]].drop_duplicates()))}
    keys, seg = segment_keys(path, segments)
    fx, fy = fixed_frame_metres(path["loc_x"], path["loc_y"], path["is_home"])
    step = np.r_[0.0, np.hypot(np.diff(fx), np.diff(fy))]
    step[np.r_[True, seg[1:] != seg[:-1]]] = 0.0               # no step across a segment boundary
    cum = np.cumsum(step)

    duel_keys, _ = segment_keys(duels, segments)
    def_home = duels[home_col].fillna(False).to_numpy(bool)
    dfx, dfy = fixed_frame_metres(duels["x_raw"], duels["y_raw"], def_home)
    def_sign = np.where(def_home, 1.0, -1.0)                    # home defender's goal is at fixed x = 0

    out = {}
    for w in config.SOP_WINDOWS:
        n, dist, dx = window_stats(keys, fx, fy, cum, duel_keys, dfx, dfy, def_sign, w)
        out[f"n_events_{w}s"], out[f"dist_{w}s"], out[f"delta_x_{w}s"] = n, dist, dx
    short, long = config.SOP_WINDOWS
    with np.errstate(divide="ignore", invalid="ignore"):
        out[f"n_events_ratio_{short}v{long}"] = np.where(
            out[f"n_events_{long}s"] > 0,
            (out[f"n_events_{short}s"] / short) / (out[f"n_events_{long}s"] / long), np.nan)
        out[f"dist_ratio_{short}v{long}"] = np.where(
            out[f"dist_{long}s"] > 0, out[f"dist_{short}s"] / out[f"dist_{long}s"], np.nan)
    out[f"delta_x_diff_{short}v{long}"] = out[f"delta_x_{short}s"] - out[f"delta_x_{long}s"]
    return pd.DataFrame(out, index=duels.index)[config.SOP_ALL]
