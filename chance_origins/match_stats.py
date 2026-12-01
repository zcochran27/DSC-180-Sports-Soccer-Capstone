"""Per-match chance stats for players and teams, named like the API's stat columns.

Every stem gets total_<stem> (count or xG sum) and average_<stem> (per 90). The per-90 basis is the same as
the API's own average_* columns: average = total / exposure, where exposure = tagged minutes / 90 recovered
from the row's existing total_/average_ pairs (wyscout.rollup.exposure). Players with no exposure stats fall
back to total_minutes_tagged / 90; otherwise average is NULL, like the API.

Player stems (one chance counts once in the *_involved stats however many touches the player had):
  chances_involved, chance_touches, chance_xg_involved            attacking side
  opp_chances_involved, opp_chance_touches, opp_chance_xg_involved, opp_chance_missed_def_duels   defending side
  chances_started (+_xg)           the player made the origin event (attacking team)
  turnover_chances_lost (+_xg)     the player lost the ball that started an opponent chance
  turnover_chances_won (+_xg)      the player won the ball that started a chance
  set_piece_chances_taken (+_xg)   corner / free-kick chances where the player took the restart

Team stems, for the team and (suffix _against) for its opponents:
  chances, chance_xg, chance_goals, turnover_chances (+_xg), set_piece_chances (+_xg),
  chances_<category>, chance_xg_<category> for each of the seven origin categories.
"""
import numpy as np
import pandas as pd

from chance_origins.detect import CATEGORIES

PLAYER_STEMS = [
    "chances_involved", "chance_touches", "chance_xg_involved",
    "opp_chances_involved", "opp_chance_touches", "opp_chance_xg_involved", "opp_chance_missed_def_duels",
    "chances_started", "chances_started_xg",
    "turnover_chances_lost", "turnover_chances_lost_xg",
    "turnover_chances_won", "turnover_chances_won_xg",
    "set_piece_chances_taken", "set_piece_chances_taken_xg",
]
_TEAM_BASE = (["chances", "chance_xg", "chance_goals", "turnover_chances", "turnover_chances_xg",
               "set_piece_chances", "set_piece_chances_xg"]
              + [s for c in CATEGORIES for s in (f"chances_{c}", f"chance_xg_{c}")])
TEAM_STEMS = _TEAM_BASE + [f"{s}_against" for s in _TEAM_BASE]
XG_STEMS = {s for s in PLAYER_STEMS + TEAM_STEMS if "xg" in s}   # continuous, not whole-number counts


def _xg(series):
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


def _count_and_xg(frame, keys, stem):
    """frame has one row per chance per key; returns count and xG-sum columns."""
    if frame.empty:
        return pd.DataFrame()
    g = frame.groupby(keys)
    return pd.DataFrame({stem: g.size(), f"{stem}_xg": g["chance_xg"].apply(lambda s: _xg(s).sum())})


def player_stats(chances, chance_events):
    """total_<stem> per (match_id, player_id) for every player with any chance stat."""
    keys = ["match_id", "player_id"]
    parts = []
    ce = chance_events[chance_events["counts_as_touch"].astype(bool) & chance_events["player_id"].notna()].copy()
    ce["player_id"] = ce["player_id"].astype("int64")
    for side, prefix in (("attacking", ""), ("defending", "opp_")):
        sub = ce[ce["side"] == side]
        per_chance = sub.drop_duplicates(keys + ["shot_event_id"])
        g = per_chance.groupby(keys)
        parts.append(pd.DataFrame({
            f"{prefix}chances_involved": g.size(),
            f"{prefix}chance_touches": sub.groupby(keys).size(),
            f"{prefix}chance_xg_involved": g["chance_xg"].apply(lambda s: _xg(s).sum()),
        }))
    missed = ce[ce["is_missed_def_duel"]].groupby(keys).size().rename("opp_chance_missed_def_duels")
    parts.append(missed.to_frame())

    ch = chances.copy()
    for id_col, stem, mask in (
            ("origin_player_id", "chances_started", ch["origin_player_id"].notna()),
            ("turnover_player_id", "turnover_chances_lost", ch["turnover_player_id"].notna()),
            ("turnover_starter_id", "turnover_chances_won", ch["turnover_starter_id"].notna()),
            ("origin_player_id", "set_piece_chances_taken", ch["origin_player_id"].notna() & ch["is_set_piece"])):
        sub = ch[mask].rename(columns={id_col: "player_id"})
        if len(sub):
            sub["player_id"] = sub["player_id"].astype("int64")
        parts.append(_count_and_xg(sub, keys, stem))

    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=keys + [f"total_{s}" for s in PLAYER_STEMS])
    out = pd.concat(parts, axis=1).reindex(columns=PLAYER_STEMS).fillna(0.0)
    out.index = out.index.set_names(keys)
    return out.add_prefix("total_").reset_index()


def team_stats(chances):
    """total_<stem> per (match_id, team_id), for and against."""
    rows = []
    for team_col, suffix in (("team_id", ""), ("opponent_team_id", "_against")):
        ch = chances[chances[team_col].notna()].copy()
        ch["key_team"] = ch[team_col].astype("int64")
        ch["xg"] = _xg(ch["chance_xg"])
        keys = ["match_id", "key_team"]
        g = ch.groupby(keys)
        part = {"chances": g.size(), "chance_xg": g["xg"].sum(),
                "chance_goals": g["chance_goal"].sum().astype(float)}
        for name, mask in (("turnover_chances", ch["turnover"].astype(bool)),
                           ("set_piece_chances", ch["is_set_piece"].astype(bool))):
            gs = ch[mask].groupby(keys)
            part[name], part[f"{name}_xg"] = gs.size(), gs["xg"].sum()
        for cat in CATEGORIES:
            gs = ch[ch["origin_category"] == cat].groupby(keys)
            part[f"chances_{cat}"], part[f"chance_xg_{cat}"] = gs.size(), gs["xg"].sum()
        frame = pd.DataFrame(part)
        frame.columns = [f"{c}{suffix}" for c in frame.columns]
        rows.append(frame)
    rows = [r for r in rows if len(r)]
    if not rows:
        return pd.DataFrame(columns=["match_id", "team_id"] + [f"total_{s}" for s in TEAM_STEMS])
    out = pd.concat(rows, axis=1).reindex(columns=TEAM_STEMS).fillna(0.0)
    out.index = out.index.set_names(["match_id", "team_id"])
    return out.add_prefix("total_").reset_index()


def row_exposure(stat_rows, scope):
    """Per-row exposure (tagged minutes / 90), the divisor behind the API's average_* columns."""
    from wyscout.rollup import exposure
    d = pd.Series(exposure(stat_rows), index=stat_rows.index)
    if scope == "player" and "total_minutes_tagged" in stat_rows:
        fallback = pd.to_numeric(stat_rows["total_minutes_tagged"], errors="coerce") / 90.0
        d = d.where(d > 0, fallback)
    return d.where(d > 0)


def complete(stat_rows, stats, stems, scope):
    """Put chance stats on every stat-table row of the processed matches (0 when no chance) and add the
    per-90 average_<stem>. stat_rows: key columns + the exposure inputs of player/team_match_stats."""
    key = ["match_id", "player_id" if scope == "player" else "team_id"]
    totals = [f"total_{s}" for s in stems]
    out = stat_rows[key].merge(stats[key + totals], on=key, how="left")
    out[totals] = out[totals].fillna(0.0)
    exposure = row_exposure(stat_rows, scope).to_numpy()
    for s in stems:
        out[f"average_{s}"] = out[f"total_{s}"].to_numpy() / exposure
    return out
