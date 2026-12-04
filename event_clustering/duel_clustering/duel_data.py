"""Ground duels (defensive + offensive) with their outcome flags, in the format duel_zones.py expects.

Same rules as event_clustering/event_data.py: 2021-2025 Fall regular season, tournaments removed, men and women
separately, raw event position label -> position group, GK and unknown positions dropped.
Duel type comes from ground_duel_duel_type ('defensive_duel' / 'offensive_duel'), like duel_zones.py.

Coordinates: Wyscout 0-100 (x, y) are kept, and start_x / start_y are added on the 120 x 80 scale used by
duel_zones.py and zone_meta.json (start_x = 1.2 x, start_y = 0.8 y). Both are in the frame of the player's own
team (x = 0 own goal).

    duels = duel_data.load_duels("female")          # parquet cache after the first call
"""
import numpy as np
import pandas as pd

from event_clustering import event_data
from event_clustering.duel_clustering import duel_zones
from possession_team_strength_adjustment import match_filter

DUEL_TYPES = ["defensive_duel", "offensive_duel"]
FLAGS = {  # database column -> column name duel_zones.py uses
    "ground_duel_duel_type": duel_zones.COL_TYPE,
    "ground_duel_recovered_possession": duel_zones.COL_RECOV,
    "ground_duel_stopped_progress": duel_zones.COL_STOP,
    "ground_duel_kept_possession": "groundDuel_keptPossession",
    "ground_duel_progressed_with_ball": "groundDuel_progressedWithBall",
}


def _sql(gender, years):
    flags = ", ".join(f"e.{c}" for c in FLAGS)
    return f"""
        SELECT e.match_id, e.event_id, e.player_id, e.team_id, t.year,
               e.player_position AS position, e.loc_x AS x, e.loc_y AS y, {flags}
        FROM wyscout.events e
        JOIN wyscout.matches ma ON e.match_id = ma.match_id
        JOIN wyscout.season_terms t ON ma.season_id = t.season_id AND ma.comp_id = t.comp_id
        JOIN wyscout.competitions c ON c.comp_id = ma.comp_id
        WHERE t.term = 'Fall' AND t.kind = 'regular' AND ma.status = 'Played'
          AND c.gender = '{gender}' AND t.year BETWEEN {years[0]} AND {years[1]}
          AND e.ground_duel_duel_type IN ('defensive_duel', 'offensive_duel')
          {match_filter.REGULAR_ONLY_SQL}
    """


def cache_path(gender, years=event_data.YEARS):
    return event_data.CACHE_DIR / f"{gender}_ground_duel{event_data.years_suffix(years)}.parquet"


def load_duels(gender, refresh=False, con=None, years=event_data.YEARS):
    """Defensive + offensive ground duels of one gender. Loads from MotherDuck the first time (or refresh=True).
    years: other seasons than event_data.YEARS (e.g. (2026, 2026)) get their own cache file."""
    path = cache_path(gender, years)
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    if con is None:
        from low_minute_player_analysis import common
        con = common.connect()
    raw = con.execute(_sql(gender, years)).df()
    df, drops = event_data.clean_events(raw, "ground_duel")
    df = df.rename(columns=FLAGS)
    for col in list(FLAGS.values())[1:]:
        df[col] = df[col].fillna(False).astype(bool)
    df["start_x"] = (df["x"] * duel_zones.PITCH_X / 100).astype(np.float32)
    df["start_y"] = (df["y"] * duel_zones.PITCH_Y / 100).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    pd.DataFrame([drops]).assign(gender=gender, event_type="ground_duel").to_csv(
        path.with_suffix(".drops.csv"), index=False)
    return df
