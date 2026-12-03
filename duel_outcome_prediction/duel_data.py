"""Ground duel pairs with their outcome, phase before the duel and speed-of-play features.

One row per DEFENSIVE duel (the defender's row), joined to the attacker's row of the same duel through
ground_duel_related_duel_id (an offensive_duel or a dribble). Scope as in event_clustering: 2021-2025 Fall regular
season, tournaments removed (match_filter), men and women separately, goalkeeper / unknown-position defenders
dropped (event_clustering.event_data.clean_events).

Label (one source for both players, user): the defender's flags, recovered > stopped > beat
(event_clustering.duel_clustering.duel_zones.defensive_outcome). The attacker of the same duel gets the mirror:
beat = attacker beat the defender, recovered = attacker dispossessed, stopped = attacker stopped.

Coordinates: x, y on 120 x 80 in the defender's own frame (own goal at x = 0), like duel_zones.

    con = common.connect()
    duels = duel_data.load_duels("female", con)          # parquet cache after the first call
"""
import numpy as np
import pandas as pd

from duel_outcome_prediction import config, phase_features, sop
from event_clustering import event_data
from event_clustering.duel_clustering import duel_zones
from possession_team_strength_adjustment import match_filter

_MATCH_SCOPE = """
    FROM wyscout.matches ma
    JOIN wyscout.season_terms t ON ma.season_id = t.season_id AND ma.comp_id = t.comp_id
    JOIN wyscout.competitions c ON c.comp_id = ma.comp_id
    WHERE t.term = 'Fall' AND t.kind = 'regular' AND ma.status = 'Played'
      AND c.gender = '{gender}' AND t.year = {year}
      {regular_only}
"""

_PERIOD_ORDER = "CASE {p}.period WHEN '1H' THEN 1 WHEN '2H' THEN 2 WHEN '1E' THEN 3 WHEN '2E' THEN 4 ELSE 5 END"
_TS = "epoch(CAST({p}.match_timestamp AS INTERVAL))"


_IDS_SCOPE = """
    FROM wyscout.matches ma
    LEFT JOIN wyscout.season_terms t ON ma.season_id = t.season_id AND ma.comp_id = t.comp_id
    WHERE ma.match_id IN ({ids})
"""

# Matches of one gender that have events but are outside the cohort (other terms / years, tournaments): these
# are scored with the average of the fold models (scoring.py).
_COHORT_CONDITION = f"""(t.term = 'Fall' AND t.kind = 'regular' AND ma.status = 'Played'
      AND t.year BETWEEN {config.YEARS[0]} AND {config.YEARS[1]} {match_filter.REGULAR_ONLY_SQL})"""


def _scope(gender, year, match_ids=None):
    """Cohort matches of one gender and season (optionally only match_ids), or with year=None exactly the
    match_ids given, whatever their term."""
    if year is None:
        if match_ids is None:
            raise ValueError("year=None needs match_ids")
        return _IDS_SCOPE.format(ids=", ".join(str(int(m)) for m in match_ids))
    scope = _MATCH_SCOPE.format(gender=gender, year=int(year), regular_only=match_filter.REGULAR_ONLY_SQL)
    if match_ids is not None:
        scope += f" AND ma.match_id IN ({', '.join(str(int(m)) for m in match_ids)})"
    return scope


def matches_sql(gender, year):
    return f"SELECT ma.match_id {_scope(gender, year)} ORDER BY ma.match_id"


def rest_matches_sql(gender):
    """Matches of one gender with events that are NOT in the cohort."""
    return f"""
        SELECT ma.match_id
        FROM wyscout.matches ma
        LEFT JOIN wyscout.season_terms t ON ma.season_id = t.season_id AND ma.comp_id = t.comp_id
        LEFT JOIN wyscout.competitions c ON c.comp_id = ma.comp_id
        WHERE c.gender = '{gender}' AND NOT coalesce({_COHORT_CONDITION}, FALSE)
          AND ma.match_id IN (SELECT DISTINCT match_id FROM wyscout.events)
        ORDER BY ma.match_id
    """


def duels_sql(gender, year, match_ids=None):
    return f"""
        WITH m AS (SELECT ma.match_id, ma.season_id, ma.home_team_id, t.year {_scope(gender, year, match_ids)})
        SELECT d.match_id, m.season_id, m.year,
               d.event_id AS def_event_id, a.event_id AS att_event_id,
               d.player_id AS def_player_id, d.team_id AS def_team_id, d.player_position AS position,
               d.opponent_team_id AS att_team_id,
               a.player_id AS att_player_id, a.player_position AS att_position, a.ground_duel_duel_type AS att_duel_type,
               d.loc_x AS x, d.loc_y AS y,
               {_PERIOD_ORDER.format(p='d')} AS period_order, {_TS.format(p='d')} AS ts,
               (d.team_id = m.home_team_id) AS def_is_home,
               d.ground_duel_recovered_possession AS {duel_zones.COL_RECOV},
               d.ground_duel_stopped_progress AS {duel_zones.COL_STOP}
        FROM wyscout.events d
        JOIN m ON m.match_id = d.match_id
        LEFT JOIN wyscout.events a ON a.match_id = d.match_id AND a.event_id = d.ground_duel_related_duel_id
             AND a.ground_duel_duel_type IN ('offensive_duel', 'dribble')
        WHERE d.ground_duel_duel_type = 'defensive_duel' AND d.period <> 'P'
    """


def events_sql(gender, year, match_ids=None):
    """Every event of the matches (for speed of play and the phase before the duel), in match order."""
    return f"""
        WITH m AS (SELECT ma.match_id, ma.home_team_id {_scope(gender, year, match_ids)})
        SELECT e.match_id, e.event_id, {_PERIOD_ORDER.format(p='e')} AS period_order, {_TS.format(p='e')} AS ts,
               e.team_id, (e.team_id = m.home_team_id) AS is_home, e.loc_x, e.loc_y,
               ep.phase, ep.team_in_possession_id
        FROM wyscout.events e
        JOIN m ON m.match_id = e.match_id
        LEFT JOIN wyscout.event_phases ep ON ep.match_id = e.match_id AND ep.event_id = e.event_id
        WHERE e.period <> 'P'
        ORDER BY e.match_id, period_order, ts, e.event_id
    """


def clean_duels(raw):
    """Position groups, drops (GK / unknown defender, no location, no timestamp), label and 120 x 80 coordinates.
    Returns (table, drop counts)."""
    df, drops = event_data.clean_events(raw, "ground_duel")
    no_ts = df["ts"].isna()
    drops["no_timestamp"] = int(no_ts.sum())
    df = df.loc[~no_ts].reset_index(drop=True)
    df["outcome"] = duel_zones.defensive_outcome(df)
    df = df.drop(columns=[duel_zones.COL_RECOV, duel_zones.COL_STOP])
    df["att_group"] = df["att_position"].map(event_data.POSITION_GROUPS)
    df["x_raw"], df["y_raw"] = df["x"], df["y"]          # Wyscout 0-100, defender's frame
    df["x"] = (df["x_raw"] * duel_zones.PITCH_X / 100).astype(float)
    df["y"] = (df["y_raw"] * duel_zones.PITCH_Y / 100).astype(float)
    drops["kept"] = len(df)
    return df, drops


def add_features(duels, events):
    """Phase before the duel + all speed-of-play features (events = events_sql rows of the same matches)."""
    out = duels.copy()
    out["phase_before"] = phase_features.phase_before(events, out)
    sop_table = sop.sop_features(events, out)
    for col in sop_table:
        out[col] = sop_table[col].to_numpy()
    return out


def build_year(con, gender, year, match_ids=None):
    raw = con.execute(duels_sql(gender, year, match_ids)).df()
    duels, drops = clean_duels(raw)
    events = con.execute(events_sql(gender, year, match_ids)).df()
    duels = add_features(duels, events)
    drops.update(gender=gender, year=None if year is None else int(year), events=len(events))
    return duels, drops


def cache_path(gender):
    return config.CACHE_DIR / f"{gender}_duels.parquet"


def load_duels(gender, con=None, refresh=False, years=config.YEARS, sample_matches=None, seed=config.SEED):
    """Duel table for one gender. Cached as parquet unless sample_matches (a test run on that many random matches
    per season, never cached)."""
    path = cache_path(gender)
    if sample_matches is None and path.exists() and not refresh:
        return pd.read_parquet(path)
    if con is None:
        from low_minute_player_analysis import common
        con = common.connect()
    parts, drop_rows = [], []
    rng = np.random.default_rng(seed)
    for year in range(years[0], years[1] + 1):
        match_ids = None
        if sample_matches is not None:
            all_ids = con.execute(matches_sql(gender, year)).df()["match_id"].to_numpy()
            match_ids = rng.choice(all_ids, size=min(sample_matches, len(all_ids)), replace=False)
        duels, drops = build_year(con, gender, year, match_ids)
        parts.append(duels)
        drop_rows.append(drops)
        print(f"{gender} {year}: {len(duels):,} duels from {drops['events']:,} events")
    table = pd.concat(parts, ignore_index=True)
    table["phase_before"] = pd.Categorical(table["phase_before"], categories=config.PHASE_BEFORE_LEVELS)
    if sample_matches is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)
        pd.DataFrame(drop_rows).to_csv(path.with_suffix(".drops.csv"), index=False)
    return table
