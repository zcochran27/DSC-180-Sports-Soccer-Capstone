"""Player profiles for the archetypes: how many events of each cluster every player had.

Source: the event clusters saved to MotherDuck by event_clustering/export_clusters.py
    wyscout.event_clusters       event_id, event_type, cluster_id
    wyscout.cluster_definitions  cluster_id, event_type, position_group, cluster_number, pass_zone, pass_shape
Those only hold qualifying events (2021-2025 Fall regular season, tournaments removed, known non-GK position).

One profile row = player x season (year) x position group (user choice 2026-11-20). The position group is the
group of the EVENT (the position the player had at that moment), so a player who moved from CB to CM during a
season gets two rows, each built only from the events in that group.

Minutes per group: minutes come once per match (player_match_stats), events carry their own position. Each
match's minutes are split across groups by the player's share of clustered events in each group in that match
(a full match at CB = 90 CB minutes; a 50/50 CB / CM match = 45 + 45). Rows need >= MIN_MINUTES in the group.

    con = common.connect()
    data = player_data.load_all(con)                  # parquet caches in results/ (con may be None once cached)
    profiles = player_data.build_profiles(data)       # {"rows": ..., "counts": ...}  (FIT_YEARS only)

Since 2026-12-03 the event_clusters table also has 2026 events. build_profiles keeps FIT_YEARS by default, so the
archetypes are fit on the same rows as before; assign.py builds every season with years=None.
Keep the cluster_locations cache from the fit seasons (it decides the opposition-box aerial cluster).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from event_clustering import event_data
from event_clustering.side_handling import RIGHT_SIDED
from possession_team_strength_adjustment import match_filter

RESULTS_DIR = Path(__file__).parent / "results"
CACHE_DIR = RESULTS_DIR / "data"
GENDERS = event_data.GENDERS
GROUPS = event_data.OUTFIELD_GROUPS
EVENT_TYPES = ["shot", "pass", "aerial_duel", "defensive_duel", "offensive_duel"]
MIN_MINUTES = 270
# Seasons the archetypes are FIT on (user, 2026-12-03). wyscout.event_clusters also holds 2026 events since
# then; later seasons are only labelled with the fitted archetypes (assign.py), never used for fitting.
FIT_YEARS = (2021, 2025)

_SEASON_JOIN = f"""
    JOIN wyscout.matches ma ON e.match_id = ma.match_id
    JOIN wyscout.season_terms t ON ma.season_id = t.season_id AND ma.comp_id = t.comp_id
    JOIN wyscout.competitions c ON c.comp_id = ma.comp_id
    WHERE t.term = 'Fall' AND t.kind = 'regular' AND ma.status = 'Played'
      {match_filter.REGULAR_ONLY_SQL}
"""

# Events per player x match x cluster.
COUNTS_SQL = f"""
    SELECT c.gender, e.player_id, t.year, e.match_id, ec.cluster_id, CAST(count(*) AS INTEGER) AS n
    FROM wyscout.event_clusters ec
    JOIN wyscout.events e ON e.event_id = ec.event_id
    {_SEASON_JOIN}
    GROUP BY ALL
"""

# Where each cluster's events are on average (per gender), for the pitch plots. Every right-sided position
# (outside backs / wingers and RCB, RCMF, RDMF, RAMF, ...) is mirrored (y -> 100 - y), the same side handling the
# events got when they were assigned to clusters (side_handling.LABEL_SIDE = 'all_sided').
_RIGHT = ", ".join(f"'{p}'" for p in sorted(RIGHT_SIDED))
LOCATIONS_SQL = f"""
    WITH ev AS (
        SELECT c.gender, ec.cluster_id, e.loc_x AS x, e.loc_y AS y,
               e.pass_end_location_x AS end_x, e.pass_end_location_y AS end_y,
               (upper(e.player_position) IN ({_RIGHT})) AS mirror
        FROM wyscout.event_clusters ec
        JOIN wyscout.events e ON e.event_id = ec.event_id
        {_SEASON_JOIN}
    )
    SELECT gender, cluster_id, CAST(count(*) AS BIGINT) AS n_events,
           avg(x) AS x, avg(CASE WHEN mirror THEN 100 - y ELSE y END) AS y,
           avg(end_x) AS end_x, avg(CASE WHEN mirror THEN 100 - end_y ELSE end_y END) AS end_y
    FROM ev GROUP BY ALL
"""

MINUTES_SQL = f"""
    SELECT e.player_id, e.match_id, max(e.total_minutes_on_field) AS minutes
    FROM wyscout.player_match_stats e
    {_SEASON_JOIN}
      AND e.total_minutes_on_field > 0
    GROUP BY ALL
"""

PLAYERS_SQL = "SELECT player_id, short_name AS name, first_name, last_name FROM wyscout.players"

QUERIES = {"cluster_counts": COUNTS_SQL, "cluster_locations": LOCATIONS_SQL, "minutes": MINUTES_SQL,
           "players": PLAYERS_SQL,
           "cluster_definitions": "SELECT * FROM wyscout.cluster_definitions ORDER BY cluster_id"}


def cache_path(name):
    return CACHE_DIR / f"{name}.parquet"


def load_table(con, name, refresh=False):
    """One of QUERIES, from the parquet cache unless refresh=True or it is missing."""
    path = cache_path(name)
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    df = con.execute(QUERIES[name]).df()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def load_all(con=None, refresh=False):
    """Every table above as a dict (the first run takes a few minutes: ~21.7M events are aggregated)."""
    return {name: load_table(con, name, refresh) for name in QUERIES}


def split_minutes(match_counts, minutes):
    """Minutes per player x match x group, split by the share of the player's events in each group.

    match_counts: gender, player_id, year, match_id, group, n  (events per player-match-group)
    minutes:      player_id, match_id, minutes
    Matches with no minutes row get 0 minutes (their events still count)."""
    out = match_counts.merge(minutes, how="left", on=["player_id", "match_id"])
    out["minutes"] = out["minutes"].fillna(0.0)
    total = out.groupby(["player_id", "match_id"])["n"].transform("sum")
    out["group_minutes"] = out["minutes"] * out["n"] / total
    return out


def build_profiles(data, min_minutes=MIN_MINUTES, years=FIT_YEARS):
    """The profile tables.

    rows:   one row per gender, player_id, year, group with minutes, matches, n_<event_type> and the
            player's name; only rows with >= min_minutes in the group
    counts: gender, player_id, year, group, event_type, cluster_number, n   (events per cluster, same rows)
    all_rows: the rows before the minutes filter (for coverage tables)
    years: (first, last) seasons to use (default FIT_YEARS); None = every season in the data
    """
    defs = data["cluster_definitions"][["cluster_id", "event_type", "position_group", "cluster_number"]]
    events = data["cluster_counts"]
    if years is not None:
        events = events[events["year"].between(years[0], years[1])]
    events = events.merge(defs, on="cluster_id", how="left")
    if events["event_type"].isna().any():
        raise ValueError("cluster_counts has cluster_ids missing from cluster_definitions")
    events = events.rename(columns={"position_group": "group"})
    keys = ["gender", "player_id", "year", "group"]

    per_match = events.groupby(keys + ["match_id"], as_index=False)["n"].sum()
    per_match = split_minutes(per_match, data["minutes"])
    rows = per_match.groupby(keys, as_index=False).agg(minutes=("group_minutes", "sum"),
                                                       matches=("match_id", "nunique"),
                                                       n_events=("n", "sum"))
    by_type = events.pivot_table(index=keys, columns="event_type", values="n", aggfunc="sum", fill_value=0)
    by_type = by_type.reindex(columns=EVENT_TYPES, fill_value=0).add_prefix("n_").reset_index()
    rows = rows.merge(by_type, on=keys)
    rows = rows.merge(data["players"][["player_id", "name"]], on="player_id", how="left")
    rows = rows.sort_values(keys).reset_index(drop=True)

    kept = rows[rows["minutes"] >= min_minutes].reset_index(drop=True)
    counts = events.groupby(keys + ["event_type", "cluster_number"], as_index=False)["n"].sum()
    counts = counts.merge(kept[keys], on=keys)
    return {"rows": kept, "counts": counts, "all_rows": rows}


def coverage(profiles):
    """Rows per gender x group before / after the minutes filter."""
    def count(df, name):
        return df.groupby(["gender", "group"]).size().rename(name)
    table = pd.concat([count(profiles["all_rows"], "all_rows"), count(profiles["rows"], "kept_rows")], axis=1)
    table["kept_share"] = (table["kept_rows"] / table["all_rows"]).round(3)
    return table.reset_index()


def group_rows(profiles, gender, group):
    """The kept rows of one gender x group, in a fixed order."""
    rows = profiles["rows"]
    return rows[(rows["gender"] == gender) & (rows["group"] == group)].reset_index(drop=True)


def few_event_shares(profiles, min_events):
    """Share of kept rows with fewer than min_events of each event type, per gender x group."""
    rows = profiles["rows"]
    out = rows.groupby(["gender", "group"])[[f"n_{t}" for t in EVENT_TYPES]].agg(
        lambda s: float(np.mean(s < min_events)))
    out.columns = EVENT_TYPES
    return out.round(3).reset_index()
