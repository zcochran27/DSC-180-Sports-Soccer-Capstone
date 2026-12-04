"""Save the final cluster of every qualifying event to MotherDuck (wyscout_dev.wyscout).

Two tables (replaced on every run):
    wyscout.event_clusters       event_id, event_type, cluster_id        one row per qualifying event
    wyscout.cluster_definitions  cluster_id, event_type, position_group, cluster_number, pass_zone, pass_shape

Where the clusters come from (final_clusters.ipynb):
    shot, aerial_duel                shared K-means (women + men) at the chosen K       cluster_number = cluster
    pass                             shared zones x 3 shapes                            cluster_number = zone*3 + shape
    defensive_duel, offensive_duel   saved duel zones (zone_meta.json), per position group, side-handled
Side handling when assigning (side_handling.LABEL_SIDE, default 'all_sided', user choice 2026-11-20): every
right-sided position is mirrored before it gets its cluster - outside backs / wingers (RB, RWB, RB5, RW, RWF) and
central ones (RCB, RCB3, RCMF, RCMF3, RDMF, RAMF). The models are fit exactly as before.
Qualifying event = the clustering rules: 2021-2025 Fall regular season, tournaments removed, known non-GK
position; passes open play with a valid end; duels = ground duels by ground_duel_duel_type. Mirrored copies used
for fitting are never written.
cluster_id = 1..N in a fixed order (event type, then position group, then cluster number). It depends on the
chosen K and the fitted models (fixed seeds), so rerun the export after changing a K.

    definitions = export_clusters.cluster_definitions(point_fits, pass_fits)
    event_clusters = export_clusters.build_tables(point_fits, pass_fits, definitions)
    export_clusters.write_to_database(con, event_clusters, definitions)

Later seasons (user, 2026-12-03): 2026 events get clusters from the SAME models (fit on 2021-2025, no refit)
and are appended to wyscout.event_clusters, so the archetypes can label 2026 player-seasons.
    check = export_clusters.compare_with_database(con, event_clusters)      # 2021-2025 relabel = live table?
    new = export_clusters.build_tables(point_fits, pass_fits, definitions, years=(2026, 2026))
    export_clusters.append_to_database(con, new, year=2026)
write_to_database REPLACES the table, so after a full re-export the 2026 append has to be run again.
"""
import numpy as np
import pandas as pd

from event_clustering import event_data, pass_zones, runs, shared_models
from event_clustering.duel_clustering import duel_runs, duel_zones

EVENT_TYPES = ["shot", "aerial_duel", "pass", "defensive_duel", "offensive_duel"]
DUEL_TYPES = ["defensive_duel", "offensive_duel"]
GROUPS = event_data.OUTFIELD_GROUPS


def cluster_definitions(point_fits, pass_fits):
    """One row per cluster: cluster_id (1..N), event_type, position_group, cluster_number, pass_zone, pass_shape."""
    zones = sorted(int(z) for z in np.unique(duel_runs.saved_zones()["Z"]))
    rows = []
    for event_type in EVENT_TYPES:
        for group in GROUPS:
            if event_type in shared_models.POINT_TYPES:
                numbers = [(c, None, None) for c in range(point_fits[(event_type, group)][0]["k"])]
            elif event_type == "pass":
                k_zone = pass_fits[group][0]["k_zone"]
                numbers = [(z * pass_zones.SHAPES_PER_ZONE + s, z, s)
                           for z in range(k_zone) for s in range(pass_zones.SHAPES_PER_ZONE)]
            else:
                numbers = [(z, None, None) for z in zones]
            for number, zone, shape in numbers:
                rows.append({"event_type": event_type, "position_group": group, "cluster_number": number,
                             "pass_zone": zone, "pass_shape": shape})
    out = pd.DataFrame(rows)
    out.insert(0, "cluster_id", np.arange(1, len(out) + 1))
    return out.astype({"cluster_id": "int32", "cluster_number": "int32",
                       "pass_zone": "Int32", "pass_shape": "Int32"})


def event_labels(point_fits, pass_fits, years=None):
    """Every qualifying event of both genders: event_id, event_type, position_group, cluster_number.
    years: None = the fitting seasons (event_data.YEARS); e.g. (2026, 2026) labels later seasons."""
    parts = []
    for gender in event_data.GENDERS:
        for event_type in shared_models.POINT_TYPES + ["pass"]:
            for group in GROUPS:
                df = runs.label_frame(gender, group, event_type, years=years)
                if event_type == "pass":
                    zone, shape = shared_models.label_passes(pass_fits[group][0], df)
                    number = zone * pass_zones.SHAPES_PER_ZONE + shape
                else:
                    number = shared_models.label_points(point_fits[(event_type, group)][0], df)
                parts.append(pd.DataFrame({"event_id": df["event_id"].to_numpy(), "event_type": event_type,
                                           "position_group": group, "cluster_number": number}))
        duels = duel_runs.label_duels(gender, years=years)
        parts.append(pd.DataFrame({"event_id": duels["event_id"].to_numpy(),
                                   "event_type": duels[duel_zones.COL_TYPE].to_numpy(),
                                   "position_group": duels["group"].astype(str).to_numpy(),
                                   "cluster_number": duels["zone_side"].to_numpy()}))
        print(f"labelled {gender}", flush=True)
    return pd.concat(parts, ignore_index=True)


def build_tables(point_fits, pass_fits, definitions=None, years=None):
    """(event_id, event_type, cluster_id) for every qualifying event, checked: every event has a cluster and
    event_id is unique. years: see event_labels."""
    definitions = cluster_definitions(point_fits, pass_fits) if definitions is None else definitions
    labels = event_labels(point_fits, pass_fits, years)
    labels["cluster_number"] = labels["cluster_number"].astype("int32")
    keys = definitions[["cluster_id", "event_type", "position_group", "cluster_number"]]
    out = labels.merge(keys, how="left", on=["event_type", "position_group", "cluster_number"])
    if out["cluster_id"].isna().any():
        raise ValueError(f"{int(out['cluster_id'].isna().sum())} events have no cluster definition")
    if out["event_id"].duplicated().any():
        raise ValueError(f"{int(out['event_id'].duplicated().sum())} duplicated event_ids")
    out = out[["event_id", "event_type", "cluster_id"]]
    return out.astype({"event_id": "int64", "cluster_id": "int32"})


def write_to_database(con, event_clusters, definitions):
    """Replace wyscout.event_clusters and wyscout.cluster_definitions. Returns the row counts written."""
    con.register("definitions_df", definitions)
    con.register("event_clusters_df", event_clusters)
    try:
        con.execute("""
            CREATE OR REPLACE TABLE wyscout.cluster_definitions AS
            SELECT CAST(cluster_id AS INTEGER) AS cluster_id, CAST(event_type AS VARCHAR) AS event_type,
                   CAST(position_group AS VARCHAR) AS position_group,
                   CAST(cluster_number AS INTEGER) AS cluster_number,
                   CAST(pass_zone AS INTEGER) AS pass_zone, CAST(pass_shape AS INTEGER) AS pass_shape
            FROM definitions_df ORDER BY cluster_id
        """)
        con.execute("""
            CREATE OR REPLACE TABLE wyscout.event_clusters AS
            SELECT CAST(event_id AS BIGINT) AS event_id, CAST(event_type AS VARCHAR) AS event_type,
                   CAST(cluster_id AS INTEGER) AS cluster_id
            FROM event_clusters_df
        """)
    finally:
        con.unregister("definitions_df")
        con.unregister("event_clusters_df")
    counts = {t: con.execute(f"SELECT count(*) FROM wyscout.{t}").fetchone()[0]
              for t in ["cluster_definitions", "event_clusters"]}
    return counts


def cluster_fingerprint(event_clusters):
    """Per cluster_id: number of events and sum of event_ids (two cheap numbers that change if any event moves)."""
    return (event_clusters.groupby("cluster_id")
            .agg(n=("event_id", "size"), id_sum=("event_id", lambda s: int(s.astype("int64").sum())))
            .reset_index())


def compare_with_database(con, event_clusters):
    """Compare a fresh (2021-2025) relabel with the live wyscout.event_clusters, cluster by cluster.
    Returns (table with n / id_sum local and live, True if every cluster matches)."""
    live = con.execute("""
        SELECT cluster_id, count(*) AS n, CAST(sum(event_id) AS HUGEINT) AS id_sum
        FROM wyscout.event_clusters GROUP BY cluster_id
    """).df()
    live["id_sum"] = live["id_sum"].astype("int64")
    local = cluster_fingerprint(event_clusters)
    table = local.merge(live, how="outer", on="cluster_id", suffixes=("_local", "_live")).sort_values("cluster_id")
    same = bool(((table["n_local"] == table["n_live"]) & (table["id_sum_local"] == table["id_sum_live"])).all())
    return table.reset_index(drop=True), same


def append_to_database(con, event_clusters, year):
    """Append the clusters of one later season to wyscout.event_clusters. Refuses (nothing written) if any
    event_id is already in the table, or if any event is not a Fall match of `year`. Returns the counts."""
    con.register("new_clusters_df", event_clusters)
    try:
        overlap = con.execute("""
            SELECT count(*) FROM new_clusters_df n JOIN wyscout.event_clusters ec ON ec.event_id = n.event_id
        """).fetchone()[0]
        if overlap:
            raise ValueError(f"{overlap} event_ids are already in wyscout.event_clusters; nothing written")
        wrong = con.execute(f"""
            SELECT count(*) FROM new_clusters_df n
            LEFT JOIN wyscout.events e ON e.event_id = n.event_id
            LEFT JOIN wyscout.matches ma ON e.match_id = ma.match_id
            LEFT JOIN wyscout.season_terms t ON ma.season_id = t.season_id AND ma.comp_id = t.comp_id
            WHERE t.year IS DISTINCT FROM {int(year)} OR t.term IS DISTINCT FROM 'Fall'
        """).fetchone()[0]
        if wrong:
            raise ValueError(f"{wrong} events are not Fall {year} events; nothing written")
        before = con.execute("SELECT count(*) FROM wyscout.event_clusters").fetchone()[0]
        con.execute("""
            INSERT INTO wyscout.event_clusters
            SELECT CAST(event_id AS BIGINT), CAST(event_type AS VARCHAR), CAST(cluster_id AS INTEGER)
            FROM new_clusters_df
        """)
        after = con.execute("SELECT count(*) FROM wyscout.event_clusters").fetchone()[0]
    finally:
        con.unregister("new_clusters_df")
    if after - before != len(event_clusters):
        raise RuntimeError(f"appended {after - before} rows, expected {len(event_clusters)}")
    return {"before": int(before), "appended": int(after - before), "after": int(after)}
