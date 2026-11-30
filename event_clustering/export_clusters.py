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


def event_labels(point_fits, pass_fits):
    """Every qualifying event of both genders: event_id, event_type, position_group, cluster_number."""
    parts = []
    for gender in event_data.GENDERS:
        for event_type in shared_models.POINT_TYPES + ["pass"]:
            for group in GROUPS:
                df = runs.label_frame(gender, group, event_type)
                if event_type == "pass":
                    zone, shape = shared_models.label_passes(pass_fits[group][0], df)
                    number = zone * pass_zones.SHAPES_PER_ZONE + shape
                else:
                    number = shared_models.label_points(point_fits[(event_type, group)][0], df)
                parts.append(pd.DataFrame({"event_id": df["event_id"].to_numpy(), "event_type": event_type,
                                           "position_group": group, "cluster_number": number}))
        duels = duel_runs.label_duels(gender)
        parts.append(pd.DataFrame({"event_id": duels["event_id"].to_numpy(),
                                   "event_type": duels[duel_zones.COL_TYPE].to_numpy(),
                                   "position_group": duels["group"].astype(str).to_numpy(),
                                   "cluster_number": duels["zone_side"].to_numpy()}))
        print(f"labelled {gender}", flush=True)
    return pd.concat(parts, ignore_index=True)


def build_tables(point_fits, pass_fits, definitions=None):
    """(event_id, event_type, cluster_id) for every qualifying event, checked: every event has a cluster and
    event_id is unique."""
    definitions = cluster_definitions(point_fits, pass_fits) if definitions is None else definitions
    labels = event_labels(point_fits, pass_fits)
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
