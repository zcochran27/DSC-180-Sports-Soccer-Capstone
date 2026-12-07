"""Archetype-space feature vectors for the similar-players search.

Each player-season-group row gets, per dimension (offense / defense / passing), exactly the weighted, z-scored
vector the archetype K-means sees (player_archetypes/assign.py::assign): the raw features of the fitted
reference's columns, scaled with the FIT rows' mean / sd and multiplied by the fit's column weights. Few-event
rows get the fit rows' mean shares, as when they were labelled. Nothing is refit.

Similarity in the app: per dimension d = Euclidean distance, sim = 100 * max(0, 1 - d / d99), where d99 is the
99th percentile of distances between random pairs of FIT rows of that gender x group x dimension. The overall
score is the coach-weighted mean of the three.

    data = player_data.load_all()
    refs = similarity.load_refs()
    profiles = player_data.build_profiles(data, min_minutes=0, years=None)
    out = similarity.vectors(data, refs, profiles, keep)     # keep: gold rows (gender, player_id, year, group)
"""
import pickle

import numpy as np
import pandas as pd

from player_archetypes import dimensions, player_data

REFS_PATH = player_data.RESULTS_DIR / "archetype_refs.pkl"
KEYS = ["gender", "player_id", "year", "group"]
DIMENSIONS = dimensions.ALL_DIMENSIONS
PAIRS = 20000          # random pairs of fit rows for d99
SEED = 0


def load_refs(path=REFS_PATH):
    """The fitted references. The pickle is this repo's own local cache, written by
    gold_stats/notebooks/03_archetypes.ipynb (it holds fitted sklearn models); never point this at a file
    from anywhere else."""
    with open(path, "rb") as f:
        return pickle.load(f)


def scaled(X, ref):
    """The reference's weighted z-scores of raw features X (same as assign.assign)."""
    X = X[ref["columns"]]
    return ((X - ref["mean"]) / ref["sd"] * ref["weights"]).to_numpy(dtype=float)


def d99(ref, pairs=PAIRS, seed=SEED):
    """99th percentile of the distance between random pairs of the reference's fit rows."""
    Z = scaled(ref["X"], ref)
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(Z), pairs), rng.integers(0, len(Z), pairs)
    keep = i != j
    d = np.linalg.norm(Z[i[keep]] - Z[j[keep]], axis=1)
    return float(np.quantile(d, 0.99))


def vectors(data, refs, profiles, keep):
    """{(gender, group): {"keys": [...], "<dimension>": 2-d array, "d99": {dimension: float}}} for the profile
    rows that are in keep (a DataFrame with KEYS). Rows of keep with no events in their group are skipped."""
    definitions, locations = data["cluster_definitions"], data["cluster_locations"]
    all_rows = profiles["rows"]
    out = {}
    for (g, grp), want in keep.groupby(["gender", "group"]):
        if (g, grp, "offense") not in refs:          # goalkeepers: no archetypes
            continue
        rows = all_rows[(all_rows["gender"] == g) & (all_rows["group"] == grp)]
        rows = rows.merge(want[KEYS].drop_duplicates(), on=KEYS).reset_index(drop=True)
        if rows.empty:
            continue
        part = {"keys": [f"{int(p)}_{int(y)}" for p, y in zip(rows["player_id"], rows["year"])], "d99": {}}
        for d in DIMENSIONS:
            ref = refs[(g, grp, d)]
            _, X, _, _ = dimensions.build_matrix(profiles, definitions, locations, g, grp, d, rows, ref["fills"])
            part[d] = scaled(X, ref)
            part["d99"][d] = d99(ref)
        out[(g, grp)] = part
    return out


def similarity(Z, i, d99_value):
    """Similarity (0-100) of every row of Z to row i, for one dimension (the app does the same in TypeScript)."""
    d = np.linalg.norm(Z - Z[i], axis=1)
    return 100 * np.clip(1 - d / d99_value, 0, None)


def to_json(part, decimals=3):
    """JSON-ready dict of one gender x group."""
    return {"keys": part["keys"], "d99": {d: round(v, 4) for d, v in part["d99"].items()},
            **{d: np.round(part[d], decimals).tolist() for d in DIMENSIONS}}
