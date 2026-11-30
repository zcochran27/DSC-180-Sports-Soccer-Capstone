"""One model for women AND men together, per position group (user choice 2026-11-20).

Shots and aerial duels: K-means at the hand-chosen K (runs.CHOSEN_K), one model per position group x event type.
Passes: the nested zones x 3 shapes method (pass_zones.py), one model per position group (zone K = 4 or 5 picked
by stability + silhouette on the pooled sample).
(Defensive and offensive duels use the saved duel zones instead: duel_clustering/duel_runs.py.)

Pooled sample: SAMPLE_N events per position group x event type, HALF from each gender, so women and men count
the same in the model even though there are about twice as many women's events. Side handling as everywhere
else (runs.SIDE_VARIANT for outside backs / wingers, runs.CENTRAL_VARIANT mirror copies for central groups).
Cluster numbers are sorted by size in the pooled sample (0 = biggest), so a number means the same cluster for
women and men.

    fit, df, labels = shared_models.fit_points("Wingers", "shot")    # df = pooled sample, gender column
    labels = shared_models.label_points(fit, other_df)                # same model on any events
    fit, df, zone, shape = shared_models.fit_passes("Wingers")
"""
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from event_clustering import event_data, features, methods, pass_zones, runs

POINT_TYPES = ["shot", "aerial_duel"]


def pooled_sample(group, event_type, sample_n="default"):
    """Side-handled events of both genders for one group x event type: SAMPLE_N // 2 per gender
    (sample_n=None: every event). Has a gender column; mirrored copies have is_copy = True."""
    n = runs.SAMPLE_N if sample_n == "default" else sample_n
    frames = []
    for gender in event_data.GENDERS:
        df, _, _ = runs.prepare(gender, group, event_type, sample_n=None if n is None else n // 2)
        frames.append(df.assign(gender=gender))
    return pd.concat(frames, ignore_index=True)


def _size_order(labels, k):
    """Lookup table old id -> new id, new ids sorted by cluster size (0 = biggest)."""
    counts = np.bincount(labels, minlength=k)
    lut = np.empty(k, dtype=int)
    lut[np.argsort(-counts, kind="stable")] = np.arange(k)
    return lut


def _silhouette(X, labels, n=4000):
    rows = methods.sample_rows(len(X), n, 1)
    return float(silhouette_score(X[rows], labels[rows])) if len(np.unique(labels[rows])) > 1 else np.nan


# --------------------------------------------------------------------------- shots, aerial duels

def fit_points(group, event_type, k=None):
    """K-means at the chosen K on the pooled sample. Returns (fit, pooled sample, its labels)."""
    df = pooled_sample(group, event_type)
    X, scale = features.build_features(df, event_type)
    k = k or runs.CHOSEN_K[event_type][group]
    model = methods.fit_kmeans(X, k)
    raw = model.predict(X)
    lut = _size_order(raw, k)
    fit = {"model": model, "scale": scale, "lut": lut, "k": k, "event_type": event_type,
           "silhouette": _silhouette(X, lut[raw])}
    return fit, df, lut[raw]


def label_points(fit, df):
    """Cluster of every row of df (side-handled events of this group) with a fitted shared model."""
    X, _ = features.build_features(df, fit["event_type"], scale=fit["scale"])
    return fit["lut"][fit["model"].predict(X)]


# --------------------------------------------------------------------------- passes

def _pass_matrices(df, scale=None):
    X_all, info = features.build_features(df, "pass", weights=dict(pass_zones.SHAPE_WEIGHTS, location=1.0),
                                          scale=scale)
    names = info["names"]
    X_zone = X_all[:, [names.index("x"), names.index("y")]]
    X_shape = X_all[:, [names.index(c) for c in pass_zones.SHAPE_COLUMNS]]
    return X_zone, X_shape, info


def _renumber(fit, zone, shape):
    zone = fit["zone_lut"][zone]
    table = np.array([fit["shape_luts"][z] for z in range(fit["k_zone"])])   # [new zone, old shape] -> new shape
    return zone, table[zone, shape]


def fit_passes(group):
    """Nested pass model on the pooled sample: zone K (4 or 5) by stability + silhouette, then 3 shapes per zone.
    Zones and shapes renumbered by size (zone 0 = biggest zone, shape 0 = biggest shape in its zone).
    Returns (fit, pooled sample, zone, shape)."""
    df = pooled_sample(group, "pass")
    X_zone, X_shape, scale = _pass_matrices(df)
    k_zone, zone_table = pass_zones.choose_zone_k(X_zone)
    nested = pass_zones.fit_nested(X_zone, X_shape, k_zone)
    fit = dict(nested, scale=scale, k_zone=k_zone, zone_table=zone_table)
    fit["zone_lut"] = _size_order(nested["zone"], k_zone)
    fit["shape_luts"] = {}
    for z in range(k_zone):
        in_zone = nested["zone"] == z
        fit["shape_luts"][int(fit["zone_lut"][z])] = _size_order(nested["shape"][in_zone],
                                                                 pass_zones.SHAPES_PER_ZONE)
    zone, shape = _renumber(fit, nested["zone"], nested["shape"])
    fit["zone_silhouette"] = _silhouette(X_zone, zone)
    return fit, df, zone, shape


def label_passes(fit, df):
    """(zone, shape) of every pass in df with a fitted shared pass model."""
    X_zone, X_shape, _ = _pass_matrices(df, scale=fit["scale"])
    zone, shape = pass_zones.predict_nested(fit, X_zone, X_shape)
    return _renumber(fit, zone, shape)


# --------------------------------------------------------------------------- women vs men

def gender_shares(df, labels, name="cluster"):
    """Share of each gender's REAL events (mirrored copies left out) in each cluster: rows = cluster,
    columns = gender."""
    real = ~df["is_copy"].to_numpy()
    t = pd.DataFrame({"gender": df["gender"].to_numpy()[real], name: np.asarray(labels)[real]})
    return pd.crosstab(t[name], t["gender"], normalize="columns")
