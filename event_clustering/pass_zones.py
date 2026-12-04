"""Nested pass clustering: first WHERE the pass starts (zone), then WHAT the pass does inside each zone (shape).

  step 1  zones:  cluster the start location (x, y; z-scored like the other events) into 4 or 5 zones.
          K = 4 or 5 is picked per position group by stability + silhouette (the higher sum wins).
  step 2  shapes: inside each zone, cluster the passes into exactly 3 shapes on
          direction (sin, cos of the angle, weight 1) + length (weight 0.5) + height (is_high, weight 0.2).
          Shape features are z-scored ONCE per position group (not per zone), so a weight means the same thing
          in every zone.
  pass type = (zone, shape), e.g. "z2-s1"; at most 5 x 3 = 15 types per position group.
Outside backs / wingers are mirrored first (runs.SIDE_VARIANT), central groups get a mirrored copy of every pass
(runs.CENTRAL_VARIANT = 'mirror_copy'), like every other event. The pooled women + men models are fit in
shared_models.fit_passes.

    df, X_zone, X_shape = pass_zones.prepare("female", "Wingers")
    fit = pass_zones.fit_nested(X_zone, X_shape, k_zone=4)
    fit["zone"], fit["shape"]                          # labels for every row of df
"""
import numpy as np
import pandas as pd

from event_clustering import k_selection, methods, runs

ZONE_KS = [4, 5]
SHAPES_PER_ZONE = 3
SHAPE_WEIGHTS = {"direction": 1.0, "length": 0.5, "height": 0.2}
SHAPE_COLUMNS = ["pass_length", "angle_sin", "angle_cos", "is_high"]


def prepare(gender, group, sample_n="default"):
    """Passes of one gender x group (20k sample by default), mirrored for flank groups, plus the two matrices:
    X_zone = start x, y (z-scored)   X_shape = length, sin, cos, is_high (z-scored, weighted)."""
    df, X_all, info = runs.prepare(gender, group, "pass", sample_n=sample_n,
                                   weights=dict(SHAPE_WEIGHTS, location=1.0))
    names = info["names"]
    X_zone = X_all[:, [names.index("x"), names.index("y")]]
    X_shape = X_all[:, [names.index(c) for c in SHAPE_COLUMNS]]
    return df, X_zone, X_shape


def choose_zone_k(X_zone, method="kmeans"):
    """Score K = 4 and 5 for the zones; pick the one with the higher stability + silhouette."""
    table = k_selection.sweep_k(X_zone, ZONE_KS, method, **runs.SWEEP_SETTINGS[method])
    table["score"] = table["stability"] + table["silhouette"]
    return int(table.loc[table["score"].idxmax(), "k"]), table


def fit_nested(X_zone, X_shape, k_zone, method="kmeans", seed=methods.SEED):
    """Zone model + one 3-shape model per zone. Returns {"zone_model", "shape_models", "zone", "shape"}."""
    zone_model = methods.fit(method, X_zone, k_zone, seed)
    zone = zone_model.predict(X_zone)
    shape = np.zeros(len(X_zone), dtype=int)
    shape_models = {}
    for z in range(k_zone):
        rows = np.flatnonzero(zone == z)
        if len(rows) < SHAPES_PER_ZONE * 10:
            continue
        model = methods.fit(method, X_shape[rows], SHAPES_PER_ZONE, seed)
        shape_models[z] = model
        shape[rows] = model.predict(X_shape[rows])
    return {"zone_model": zone_model, "shape_models": shape_models, "zone": zone, "shape": shape}


def predict_nested(fit, X_zone, X_shape):
    """Zone and shape labels for new rows (e.g. every pass, after fitting on the sample)."""
    zone = fit["zone_model"].predict(X_zone)
    shape = np.zeros(len(zone), dtype=int)
    for z, model in fit["shape_models"].items():
        rows = np.flatnonzero(zone == z)
        if len(rows):
            shape[rows] = model.predict(X_shape[rows])
    return zone, shape


def describe(df, zone, shape):
    """One row per pass type: share of all passes, share of its zone, mean start / end, length, angle, % high."""
    t = df[["x", "y", "end_x", "end_y", "pass_length", "pass_angle", "is_high"]].copy()
    t["zone"], t["shape"] = zone, shape
    out = t.groupby(["zone", "shape"]).agg(
        passes=("x", "size"), x=("x", "mean"), y=("y", "mean"), end_x=("end_x", "mean"), end_y=("end_y", "mean"),
        length=("pass_length", "mean"), high=("is_high", "mean"),
        angle=("pass_angle", lambda a: np.degrees(np.arctan2(np.sin(np.radians(a)).mean(),
                                                               np.cos(np.radians(a)).mean()))))
    out["share_all"] = out["passes"] / len(t)
    out["share_of_zone"] = out["passes"] / out.groupby(level="zone")["passes"].transform("sum")
    out.index = [f"z{z}-s{s}" for z, s in out.index]
    return out.round(3)
