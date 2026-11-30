"""Turn events into the numbers the clustering sees.

Shots and duels: start location (x, y).
Passes: start x, start y, pass length, direction as (sin, cos) of the angle (an angle is circular: -179 and 180
are neighbours), and is_high (1 = high or blocked, 0 = ground or low).

Every column is z-scored inside the table it is given (one gender x position group). Then each BLOCK is multiplied
by its weight, so you can make e.g. direction count more or less than location:
    location  (x, y)            each column has sd = weight
    length                      sd = weight
    direction (sin, cos)        the PAIR together has total variance = weight**2 (so it counts like one column)
    height    is_high           sd = weight

    X, info = features.build_features(df, "pass", weights={"direction": 1.5})
    X_new, _ = features.build_features(other_df, "pass", scale=info)   # same scaling as the first table
"""
import numpy as np

DEFAULT_WEIGHTS = {"location": 1.0, "length": 1.0, "direction": 1.0, "height": 1.0}


def _z(values, mean=None, sd=None):
    """z-score; with mean / sd given (from an earlier table) those are used instead of this table's own."""
    values = np.asarray(values, dtype=float)
    mean = values.mean() if mean is None else mean
    sd = values.std() if sd is None else sd
    return (values - mean) / (sd if sd > 0 else 1.0), mean, sd


def build_features(df, event_type, weights=None, scale=None):
    """Returns (X as float32 array, info dict with the column names, means, sds and weights).
    scale = the info of an earlier call: reuse its means, sds and weights (e.g. to label new events with a model
    fit on a sample), instead of scaling inside this table."""
    if scale is not None:
        w, old_means, old_sds = scale["weights"], scale["means"], scale["sds"]
    else:
        w, old_means, old_sds = dict(DEFAULT_WEIGHTS, **(weights or {})), {}, {}
    columns, names, means, sds = [], [], {}, {}

    def z(col, values):
        out, means[col], sds[col] = _z(values, old_means.get(col), old_sds.get(col))
        return out

    for col in ["x", "y"]:
        zc = z(col, df[col])
        columns.append(zc * w["location"]); names.append(col)

    if event_type == "pass":
        columns.append(z("pass_length", df["pass_length"]) * w["length"]); names.append("pass_length")

        radians = np.deg2rad(df["pass_angle"].to_numpy(dtype=float))
        sin, cos = np.sin(radians), np.cos(radians)
        means["angle_sin"] = old_means.get("angle_sin", sin.mean())
        means["angle_cos"] = old_means.get("angle_cos", cos.mean())
        sin, cos = sin - means["angle_sin"], cos - means["angle_cos"]
        pair_sd = old_sds.get("direction_pair", np.sqrt(sin.var() + cos.var()))
        pair_sd = pair_sd if pair_sd > 0 else 1.0
        columns += [sin / pair_sd * w["direction"], cos / pair_sd * w["direction"]]
        names += ["angle_sin", "angle_cos"]
        sds["direction_pair"] = pair_sd

        columns.append(z("is_high", df["is_high"]) * w["height"]); names.append("is_high")

    X = np.column_stack(columns).astype(np.float32)
    return X, {"names": names, "means": means, "sds": sds, "weights": w}
