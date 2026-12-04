"""Estimate a player's full-season (900+ minute) per-90 volume profile from a low-minute one.

One ridge regression per gender and position group, trained on every per-game prefix (checkpoints.py) of the
training player-seasons, each with its full-season per-90 as the target. The same fitted model handles any
number of minutes up to 750.

Features (standardized), for the low-minute per-90 of every volume stat in the group:
  * z: the per-90 as a z-score against the training distribution at that many minutes (distribution_norm)
  * z * s(m), with s(m) = sqrt(REF_MINUTES / m), so the weight on the noisy value can fall as minutes grow
  * log(minutes), matches played, minutes per match
Targets: the full-season per-90 of every stat. Weighted RidgeCV with one penalty per target (RIDGE_ALPHAS);
weight = 1 / (rows of that player-season in the same minutes bin), so each season counts once per bin.
A low-minute value missing in a row is filled with the training mean; training rows with a missing target are
dropped. Estimates are clipped at 0 except for the signed stats.

    fitted = fit(T, stems)          # T: low_<stat>, full_<stat>, actual_minutes, n_matches, weight
    estimates = predict(fitted, E)  # E: low_<stat>, actual_minutes, n_matches

The baseline every score is compared with is `raw`: the low-minute per-90 as it is.
gold_stats/minutes_model.py applies this model to the context-adjusted player-seasons.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from low_minute_player_analysis import distribution_norm

REF_MINUTES = 250.0                      # s(m) = sqrt(REF_MINUTES / m)
RIDGE_ALPHAS = np.logspace(-2, 4, 13)    # ridge penalties to choose from (0.01 to 10,000)

# Stats that can legitimately be negative (differences). Every other estimate is clipped at 0.
SIGNED = {"goals_minus_xg", "xa_minus_assists", "goals_prevented", "np_goals"}


def get_low(df, stems):
    """The low-minute per-90 columns of df, renamed to the plain stat names."""
    return df[[f"low_{s}" for s in stems]].set_axis(stems, axis=1)


def get_full(df, stems):
    """The full-season (truth) per-90 columns of df, renamed to the plain stat names."""
    return df[[f"full_{s}" for s in stems]].set_axis(stems, axis=1)


def features(low, df, norm):
    """Feature matrix [z, z * s(m), log minutes, matches, minutes per match] for the low per-90 frame `low`."""
    minutes = df["actual_minutes"].to_numpy()
    z = distribution_norm.minutes_z(norm, low.to_numpy(), minutes)
    s = np.sqrt(REF_MINUTES / minutes)[:, None]
    matches = df["n_matches"].to_numpy()
    return np.hstack([z, z * s, np.log(minutes)[:, None], matches[:, None], (minutes / matches)[:, None]])


def feature_names(stems):
    """Names of the columns of features(), in order."""
    return ([f"z:{s}" for s in stems] + [f"z*s(m):{s}" for s in stems] +
            ["log_minutes", "matches", "minutes_per_match"])


def fit(T, stems, signed=SIGNED):
    """Fit the ridge on training prefixes T. Returns a dict used by predict()."""
    T = T.dropna(subset=[f"full_{s}" for s in stems])
    means = get_low(T, stems).mean()
    low = get_low(T, stems).fillna(means)
    norm = distribution_norm.fit_minutes_norm(low, T["actual_minutes"])
    X = features(low, T, norm)
    scaler = StandardScaler().fit(X)
    model = RidgeCV(alphas=RIDGE_ALPHAS, alpha_per_target=True)
    model.fit(scaler.transform(X), get_full(T, stems).to_numpy(), sample_weight=T["weight"].to_numpy())
    return {"stems": list(stems), "means": means, "norm": norm, "scaler": scaler, "model": model,
            "signed": set(signed)}


def predict(fitted, E):
    """Estimated full-season per 90 for rows E, one column per stat."""
    stems = fitted["stems"]
    low = get_low(E, stems).fillna(fitted["means"])
    X = features(low, E, fitted["norm"])
    out = pd.DataFrame(fitted["model"].predict(fitted["scaler"].transform(X)), index=E.index, columns=stems)
    clip = [s for s in stems if s not in fitted["signed"]]
    out[clip] = out[clip].clip(lower=0)
    return out


# ---------------------------------------------------------------- the two methods scored by reconstruction_eval
# Signature: method(T, E, stems, cache) -> DataFrame (index = E.index, columns = stems). T never contains a
# player being predicted; cache is shared by the calls of one fold.

def raw(T, E, stems, cache):
    """Baseline: the low-minute per-90 as it is."""
    return get_low(E, stems).copy()


def ridge(T, E, stems, cache):
    """The ridge regression above, fitted once per fold."""
    if "ridge" not in cache:
        cache["ridge"] = fit(T, stems)
    return predict(cache["ridge"], E)


METHODS = {"raw": raw, "ridge": ridge}
