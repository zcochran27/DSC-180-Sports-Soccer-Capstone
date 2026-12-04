"""Step 2: map low-minute seasons to a full-season profile with the ridge model, on CONTEXT-ADJUSTED data.

Same method as low_minute_player_analysis (the final "ridge": minutes-conditional z-scores, z * sqrt(250/m),
log minutes, matches, minutes per match -> weighted RidgeCV), rebuilt on the adjusted match table:
  * unit: player-season (player_id, year), main group = most minutes (audit_counts.assign_groups: seasons with an
    unmapped position or a tied top group are dropped, as before), all Fall games
  * truth: seasons with >= 900 minutes, per 90 of the adjusted totals over the whole season
  * prefixes: the first k games of a truth season while cumulative minutes <= 750 (one row per k)
  * per 90 of an event-based stem (xPass, xDuel, chance, VAEP) uses only the minutes of games where it has a value
  * applied to seasons with 150-750 minutes (user: 750+ keep their observed adjusted per 90, < 150 get no row)
Differences from the original code, all mechanical: low per-90s missing in a prefix are filled with the training
mean before the z-scores, training rows with a missing truth value are dropped, and only non-negative stems are
clipped at 0 (VAEP is signed).

    pools = build_pools(match_table, keep)               # {gender: (truth, prefixes)}
    scores = validate(pools)                              # out-of-fold nrmse by minutes bin, ridge vs raw
    estimates = apply(pools, season_p90, keep)            # final per 90 for 150-750 minute seasons
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from gold_stats import stat_list as sl
from low_minute_player_analysis import distribution_norm

# Same settings as low_minute_player_analysis.reconstruct_methods / reconstruction_eval (copied, because those
# modules import optimal-transport and torch packages that the ridge does not need)
REF_MINUTES = 250.0
RIDGE_ALPHAS = np.logspace(-2, 4, 13)
BIN_EDGES = [0, 375, 625, 750.1]
BIN_LABELS = [250, 500, 750]

TRUTH_MIN = 900
MAX_MINUTES = 750
MIN_MINUTES = 150
KEYS = ["player_id", "year"]
N_FOLDS = 5
GK_STEMS = set(sl.GK) - {"vaep_keeper"}


def layer_values(match_table, layer):
    """Per-match values of every gold stem: raw columns, or <stem>_adj where the stem is adjusted."""
    names = {s: (f"{s}_adj" if layer == "adj" and s in sl.ADJUSTED else s) for s in sl.ALL_STEMS}
    return match_table[list(names.values())].set_axis(list(names), axis=1).astype(float)


def _sums(values, minutes, groups, cumulative=False):
    """Summed values and summed exposure minutes (only games where the stem has a value)."""
    present = values.notna()
    v = values.fillna(0.0)
    m = present.mul(minutes.to_numpy(), axis=0).astype(float)
    if cumulative:
        return v.groupby(groups).cumsum(), m.groupby(groups).cumsum()
    return v.groupby(groups).sum(), m.groupby(groups).sum()


def to_p90(value_sums, minute_sums):
    return 90 * value_sums / minute_sums.where(minute_sums > 0)


def season_rows(match_table, keep):
    """Match rows of the kept player-seasons, in date order, with the season's gender and main group."""
    rows = match_table.merge(keep[KEYS + ["gender", "group"]].rename(columns={"gender": "player_gender"}),
                             on=KEYS, how="inner")
    return rows.sort_values(KEYS + ["date_utc", "match_id"]).reset_index(drop=True)


def season_p90(rows, layer):
    """Whole-season per 90 of every stem for one layer ('raw' or 'adj'), one row per player-season."""
    values = layer_values(rows, layer)
    keys = [rows[k] for k in KEYS]
    v, m = _sums(values, rows["minutes"], keys)
    return to_p90(v, m)


def build_pools(match_table, keep):
    """{gender: pool}: every prefix (<= 750 min) of every 900+ minute season with its truth, bin and weight."""
    rows = season_rows(match_table, keep)
    values = layer_values(rows, "adj")
    keys = [rows[k] for k in KEYS]
    season_minutes = rows.groupby(KEYS)["minutes"].transform("sum")
    truth_rows = season_minutes >= TRUTH_MIN

    v, m = _sums(values[truth_rows], rows.loc[truth_rows, "minutes"], [k[truth_rows] for k in keys])
    truth = to_p90(v, m).add_prefix("full_")
    full = rows[truth_rows].groupby(KEYS).agg(full_minutes=("minutes", "sum"), full_matches=("minutes", "size"))
    truth = truth.join(full).reset_index()

    part = rows[truth_rows].reset_index(drop=True)
    pv, pm = _sums(values[truth_rows].reset_index(drop=True), part["minutes"], [part[k] for k in KEYS],
                   cumulative=True)
    cum_minutes = part.groupby(KEYS)["minutes"].cumsum()
    low = to_p90(pv, pm).add_prefix("low_")
    prefixes = pd.concat([part[KEYS + ["player_gender", "group"]],
                          part.groupby(KEYS).cumcount().add(1).rename("n_matches"),
                          cum_minutes.rename("actual_minutes"), low], axis=1)
    prefixes = prefixes[prefixes["actual_minutes"] <= MAX_MINUTES]

    pool = prefixes.merge(truth, on=KEYS)
    pool["bin"] = pd.cut(pool["actual_minutes"], BIN_EDGES, right=False, labels=BIN_LABELS).astype(float)
    pool = pool.dropna(subset=["bin"]).copy()
    pool["bin"] = pool["bin"].astype(int)
    pool["weight"] = 1.0 / pool.groupby(KEYS + ["bin"])["actual_minutes"].transform("size")
    return {g: p.reset_index(drop=True) for g, p in pool.groupby("player_gender")}


def group_stems(pool, group):
    """Stems used for one group: GK-only stats for goalkeepers only, and no stem that never varies."""
    stems = [s for s in sl.ALL_STEMS if group == "GK" or s not in GK_STEMS]
    return [s for s in stems if pool[f"full_{s}"].std() > 0]


# ---------------------------------------------------------------- the ridge model

def get_low(df, stems):
    return df[[f"low_{s}" for s in stems]].set_axis(stems, axis=1)


def get_full(df, stems):
    return df[[f"full_{s}" for s in stems]].set_axis(stems, axis=1)


def _low(df, stems, means):
    return get_low(df, stems).fillna(means)


def _features(low, df, norm):
    minutes = df["actual_minutes"].to_numpy()
    z = distribution_norm.minutes_z(norm, low.to_numpy(), minutes)
    s = np.sqrt(REF_MINUTES / minutes)[:, None]
    matches = df["n_matches"].to_numpy()
    return np.hstack([z, z * s, np.log(minutes)[:, None], matches[:, None], (minutes / matches)[:, None]])


def fit(T, stems):
    """Fit the ridge on training prefixes T (rows with a missing truth are dropped)."""
    T = T.dropna(subset=[f"full_{s}" for s in stems])
    means = get_low(T, stems).mean()
    low = _low(T, stems, means)
    norm = distribution_norm.fit_minutes_norm(low, T["actual_minutes"])
    features = _features(low, T, norm)
    scaler = StandardScaler().fit(features)
    model = RidgeCV(alphas=RIDGE_ALPHAS, alpha_per_target=True)
    model.fit(scaler.transform(features), get_full(T, stems).to_numpy(), sample_weight=T["weight"].to_numpy())
    return {"stems": stems, "means": means, "norm": norm, "scaler": scaler, "model": model}


def predict(fitted, E):
    """Estimated full-season per 90 for rows E (low_<stem>, actual_minutes, n_matches)."""
    stems = fitted["stems"]
    features = _features(_low(E, stems, fitted["means"]), E, fitted["norm"])
    out = pd.DataFrame(fitted["model"].predict(fitted["scaler"].transform(features)), index=E.index, columns=stems)
    clip = [s for s in stems if s not in sl.SIGNED]
    out[clip] = out[clip].clip(lower=0)
    return out


def score_volumes(truth, estimates, w, stems, info):
    """Weighted RMSE, nrmse = RMSE / weighted SD of the truth (as reconstruction_eval.score_volumes)."""
    t = truth.to_numpy()
    mean = (t * w[:, None]).sum(axis=0) / w.sum()
    sd = np.sqrt((((t - mean) ** 2) * w[:, None]).sum(axis=0) / w.sum())
    rows = []
    for method, e in estimates.items():
        rmse = np.sqrt((((e.to_numpy() - t) ** 2) * w[:, None]).sum(axis=0) / w.sum())
        rows += [dict(info, method=method, stat=s, rmse=rmse[i], nrmse=rmse[i] / sd[i] if sd[i] > 0 else np.nan)
                 for i, s in enumerate(stems)]
    return rows


def validate(pools):
    """Out-of-fold (5-fold GroupKFold by player) volume scores per gender, group, minutes bin: ridge vs raw."""
    rows = []
    for gender, pool in pools.items():
        for group, gp in pool.groupby("group"):
            gp = gp.reset_index(drop=True)
            stems = group_stems(gp, group)
            gp = gp.dropna(subset=[f"full_{s}" for s in stems]).reset_index(drop=True)
            est = {m: pd.DataFrame(np.nan, index=gp.index, columns=stems) for m in ("raw", "ridge")}
            for _, test in GroupKFold(N_FOLDS).split(gp, groups=gp["player_id"]):
                is_test = gp.index.isin(test)
                T, E = gp[~is_test], gp[is_test]
                fitted = fit(T, stems)
                est["ridge"].loc[E.index] = predict(fitted, E).to_numpy()
                est["raw"].loc[E.index] = _low(E, stems, fitted["means"]).to_numpy()
            truth = get_full(gp, stems)
            for b in BIN_LABELS:
                in_bin = (gp["bin"] == b).to_numpy()
                w = gp["weight"].to_numpy()[in_bin]
                info = dict(gender=gender, group=group, checkpoint=b, n=int(in_bin.sum()),
                            n_seasons=int(round(w.sum())))
                rows += score_volumes(truth[in_bin], {m: e[in_bin] for m, e in est.items()}, w, stems, info)
            print(f"validated {gender} {group}", flush=True)
    return pd.DataFrame(rows)


def apply(pools, rows, keep):
    """Final per 90 (adjusted layer) for every kept season with MIN_MINUTES <= minutes <= MAX_MINUTES.
    Ridge fitted per gender x group on that group's whole pool. Index = (player_id, year)."""
    p90 = season_p90(rows, "adj")
    info = rows.groupby(KEYS).agg(actual_minutes=("minutes", "sum"), n_matches=("minutes", "size"))
    targets = keep[keep["minutes"].between(MIN_MINUTES, MAX_MINUTES)].set_index(KEYS)
    out = []
    for (gender, group), seasons in targets.groupby(["gender", "group"]):
        pool = pools[gender][pools[gender]["group"] == group]
        stems = group_stems(pool, group)
        fitted = fit(pool, stems)
        E = info.loc[seasons.index].join(p90.loc[seasons.index, stems].add_prefix("low_"))
        out.append(predict(fitted, E))
    return pd.concat(out)
