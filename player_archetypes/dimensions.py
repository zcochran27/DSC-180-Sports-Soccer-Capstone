"""Player archetypes: three separate labels per player - offensive, defensive and passing.

    offense   offensive duels + shots + aerial duels in the OPPOSITION box
    defense   defensive duels + all other aerial duels
    passing   pass volume per 90 + pass cluster shares (12 zone x shape clusters), z-scored
Each player-season-group row gets three labels; there is no combined archetype.

Offense / defense features:
    volume columns   per 90 of each event type in the dimension; aerials split into
                     aerial_off = aerial duels in the group's opposition-box cluster per 90, aerial_def = the rest
    cluster shares   off_duel + shot shares (offense), def_duel + non-box aerial shares (defense, renormalized
                     to the non-box clusters). Rows with < MIN_TYPE_EVENTS events of a type get the group mean.
                     Opposition-box aerials are one cluster, so they have only a volume column.
Weighting: every column z-scored within gender x group, then multiplied by sqrt(its target share of the
variance). Volume columns carry 1/5, cluster shares 4/5. Inside each part every event type gets its position
weight (features.POSITION_WEIGHTS) rescaled to sum to 1 over the types in that part (aerial_off and aerial_def
both use the aerial weight). The shot and aerial cluster-share blocks get SHOT_AERIAL_FACTOR = 1/4 of their
weight before rescaling (otherwise their 2-5 columns decided the archetypes and the 16 duel
zones barely mattered), so the duel zones get the rest.
K: sweep K = 2..8 (archetypes.sweep_k), suggestion = elbow + stability >= 0.8, hand-picked K in CHOSEN_DIM_K.
Archetypes listed in MERGE_DIM are combined after the fit (fit["k"] is the count after merging, fit_k before).
Sweeps are saved to results/sweeps/<dimension>.csv.

    tables = dimensions.run_sweeps(profiles, definitions, locations)
    fit = dimensions.fit_dimension(profiles, definitions, locations, "female", "Center Backs", "defense")
    fits, labels = dimensions.fit_all(profiles, definitions, locations, "female", "Center Backs")
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from player_archetypes import archetypes, features, player_data

DIMENSIONS = ["offense", "defense"]          # built here from duel / shot / aerial features
ALL_DIMENSIONS = DIMENSIONS + ["passing"]
VOLUME_SHARE = 1 / 5
SHOT_AERIAL_FACTOR = 1 / 4                   # factor on the shot / aerial cluster-share weight
# (dimension, group) -> K for both genders, or (dimension, group, gender) -> K for one gender (checked first).
# Not listed = use the suggestion. K is lowered where the suggestion left tiny (1-4%) archetypes.
CHOSEN_DIM_K = {
    ("offense", "Outside Backs"): 3,               # was women 4 (1% leftover), men 7 (three 2% leftovers)
    ("defense", "Center Forwards", "female"): 3,   # was 7 (two 4% leftovers); K 4 is unstable (0.50)
}
# Archetypes merged by hand after the fit (same keys as CHOSEN_DIM_K): {fitted id: fitted id it joins}, using the
# size-sorted ids at the chosen K. Ids are then counted again from 0. A refit at a lower K does not give the same
# split (men's CF defense K 3 vs this merge: ARI 0.65), so the fitted archetypes are combined instead.
MERGE_DIM = {
    ("defense", "Center Forwards", "male"): {2: 0},   # two low-volume archetypes (central / strong-side flank)
    ("defense", "Outside Backs", "male"): {3: 0},     # weak-side high pressing (4%) into strong-side high pressing
}
# Event types in each dimension: (volume columns, cluster-share blocks)
PARTS = {"offense": (["offensive_duel", "shot", "aerial_off"], ["offensive_duel", "shot"]),
         "defense": (["defensive_duel", "aerial_def"], ["defensive_duel", "aerial_def"])}
VOLUME_COLUMN = {"offensive_duel": "volume:off_duel", "defensive_duel": "volume:def_duel", "shot": "volume:shot",
                 "aerial_off": "volume:aerial_off", "aerial_def": "volume:aerial_def"}


def box_aerial_cluster(definitions, locations, group):
    """Cluster number of the group's aerial cluster in the opposition box (largest mean x, both genders)."""
    d = definitions[(definitions["position_group"] == group) & (definitions["event_type"] == "aerial_duel")]
    x = locations[locations["cluster_id"].isin(d["cluster_id"])].groupby("cluster_id")["x"].mean()
    return int(d.set_index("cluster_id").loc[x.idxmax(), "cluster_number"])


def type_weight(group, event_type):
    w = features.POSITION_WEIGHTS[group]
    return w["aerial_duel"] if event_type.startswith("aerial") else w[event_type]


def column_shares(blocks, group, dimension):
    """Target variance share per column: volume 1/5 split by rescaled position weight, clusters 4/5 likewise
    (with SHOT_AERIAL_FACTOR on the shot / aerial cluster blocks before rescaling)."""
    volume_types, cluster_types = PARTS[dimension]
    out = {}
    wv = {t: type_weight(group, t) for t in volume_types}
    for t in volume_types:
        out[VOLUME_COLUMN[t]] = VOLUME_SHARE * wv[t] / sum(wv.values())
    wc = {t: type_weight(group, t) * (1.0 if t.endswith("duel") else SHOT_AERIAL_FACTOR) for t in cluster_types}
    for t in cluster_types:
        cols = blocks[t]
        out.update({c: (1 - VOLUME_SHARE) * wc[t] / sum(wc.values()) / len(cols) for c in cols})
    return out


def nonbox_aerials(rows, profiles, definitions, locations, group):
    """Non-box aerial cluster shares (renormalized) and the mask of rows with < MIN_TYPE_EVENTS of them."""
    box = features.cluster_column("aerial_duel", box_aerial_cluster(definitions, locations, group))
    raw, _ = features.share_block(rows, profiles["counts"], definitions, group, "aerial_duel", min_events=0)
    nonbox = [c for c in raw.columns if c != box]
    n_nonbox = raw[nonbox].sum(axis=1).to_numpy() * rows["n_aerial_duel"].to_numpy()
    share = raw[nonbox].div(raw[nonbox].sum(axis=1).replace(0, np.nan), axis=0)
    return share, n_nonbox < features.MIN_TYPE_EVENTS


def feature_table(profiles, definitions, locations, gender, group, dimension, rows=None, fills=None):
    """Raw features of one dimension: (X, blocks, rows). Columns: volume:* then the cluster-share blocks.
    rows / fills: see features.feature_table; fills may also hold 'aerial_def' (the fit rows' mean non-box
    aerial shares, for few-event rows). Defaults = the behaviour used for fitting."""
    X, blocks, rows, _ = features.feature_table(profiles, definitions, gender, group, rows, fills)
    box = features.cluster_column("aerial_duel", box_aerial_cluster(definitions, locations, group))
    raw, _ = features.share_block(rows, profiles["counts"], definitions, group, "aerial_duel", min_events=0)
    aerial_90 = X["volume:aerial"].to_numpy()
    parts, out_blocks = {}, {}
    if dimension == "offense":
        parts["volume:off_duel"] = X["volume:off_duel"]
        parts["volume:shot"] = X["volume:shot"]
        parts["volume:aerial_off"] = aerial_90 * raw[box].to_numpy()
        out = pd.DataFrame(parts)
        out_blocks["volume"] = list(out.columns)
        for t in ["offensive_duel", "shot"]:
            out = pd.concat([out, X[blocks[t]]], axis=1)
            out_blocks[t] = list(blocks[t])
    elif dimension == "defense":
        parts["volume:def_duel"] = X["volume:def_duel"]
        parts["volume:aerial_def"] = aerial_90 * (1 - raw[box].to_numpy())
        out = pd.DataFrame(parts)
        out_blocks["volume"] = list(out.columns)
        out = pd.concat([out, X[blocks["defensive_duel"]]], axis=1)
        out_blocks["defensive_duel"] = list(blocks["defensive_duel"])
        nonbox = [c for c in blocks["aerial_duel"] if c != box]
        share, few = nonbox_aerials(rows, profiles, definitions, locations, group)
        if fills is not None and "aerial_def" in fills:
            share.loc[few] = np.asarray(fills["aerial_def"], dtype=float)
        elif (~few).any():
            share.loc[few] = share.loc[~few].mean().to_numpy()
        share = share.fillna(1 / len(nonbox))
        out = pd.concat([out, share.reset_index(drop=True)], axis=1)
        out_blocks["aerial_def"] = nonbox
    else:
        raise ValueError(f"dimension must be one of {DIMENSIONS}")
    return out, out_blocks, rows


def build_matrix(profiles, definitions, locations, gender, group, dimension, rows=None, fills=None):
    """Z (numpy, z-scored and weighted), X (raw), blocks, rows. rows / fills: see feature_table."""
    if dimension == "passing":
        return features.event_type_matrix(profiles, definitions, gender, group, "pass", rows, fills)
    X, blocks, rows = feature_table(profiles, definitions, locations, gender, group, dimension, rows, fills)
    Z = features.standardize(X)
    for col, share in column_shares(blocks, group, dimension).items():
        Z[col] = Z[col] * np.sqrt(share)
    return Z.to_numpy(), X, blocks, rows


def run_sweeps(profiles, definitions, locations, dimensions=tuple(ALL_DIMENSIONS), ks=archetypes.KS, n_jobs=-1):
    """K sweeps for every dimension x gender x group -> results/sweeps/<dimension>.csv."""
    jobs, names = [], []
    for dimension in dimensions:
        for gender in player_data.GENDERS:
            for group in player_data.GROUPS:
                Z, _, _, _ = build_matrix(profiles, definitions, locations, gender, group, dimension)
                jobs.append(delayed(archetypes._sweep_task)(Z, ks, {"gender": gender, "group": group}))
                names.append(dimension)
    return archetypes._save_sweeps(names, Parallel(n_jobs=n_jobs)(jobs))


def fit_dimension(profiles, definitions, locations, gender, group, dimension):
    """One dimension's archetypes at the chosen / suggested K.
    Returns dict with rows (+ archetype, confidence), Z, X, blocks, model, soft, k."""
    Z, X, blocks, rows = build_matrix(profiles, definitions, locations, gender, group, dimension)
    key = (dimension, group, gender)
    key = key if key in CHOSEN_DIM_K else key[:2]
    k = archetypes.chosen_k(archetypes.load_sweep(dimension), key, gender, group, CHOSEN_DIM_K)
    model, labels, soft = archetypes.fit_labels(Z, k)
    merge = MERGE_DIM.get((dimension, group, gender), MERGE_DIM.get((dimension, group), {}))
    final = archetypes.merge_map(k, merge)
    labels, soft = archetypes.apply_merge(labels, soft, final)
    rows = rows.assign(archetype=labels, confidence=soft.max(axis=1))
    return {"rows": rows, "Z": Z, "X": X, "blocks": blocks, "model": model, "soft": soft,
            "k": soft.shape[1], "fit_k": k, "final": final}


def fit_all(profiles, definitions, locations, gender, group):
    """Offense, defense and passing archetypes of one gender x group.
    Returns (fits {dimension: fit}, labels DataFrame with one column per dimension, same row order)."""
    fits = {d: fit_dimension(profiles, definitions, locations, gender, group, d) for d in ALL_DIMENSIONS}
    labels = pd.DataFrame({d: fits[d]["rows"]["archetype"].to_numpy() for d in ALL_DIMENSIONS})
    return fits, labels


def describe(fit, top=4):
    """Per archetype: share of rows, mean of each volume column (and vs the group), and the cluster shares that
    differ most from the group (percentage points)."""
    X, lab = fit["X"], fit["rows"]["archetype"].to_numpy()
    vol = [c for c in X.columns if c.startswith("volume:")]
    shares = [c for c in X.columns if c not in vol]
    avg = X.mean()
    out = []
    for a in range(fit["k"]):
        m = X[lab == a].mean()
        d = (m[shares] - avg[shares]) * 100
        d = d.reindex(d.abs().sort_values(ascending=False).index)[:top]
        out.append({"archetype": a, "share": float(np.mean(lab == a)),
                    **{c.replace("volume:", "") + "/90": round(float(m[c]), 2) for c in vol},
                    **{c.replace("volume:", "") + " vs avg": f"{m[c] / avg[c] - 1:+.0%}" if avg[c] else "" for c in vol},
                    "clusters": "; ".join(f"{c} {v:+.0f}pp" for c, v in d.items())})
    return pd.DataFrame(out)
