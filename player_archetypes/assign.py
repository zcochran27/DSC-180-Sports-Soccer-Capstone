"""Archetype labels for every player-season-group row, for the gold table.

The archetypes are FIT exactly as in dimensions.py: rows with >= MIN_MINUTES in the group, seasons FIT_YEARS
(2021-2025). Every other row is LABELLED with those fitted models, never refit:
    low_minutes   rows with < MIN_MINUTES in the group (any season)
    2026          rows of seasons after FIT_YEARS (their events were added to wyscout.event_clusters)
A labelled row gets the nearest fitted centre. Its features are built the same way, but with the FIT rows'
numbers: few-event rows get the fit rows' mean cluster shares, and the z-scores use the fit rows' mean / sd
(plus the same column weights). The confidence is the soft membership at the fit's temperature.

    refs = assign.fit_references(data)                        # one reference per gender x group x dimension
    labels, check = assign.label_table(data, refs)            # check: fit rows give exactly the fitted labels
"""
import numpy as np
import pandas as pd

from player_archetypes import archetypes, dimensions, features, player_data

KEYS = ["gender", "player_id", "year", "group"]
LABELS_PATH = player_data.RESULTS_DIR / "archetype_labels.parquet"


def _fills(profiles, definitions, locations, gender, group, dimension):
    """Shares that few-event rows get, from the FIT rows."""
    X, blocks, rows, few = features.feature_table(profiles, definitions, gender, group)
    fills = features.fill_means(X, blocks, few)
    if dimension == "defense":
        share, few_nonbox = dimensions.nonbox_aerials(rows, profiles, definitions, locations, group)
        ok = ~few_nonbox
        fills["aerial_def"] = (share[ok].mean().to_numpy() if ok.any()
                               else np.full(share.shape[1], 1.0 / share.shape[1]))
    return fills


def fit_reference(profiles, definitions, locations, gender, group, dimension):
    """The fitted archetypes of one gender x group x dimension, with everything needed to label new rows."""
    fit = dimensions.fit_dimension(profiles, definitions, locations, gender, group, dimension)
    X = fit["X"]
    if dimension == "passing":
        weights = pd.Series(1.0, index=X.columns)
    else:
        shares = dimensions.column_shares(fit["blocks"], group, dimension)
        weights = pd.Series({c: np.sqrt(shares[c]) for c in X.columns})
    _, mapping = archetypes.relabel_by_size(fit["model"].labels_)
    order = [old for old, _ in sorted(mapping.items(), key=lambda kv: kv[1])]
    return {"gender": gender, "group": group, "dimension": dimension, "k": fit["k"],
            "model": fit["model"], "mapping": mapping, "order": order, "final": fit["final"],
            "columns": list(X.columns), "mean": X.mean(axis=0), "sd": X.std(axis=0, ddof=0).replace(0, 1.0),
            "weights": weights, "fills": _fills(profiles, definitions, locations, gender, group, dimension),
            "temp": archetypes.membership_temp(fit["model"], fit["Z"]),
            "fit_rows": fit["rows"][KEYS + ["minutes", "archetype", "confidence"]].copy(),
            "X": X, "blocks": fit["blocks"]}


def fit_references(data, n_jobs=1):
    """{(gender, group, dimension): reference} for every outfield gender x group and the three dimensions,
    fit on FIT_YEARS rows with >= MIN_MINUTES (same as the archetypes notebook)."""
    profiles = player_data.build_profiles(data)
    definitions, locations = data["cluster_definitions"], data["cluster_locations"]
    return {(g, grp, d): fit_reference(profiles, definitions, locations, g, grp, d)
            for g in player_data.GENDERS for grp in player_data.GROUPS for d in dimensions.ALL_DIMENSIONS}


def assign(rows, ref, profiles, definitions, locations):
    """(archetype id, confidence) for the given rows of the reference's gender x group with its fitted model.
    profiles must hold the counts of these rows (build_profiles(data, min_minutes=0, years=None))."""
    g, grp, d = ref["gender"], ref["group"], ref["dimension"]
    _, X, _, _ = dimensions.build_matrix(profiles, definitions, locations, g, grp, d, rows, ref["fills"])
    X = X[ref["columns"]]
    Z = ((X - ref["mean"]) / ref["sd"] * ref["weights"]).to_numpy()
    raw = ref["model"].predict(Z)
    labels = np.array([ref["mapping"][int(v)] for v in raw])
    soft = archetypes.memberships(ref["model"], Z, ref["temp"])[:, ref["order"]]
    labels, soft = archetypes.apply_merge(labels, soft, ref["final"])
    return labels, soft.max(axis=1)


def label_table(data, refs):
    """One row per gender, player_id, year, group with minutes > 0 in the group, every season:
    <dimension>_id, <dimension>_confidence for offense / defense / passing, low_minutes (< MIN_MINUTES in the
    group), source ('fit' / 'low_minutes' / '<year>' for seasons after FIT_YEARS).
    Returns (labels, check) where check compares the fit rows with the fitted labels (must be all equal)."""
    profiles = player_data.build_profiles(data, min_minutes=0, years=None)
    definitions, locations = data["cluster_definitions"], data["cluster_locations"]
    all_rows = profiles["rows"]
    all_rows = all_rows[all_rows["minutes"] > 0]
    parts, checks = [], []
    first, last = player_data.FIT_YEARS
    for g in player_data.GENDERS:
        for grp in player_data.GROUPS:
            rows = all_rows[(all_rows["gender"] == g) & (all_rows["group"] == grp)].reset_index(drop=True)
            out = rows[KEYS + ["minutes", "matches"]].copy()
            for d in dimensions.ALL_DIMENSIONS:
                ref = refs[(g, grp, d)]
                labels, conf = assign(rows, ref, profiles, definitions, locations)
                out[f"{d}_id"] = labels
                out[f"{d}_confidence"] = conf
                fit = ref["fit_rows"].merge(out[KEYS + [f"{d}_id"]], on=KEYS, how="left")
                checks.append({"gender": g, "group": grp, "dimension": d, "fit_rows": len(fit),
                               "same_label": int((fit["archetype"] == fit[f"{d}_id"]).sum())})
            out["low_minutes"] = out["minutes"] < player_data.MIN_MINUTES
            later = out["year"] > last
            out["source"] = np.where(later, out["year"].astype(str),
                                     np.where(out["low_minutes"], "low_minutes", "fit"))
            out.loc[(out["year"] < first), "source"] = out["year"].astype(str)
            parts.append(out)
    labels = pd.concat(parts, ignore_index=True)
    check = pd.DataFrame(checks)
    check["all_same"] = check["fit_rows"] == check["same_label"]
    return labels, check


def save(labels):
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(LABELS_PATH, index=False)


def load():
    return pd.read_parquet(LABELS_PATH)
