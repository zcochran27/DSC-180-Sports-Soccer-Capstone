"""K-means tools shared by the offense / defense / passing archetypes (dimensions.py).

K sweep (sweep_k), per K:
    inertia                                         -> elbow
    silhouette, calinski_harabasz, davies_bouldin   (silhouette on at most SCORE_N rows)
    stability     mean adjusted Rand index (ARI) between two models fit on different random 80% subsamples,
                  both predicting every row (1 = the same archetypes come back every time)
    min_share     smallest archetype's share of rows
K is picked by hand (dimensions.CHOSEN_DIM_K); otherwise the suggestion (elbow + stability >= 0.8) is used.
Hard cap: at most MAX_K = 8 archetypes per position group.

    table = archetypes.sweep_k(Z)
    model, labels, soft = archetypes.fit_labels(Z, k)
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits

from event_clustering import k_selection
from player_archetypes import player_data

SEED = 0
MAX_K = 8
KS = range(2, MAX_K + 1)
N_STABILITY = 3
STABILITY_FRAC = 0.8
SCORE_N = 5000
SWEEP_DIR = player_data.RESULTS_DIR / "sweeps"


# ---------- fitting ----------

def fit(X, k, seed=SEED):
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)


def relabel_by_size(labels):
    """Archetype numbers sorted by size (0 = biggest). Returns (new labels, old -> new map)."""
    values, counts = np.unique(labels, return_counts=True)
    order = values[np.argsort(-counts, kind="stable")]
    mapping = {int(old): new for new, old in enumerate(order)}
    return np.array([mapping[int(v)] for v in labels]), mapping


def membership_temp(model, X):
    """Mean squared distance to the own centre (the softmax temperature of memberships)."""
    d2 = model.transform(X) ** 2
    return max(float(np.mean(d2.min(axis=1))), 1e-9)


def memberships(model, X, temp=None):
    """Soft memberships (rows x K): softmax of minus the squared distance to each centre, divided by the mean
    squared distance to the own centre (temp; pass the fit rows' value when scoring new rows)."""
    d2 = model.transform(X) ** 2
    temp = membership_temp(model, X) if temp is None else temp
    w = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / temp)
    return w / w.sum(axis=1, keepdims=True)


def merge_map(k, merge):
    """Final id per fitted id (0..k-1) after merging: merge = {fitted id: fitted id it joins}. Ids are counted
    again from 0 in fitted order (the fitted ids are sorted by size, so the merged one keeps the smaller id)."""
    target = [merge.get(a, a) for a in range(k)]
    kept = sorted(set(target))
    return np.array([kept.index(t) for t in target])


def apply_merge(labels, soft, final):
    """Labels and soft memberships with merged archetypes: final = merge_map(...). A merged archetype's
    membership is the sum of its parts."""
    out = np.zeros((soft.shape[0], int(final.max()) + 1))
    for a, f in enumerate(final):
        out[:, f] += soft[:, a]
    return final[np.asarray(labels)], out


def fit_labels(X, k, seed=SEED):
    """Fit and return (model, labels sorted by size, soft memberships in the same order)."""
    model = fit(X, k, seed)
    labels, mapping = relabel_by_size(model.labels_)
    soft = memberships(model, X)
    order = [old for old, _ in sorted(mapping.items(), key=lambda kv: kv[1])]
    order += [c for c in range(soft.shape[1]) if c not in mapping]
    return model, labels, soft[:, order]


# ---------- K sweep ----------

def _scores(X, labels, seed):
    if len(np.unique(labels)) < 2:
        return {"silhouette": np.nan, "calinski_harabasz": np.nan, "davies_bouldin": np.nan}
    rows = np.random.default_rng(seed).permutation(len(X))[:SCORE_N]
    return {"silhouette": float(silhouette_score(X[rows], labels[rows])),
            "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
            "davies_bouldin": float(davies_bouldin_score(X, labels))}


def sweep_k(X, ks=KS, seed=SEED):
    """One row per K with the scores in the module docstring."""
    rows = []
    rng = np.random.default_rng(seed)
    n_sub = int(STABILITY_FRAC * len(X))
    for k in ks:
        model = fit(X, k, seed)
        labels = model.labels_
        row = {"k": k, "inertia": float(model.inertia_) / len(X)}
        row.update(_scores(X, labels, seed))
        row["min_share"] = float(np.bincount(labels, minlength=k).min() / len(X))
        aris = []
        for rep in range(N_STABILITY):
            a, b = rng.permutation(len(X))[:n_sub], rng.permutation(len(X))[:n_sub]
            ma, mb = fit(X[a], k, seed + rep + 1), fit(X[b], k, seed + rep + 51)
            aris.append(adjusted_rand_score(ma.predict(X), mb.predict(X)))
        row["stability"] = float(np.mean(aris))
        row["stability_sd"] = float(np.std(aris))
        rows.append(row)
    return pd.DataFrame(rows)


def suggest_k(table, min_stability=0.8):
    """Smallest K at or past the inertia elbow with stability >= min_stability, else the most stable."""
    return k_selection.suggest_k(table, min_stability)


def _sweep_task(Z, ks, info):
    with threadpool_limits(1):              # one thread per job; the jobs themselves run in parallel
        return sweep_k(Z, ks).assign(**info)


def sweep_path(name):
    return SWEEP_DIR / f"{name}.csv"


def load_sweep(name):
    path = sweep_path(name)
    return pd.read_csv(path) if path.exists() else None


def _save_sweeps(names, results):
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in dict.fromkeys(names):
        table = pd.concat([r for n, r in zip(names, results) if n == name], ignore_index=True)
        table.to_csv(sweep_path(name), index=False)
        out[name] = table
    return out


def chosen_k(table, key, gender, group, chosen):
    """Hand-picked K from the dict `chosen`, else the suggestion from this gender x group's sweep rows."""
    if key in chosen:
        if chosen[key] > MAX_K:
            raise ValueError(f"{key}: K = {chosen[key]} is above the cap of {MAX_K} archetypes")
        return chosen[key]
    part = table[(table["gender"] == gender) & (table["group"] == group)]
    return suggest_k(part.reset_index(drop=True))


def suggestion_table(tables):
    """Suggested K per sweep name x gender x group, side by side."""
    rows = []
    for name, table in tables.items():
        for (gender, group), part in table.groupby(["gender", "group"]):
            rows.append({"sweep": name, "gender": gender, "group": group,
                         "suggested_k": suggest_k(part.reset_index(drop=True))})
    return pd.DataFrame(rows).pivot_table(index=["group", "gender"], columns="sweep",
                                          values="suggested_k").astype(int)


# ---------- describing ----------

def example_players(rows, soft, labels, n=5):
    """The n most confident rows of every archetype: name, year, minutes, confidence."""
    out = rows[["name", "player_id", "year", "minutes"]].assign(archetype=labels, confidence=soft.max(axis=1))
    out = out.sort_values(["archetype", "confidence"], ascending=[True, False])
    out["minutes"] = out["minutes"].round()
    return out.groupby("archetype").head(n).reset_index(drop=True)
