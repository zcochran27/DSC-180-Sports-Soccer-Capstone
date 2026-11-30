"""How many clusters? Score K-means over a range of K.

All scoring works on random subsamples (fixed seed), because the tables have up to millions of rows:
    fit_n    rows used to fit the model that the main scores come from
    score_n  rows used for silhouette / Calinski-Harabasz / Davies-Bouldin (silhouette is O(n^2))
Scores per K:
    inertia            K-means within-cluster sum of squares (per row; lower = tighter)   -> the elbow
    silhouette         -1..1, higher = better separated clusters
    calinski_harabasz  higher = better
    davies_bouldin     lower = better
    stability          mean adjusted Rand index (ARI) between two models fit on disjoint subsamples, compared
                       on a third held-out sample (1 = the same clusters come back every time)

    table = k_selection.sweep_k(X, range(2, 21), "kmeans")
    k = k_selection.suggest_k(table)     # a suggestion only; the final K is picked by looking at the plots
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)

from event_clustering import methods


def _split(n_rows, sizes, seed):
    """Disjoint random row sets of the given sizes (shrunk evenly if the table is too small)."""
    total = sum(sizes)
    if total > n_rows:
        sizes = [max(1, int(s * n_rows / total)) for s in sizes]
    order = np.random.default_rng(seed).permutation(n_rows)
    out, start = [], 0
    for s in sizes:
        out.append(order[start:start + s]); start += s
    return out


def _cluster_scores(X, labels):
    """Silhouette / CH / DB. NaN when fewer than 2 clusters were used."""
    if len(np.unique(labels)) < 2:
        return {"silhouette": np.nan, "calinski_harabasz": np.nan, "davies_bouldin": np.nan}
    return {"silhouette": float(silhouette_score(X, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
            "davies_bouldin": float(davies_bouldin_score(X, labels))}


def sweep_k(X, ks, method, fit_n=200_000, score_n=10_000, stability_n=50_000, n_stability=3, seed=0):
    """One row per K with all the scores above (method = 'kmeans')."""
    rows = []
    fit_rows = methods.sample_rows(len(X), fit_n, seed)
    score_rows = methods.sample_rows(len(X), score_n, seed + 1)
    for k in ks:
        model = methods.fit(method, X[fit_rows], k, seed)
        row = {"k": k}
        row["inertia"] = float(model.inertia_) / len(fit_rows)
        row.update(_cluster_scores(X[score_rows], model.predict(X[score_rows])))
        aris = []
        for rep in range(n_stability):
            a, b, held = _split(len(X), [stability_n, stability_n, score_n], seed + 100 + rep)
            ma = methods.fit(method, X[a], k, seed + rep)
            mb = methods.fit(method, X[b], k, seed + rep + 50)
            aris.append(adjusted_rand_score(ma.predict(X[held]), mb.predict(X[held])))
        row["stability"] = float(np.mean(aris))
        row["stability_sd"] = float(np.std(aris))
        rows.append(row)
    return pd.DataFrame(rows)


def elbow(ks, values):
    """Kneedle elbow of a decreasing curve: the K farthest below the straight line from the first to last point."""
    ks, values = np.asarray(list(ks), dtype=float), np.asarray(values, dtype=float)
    if len(ks) < 3 or np.ptp(values) == 0:
        return int(ks[0])
    xn = (ks - ks.min()) / np.ptp(ks)
    yn = (values - values.min()) / np.ptp(values)
    return int(ks[np.argmax((1 - xn) - yn)])


def suggest_k(table, min_stability=0.8):
    """Smallest K at or past the inertia elbow whose stability >= min_stability.
    If none passes, the most stable K at or past the elbow."""
    knee = elbow(table["k"], table["inertia"])
    after = table[table["k"] >= knee]
    stable = after[after["stability"] >= min_stability]
    if len(stable):
        return int(stable["k"].min())
    return int(after.loc[after["stability"].idxmax(), "k"])

