"""The clustering method: K-means only (GMM and HDBSCAN were tried and dropped, user choice 2026-11-19).

    model = methods.fit_kmeans(X, k=8)            labels = methods.predict(model, X)
    model = methods.fit("kmeans", X, k=8)         # same thing; `method` is kept so result files stay named kmeans
K-means: fast, round clusters of similar size. MiniBatchKMeans is used for big tables.
"""
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans

SEED = 0
MINIBATCH_ABOVE = 300_000       # rows; above this K-means uses MiniBatchKMeans


def fit_kmeans(X, k, seed=SEED):
    if len(X) > MINIBATCH_ABOVE:
        return MiniBatchKMeans(n_clusters=k, n_init=3, batch_size=8192, random_state=seed).fit(X)
    return KMeans(n_clusters=k, n_init=3, random_state=seed).fit(X)


def fit(method, X, k, seed=SEED):
    if method == "kmeans":
        return fit_kmeans(X, k, seed)
    raise ValueError("method must be 'kmeans' (GMM was dropped)")


def predict(model, X):
    return model.predict(X)


def sample_rows(n_rows, size, seed=SEED):
    """Row numbers of a random subsample (all rows if the table is smaller)."""
    if n_rows <= size:
        return np.arange(n_rows)
    return np.sort(np.random.default_rng(seed).choice(n_rows, size=size, replace=False))
