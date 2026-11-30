"""Cluster player-season-group rows into archetypes with K-means (GMM removed, user choice 2026-11-20).

K sweep (sweep_k), per K:
    inertia                                         -> elbow
    silhouette, calinski_harabasz, davies_bouldin   (silhouette on at most SCORE_N rows)
    stability     mean adjusted Rand index (ARI) between two models fit on different random 80% subsamples,
                  both predicting every row (1 = the same archetypes come back every time)
    min_share     smallest archetype's share of rows
K is picked by hand (CHOSEN_K); until then the suggestion (elbow + stability >= 0.8) is used.
Hard cap (user, 2026-11-20): at most MAX_K = 8 archetypes per position group - the sweeps of the final models only
go up to 8 and a hand-picked K above 8 is refused. (Step 1 sub-archetypes of version C also go up to 8.)

Versions
    A / B   one clustering on a feature-set tag (features.TAGS: shares / per90 x raw / bw / vw / vw33 / vw20 [x _pw])
    C       per event type sub-archetypes (CHOSEN_SUB_K), then a second K-means on the soft memberships
            (softmax of minus the squared distance to each sub-archetype centre; user kept only this one):
              C_soft      every event type's membership block counts the same
              C_soft_pw   membership columns z-scored first (user: so a block whose weights barely vary,
                          e.g. overlapping pass styles, still counts), then each block scaled so it carries
                          its position weight (column x sqrt(w / columns in block))

    table = archetypes.sweep_k(Z)
    model, labels, soft = archetypes.fit_labels(Z, k)
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_score)
from threadpoolctl import threadpool_limits

from event_clustering import k_selection
from player_archetypes import features, player_data

SEED = 0
MAX_K = 8
KS = range(2, MAX_K + 1)
SUB_KS = range(2, 9)
N_STABILITY = 3
STABILITY_FRAC = 0.8
SCORE_N = 5000
SWEEP_DIR = player_data.RESULTS_DIR / "sweeps"
C_VARIANTS = ["soft", "soft_pw"]

# Hand-picked K. Empty = use the suggestion.
CHOSEN_K = {}               # (tag, group) -> K, both genders
CHOSEN_SUB_K = {}           # (event_type, group) -> K
CHOSEN_COMBINED_K = {}      # (variant, group) -> K   (variant = soft / soft_pw)


# ---------- fitting ----------

def fit(X, k, seed=SEED):
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)


def relabel_by_size(labels):
    """Archetype numbers sorted by size (0 = biggest). Returns (new labels, old -> new map)."""
    values, counts = np.unique(labels, return_counts=True)
    order = values[np.argsort(-counts, kind="stable")]
    mapping = {int(old): new for new, old in enumerate(order)}
    return np.array([mapping[int(v)] for v in labels]), mapping


def memberships(model, X):
    """Soft memberships (rows x K): softmax of minus the squared distance to each centre, divided by the mean
    squared distance to the own centre."""
    d2 = model.transform(X) ** 2
    temp = max(float(np.mean(d2.min(axis=1))), 1e-9)
    w = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / temp)
    return w / w.sum(axis=1, keepdims=True)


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


def run_sweeps(profiles, definitions, tags=tuple(features.TAGS), ks=KS, n_jobs=-1, redo=False):
    """Versions A / B: every gender x group x tag. Saved to results/sweeps/<tag>.csv; tags already saved are
    skipped unless redo=True."""
    jobs, names = [], []
    for tag in tags:
        if not redo and sweep_path(tag).exists():
            continue
        for gender in player_data.GENDERS:
            for group in player_data.GROUPS:
                Z, _, _, _ = features.build_matrix(profiles, definitions, gender, group, tag)
                jobs.append(delayed(_sweep_task)(Z, ks, {"gender": gender, "group": group}))
                names.append(tag)
    return _save_sweeps(names, Parallel(n_jobs=n_jobs)(jobs)) if jobs else {}


def chosen_k(table, key, gender, group, chosen=None):
    """Hand-picked K (CHOSEN_K-style dict), else the suggestion from this gender x group's sweep rows."""
    chosen = CHOSEN_K if chosen is None else chosen
    if key in chosen:
        if chosen is not CHOSEN_SUB_K and chosen[key] > MAX_K:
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


# ---------- versions A / B ----------

def fit_version(profiles, definitions, gender, group, tag, k):
    """One archetype model. Returns dict with rows (+ archetype, confidence), Z, X, blocks, model, soft."""
    Z, X, blocks, rows = features.build_matrix(profiles, definitions, gender, group, tag)
    model, labels, soft = fit_labels(Z, k)
    rows = rows.assign(archetype=labels, confidence=soft.max(axis=1))
    return {"rows": rows, "Z": Z, "X": X, "blocks": blocks, "model": model, "soft": soft, "k": k, "tag": tag}


def fit_all_versions(profiles, definitions, tags=tuple(features.TAGS)):
    """Every tag x gender x group at its chosen / suggested K. Needs the saved sweeps."""
    fits = {}
    for tag in tags:
        table = load_sweep(tag)
        for gender in player_data.GENDERS:
            for group in player_data.GROUPS:
                k = chosen_k(table, (tag, group), gender, group)
                fits[(tag, gender, group)] = fit_version(profiles, definitions, gender, group, tag, k)
    return fits


# ---------- version C: per event type, then combined ----------

def run_sub_sweeps(profiles, definitions, ks=SUB_KS, n_jobs=-1):
    """Sub-archetype sweeps: every gender x group x event type -> results/sweeps/sub.csv."""
    jobs = []
    for gender in player_data.GENDERS:
        for group in player_data.GROUPS:
            for event_type in features.EVENT_TYPES:
                Z, _, _, _ = features.event_type_matrix(profiles, definitions, gender, group, event_type)
                jobs.append(delayed(_sweep_task)(Z, ks, {"gender": gender, "group": group,
                                                        "event_type": event_type}))
    results = Parallel(n_jobs=n_jobs)(jobs)
    return _save_sweeps(["sub"] * len(results), results)


def fit_sub_archetypes(profiles, definitions, gender, group, sub_table=None):
    """Sub-archetypes of every event type for one gender x group.
    Returns {event_type: {"labels", "soft", "centers", "Z", "X", "k", "model"}}."""
    sub_table = load_sweep("sub") if sub_table is None else sub_table
    out = {}
    for event_type in features.EVENT_TYPES:
        Z, X, _, _ = features.event_type_matrix(profiles, definitions, gender, group, event_type)
        part = sub_table[sub_table["event_type"] == event_type]
        k = chosen_k(part, (event_type, group), gender, group, CHOSEN_SUB_K)
        model, labels, soft = fit_labels(Z, k)
        centers = np.vstack([Z[labels == c].mean(axis=0) for c in range(k)])
        out[event_type] = {"labels": labels, "soft": soft, "centers": centers, "Z": Z, "X": X, "k": k,
                           "model": model}
    return out


def membership_matrix(sub, position_weights=None):
    """Concatenated soft sub-archetype memberships, one block per event type.
    No position_weights (C_soft): the raw memberships (each block sums to 1 per row).
    With position_weights (C_soft_pw): every column z-scored (no spread -> 0), then each block scaled so it carries
    weight w of the total variance (column x sqrt(w / columns in block))."""
    blocks = []
    for event_type in features.EVENT_TYPES:
        m = sub[event_type]["soft"]
        if position_weights is not None:
            sd = m.std(axis=0)
            m = (m - m.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
            m = m * np.sqrt(position_weights[event_type] / m.shape[1])
        blocks.append(m)
    return np.hstack(blocks)


def _membership_weights(variant, group):
    return features.POSITION_WEIGHTS[group] if variant == "soft_pw" else None


def combine_memberships(sub, k, position_weights=None):
    """Overall archetype = second K-means on the soft membership matrix. Returns (labels, soft, M)."""
    M = membership_matrix(sub, position_weights)
    _, labels, soft = fit_labels(M, k)
    return labels, soft, M


def run_combined_sweeps(profiles, definitions, variants=C_VARIANTS, ks=KS, n_jobs=-1):
    """Second-stage sweeps on the membership matrices -> results/sweeps/combined_<variant>.csv."""
    jobs, names = [], []
    for gender in player_data.GENDERS:
        for group in player_data.GROUPS:
            sub = fit_sub_archetypes(profiles, definitions, gender, group)
            for variant in variants:
                M = membership_matrix(sub, _membership_weights(variant, group))
                jobs.append(delayed(_sweep_task)(M, ks, {"gender": gender, "group": group}))
                names.append(f"combined_{variant}")
    return _save_sweeps(names, Parallel(n_jobs=n_jobs)(jobs))


def fit_version_c(profiles, definitions, gender, group, variants=C_VARIANTS):
    """C_soft and C_soft_pw for one gender x group (needs the saved sub / combined sweeps).
    Returns {"sub": sub-archetypes, "labels": {name: labels}, "soft": {name: memberships}}."""
    sub = fit_sub_archetypes(profiles, definitions, gender, group)
    out = {"sub": sub, "labels": {}, "soft": {}}
    for variant in variants:
        k = chosen_k(load_sweep(f"combined_{variant}"), (variant, group), gender, group, CHOSEN_COMBINED_K)
        labels, soft, _ = combine_memberships(sub, k, _membership_weights(variant, group))
        out["labels"][f"C_{variant}"], out["soft"][f"C_{variant}"] = labels, soft
    return out


# ---------- comparing versions ----------

def version_labels(fits, version_c, gender, group):
    """Every version's labels for one gender x group: 'per90_vw', ..., 'C_soft', 'C_soft_pw'."""
    out = {tag: fit["rows"]["archetype"].to_numpy()
           for (tag, g, grp), fit in fits.items() if g == gender and grp == group}
    out.update(version_c[(gender, group)]["labels"])
    return out


def compare_versions(labels_by_version):
    """ARI and NMI between every pair of label vectors (same rows, same order). Returns (ari, nmi) tables."""
    names = list(labels_by_version)
    ari = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    nmi = ari.copy()
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ari.loc[a, b] = ari.loc[b, a] = adjusted_rand_score(labels_by_version[a], labels_by_version[b])
            nmi.loc[a, b] = nmi.loc[b, a] = normalized_mutual_info_score(labels_by_version[a],
                                                                         labels_by_version[b])
    return ari.round(3), nmi.round(3)


def version_summary(labels_by_version):
    """K, smallest archetype share and mean ARI to the other versions, per version."""
    ari, _ = compare_versions(labels_by_version)
    rows = []
    for name, labels in labels_by_version.items():
        shares = np.bincount(labels) / len(labels)
        rows.append({"version": name, "k": len(shares), "min_share": round(float(shares.min()), 3),
                     "mean_ari_to_others": round(float(ari.loc[name].drop(name).mean()), 3)})
    return pd.DataFrame(rows)


def interpretability(Z, labels, strong=0.75, weak=0.5):
    """How easy archetypes are to describe, in a shared z-space Z (DataFrame, unweighted per-90 z-scores):
        top3_z              mean |z| of each archetype's 3 most distinctive features (higher = sharper)
        top3_concentration  share of the archetype's total |z| in those 3 (higher = described by few features)
        n_strong            features with |z| > strong per archetype
        weak_archetypes     share of archetypes whose most distinctive feature has |z| < weak
        volume_in_top3      share of the top-3 features that are volume features
    One-row dict (None when there is only one archetype)."""
    if len(np.unique(labels)) < 2:
        return None
    cz = Z.groupby(labels).mean()
    a = cz.abs().to_numpy()
    order = np.argsort(-a, axis=1)[:, :3]
    top = np.take_along_axis(a, order, axis=1)
    is_volume = np.array([c.startswith("volume:") for c in cz.columns])
    return {"k": len(cz), "top3_z": float(top.mean()),
            "top3_concentration": float((top.sum(axis=1) / a.sum(axis=1)).mean()),
            "n_strong": float((a > strong).sum(axis=1).mean()),
            "weak_archetypes": float(np.mean(top[:, 0] < weak)),
            "volume_in_top3": float(is_volume[order].mean()),
            "min_share": float(np.bincount(labels).min() / len(labels))}


def profile_table(X, labels):
    """Mean raw feature per archetype (archetype x feature), plus the archetype's share of rows."""
    out = X.groupby(labels).mean()
    out.insert(0, "share", pd.Series(labels).value_counts(normalize=True).sort_index().to_numpy())
    out.index.name = "archetype"
    return out


def centroid_z(Z, columns, labels):
    """Mean z-score per archetype x feature."""
    return pd.DataFrame(Z, columns=columns).groupby(labels).mean()


def example_players(rows, soft, labels, n=5):
    """The n most confident rows of every archetype: name, year, minutes, confidence."""
    out = rows[["name", "player_id", "year", "minutes"]].assign(archetype=labels, confidence=soft.max(axis=1))
    out = out.sort_values(["archetype", "confidence"], ascending=[True, False])
    out["minutes"] = out["minutes"].round()
    return out.groupby("archetype").head(n).reset_index(drop=True)
