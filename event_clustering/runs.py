"""Loops over every gender x position group x event type, so the notebooks stay short.

    df, X, info = runs.prepare("female", "Wingers", "shot")          # side handling + features for one combo
    table = runs.run_k_sweeps("kmeans")                              # every combo, saved to results/k_sweeps
    table = runs.load_k_sweeps("kmeans")
    picks = runs.suggested_k_table("kmeans")                         # one suggested K per combo

Flank groups (Outside Backs, Wingers) use the side variant in SIDE_VARIANT (default 'mirror_role', change it
after side_handling.ipynb if that notebook points to 'fold').
Central groups use CENTRAL_VARIANT (default 'mirror_copy', user choice 2026-11-19): every event plus its
left-right mirror image, so their clusters are symmetric. Their sample is SAMPLE_N / 2 real events + their
copies (SAMPLE_N rows in total). Results are kept per central variant (results/k_sweeps/central_<variant>/),
so 'raw' (the earlier runs) can still be loaded by setting CENTRAL_VARIANT = "raw".

Speed: every combo is clustered on ONE random sample of SAMPLE_N events (fixed seed), and the combos run in
parallel (N_JOBS processes). With SAMPLE_N = 20_000 each notebook runs in a few minutes. SAMPLE_N = None uses
every event (slow). The sample is plenty to choose K and compare methods.
Passes are NOT in these sweeps: they are clustered with the nested zones x shapes method in pass_zones.py. Final labels for ALL events come from fitting on the sample and predicting the rest.
"""

import pandas as pd
from joblib import Parallel, delayed

from event_clustering import event_data, features, k_selection, methods, side_handling

RESULTS_DIR = event_data.RESULTS_DIR
SIDE_VARIANT = "mirror_role"          # flank groups (Outside Backs, Wingers)
CENTRAL_VARIANT = "mirror_copy"       # every other group: "mirror_copy" or "raw"
# Labelling (not fitting): side_handling.LABEL_SIDE, default "all_sided" (see label_frame).

SAMPLE_N = 20_000         # events per combo; None = all events (slow)
SAMPLE_SEED = 0
N_JOBS = -1               # parallel processes for the sweeps (-1 = every core)

POINT_KS = list(range(2, 7))      # shots and duels: at most 6 clusters (user choice)
K_RANGES = {"shot": POINT_KS, "defensive_duel": POINT_KS, "offensive_duel": POINT_KS,
            "aerial_duel": POINT_KS}
CLUSTER_EVENT_TYPES = list(K_RANGES)      # event types clustered by the K-means sweeps (no passes)

# K picked by the user (2026-11-19) after reviewing the sweeps and pitch plots; same K for women and men.
CHOSEN_K = {
    "shot": {"Outside Backs": 4, "Center Backs": 2, "Wingers": 4,
             "Center Forwards": 5, "Attacking Midfielders": 5, "Central Midfielders": 3},
    "defensive_duel": {"Outside Backs": 3, "Center Backs": 5, "Wingers": 3,
                       "Center Forwards": 4, "Attacking Midfielders": 4, "Central Midfielders": 5},
    "offensive_duel": {"Outside Backs": 3, "Center Backs": 3, "Wingers": 5,
                       "Center Forwards": 5, "Attacking Midfielders": 5, "Central Midfielders": 5},
    "aerial_duel": {"Outside Backs": 3, "Center Backs": 4, "Wingers": 3,
                    "Center Forwards": 4, "Attacking Midfielders": 4, "Central Midfielders": 4},
}

# Subsample sizes inside the (already sampled) 20k events, see k_selection.py.
SWEEP_SETTINGS = {
    "kmeans": {"fit_n": 20_000, "score_n": 4_000, "stability_n": 8_000, "n_stability": 2},
}

_cache = {}


def combos():
    """Every (gender, group, event_type) the K-means sweeps cluster (shots and duels; passes: pass_zones)."""
    return [(g, grp, et) for g in event_data.GENDERS for et in CLUSTER_EVENT_TYPES
            for grp in event_data.OUTFIELD_GROUPS]


def events(gender, event_type, years=None):
    """Cached events of one gender and type (kept in memory between calls). If the parquet cache does not exist
    yet it is built from MotherDuck first. years: None = event_data.YEARS (the seasons the models are fit on);
    other years (e.g. (2026, 2026)) are only used for labelling."""
    years = tuple(years or event_data.YEARS)
    key = (gender, event_type) if years == tuple(event_data.YEARS) else (gender, event_type, years)
    if key not in _cache:
        con = None
        if not event_data.cache_path(gender, event_type, years).exists():
            from low_minute_player_analysis import common
            print(f"no cache for {gender} {event_type} {years}: loading from MotherDuck ...", flush=True)
            con = common.connect()
        _cache[key] = event_data.load_events(con, gender, event_type, years=years)
    return _cache[key]


def doubled(group, central_variant=None):
    """True if this group's events get a mirrored copy (central group with CENTRAL_VARIANT 'mirror_copy')."""
    return (group not in side_handling.FLANK_GROUPS and
            (central_variant or CENTRAL_VARIANT) == "mirror_copy")


def prepare(gender, group, event_type, side_variant=None, weights=None, sample_n="default", central_variant=None,
            years=None):
    """Events of one combo (a random sample of SAMPLE_N of them unless sample_n=None) with side handling applied,
    plus the feature matrix. Doubled (mirror_copy) groups sample SAMPLE_N / 2 real events, then add their copies;
    df["is_copy"] marks the copies. info["n_total"] = real events in the combo before sampling."""
    if sample_n == "default":
        sample_n = SAMPLE_N
    central_variant = central_variant or CENTRAL_VARIANT
    if sample_n is not None and doubled(group, central_variant):
        sample_n = sample_n // 2
    df = event_data.subset(events(gender, event_type, years), group)
    n_total = len(df)
    if sample_n is not None and n_total > sample_n:
        df = df.iloc[methods.sample_rows(n_total, sample_n, SAMPLE_SEED)].reset_index(drop=True)
    df = side_handling.apply_side(df, side_variant or SIDE_VARIANT, central_variant)
    X, info = features.build_features(df, event_type, weights)
    info["n_total"] = n_total
    return df, X, info


def label_frame(gender, group, event_type, label_side=None, years=None):
    """Every REAL event of one combo, side-handled for LABELLING: prepare() (the same side handling as the fit,
    mirror copies removed) + side_handling.label_side (LABEL_SIDE, default 'all_sided': right-sided central
    positions mirrored too). The fitted models are not affected - only which events go to which cluster.
    years: None = the fitting seasons; e.g. (2026, 2026) labels later seasons with the same models."""
    df, _, _ = prepare(gender, group, event_type, sample_n=None, years=years)
    df = df[~df["is_copy"]].reset_index(drop=True)
    return side_handling.label_side(df, label_side)


def _sweep_one(method, combo, X, settings):
    gender, group, event_type = combo
    table = k_selection.sweep_k(X, K_RANGES[event_type], method, **settings)
    table.insert(0, "event_type", event_type); table.insert(0, "group", group); table.insert(0, "gender", gender)
    return table


def result_dir(kind):
    """results/<kind>/central_<CENTRAL_VARIANT>/ (kind = 'k_sweeps', 'pass_zones', 'final', ...)."""
    return RESULTS_DIR / kind / f"central_{CENTRAL_VARIANT}"


def _sweep_path(method):
    return result_dir("k_sweeps") / f"{method}.csv"


def run_k_sweeps(method="kmeans", only=None, n_jobs=None, **sweep_kwargs):
    """K-means K sweep for every combo, in parallel. Combos already in the
    saved file are skipped (delete results/k_sweeps/central_<variant>/<method>.csv to redo them). only = list of
    (gender, group, event_type) to limit it. sweep_kwargs override SWEEP_SETTINGS."""
    path = _sweep_path(method)
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    finished = set(map(tuple, done[["gender", "group", "event_type"]].values)) if len(done) else set()
    todo = []
    for combo in (only or combos()):
        if combo in finished:
            continue
        _, X, info = prepare(*combo)
        if len(X) < 1000:
            print(f"skip {combo}: only {len(X)} events")
            continue
        todo.append((combo, X, info["n_total"]))
    if not todo:
        return done
    print(f"{method}: running {len(todo)} combos in parallel ...", flush=True)
    settings = dict(SWEEP_SETTINGS[method], **sweep_kwargs)
    tables = Parallel(n_jobs=n_jobs or N_JOBS)(delayed(_sweep_one)(method, combo, X, settings)
                                               for combo, X, _ in todo)
    for table, (_, X, n_total) in zip(tables, todo):
        table["n_sampled"] = len(X); table["n_events"] = n_total
    done = pd.concat([done] + tables, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    done.to_csv(path, index=False)
    print(f"{method}: done, saved {path}", flush=True)
    return done


def load_k_sweeps(method="kmeans"):
    path = _sweep_path(method)
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def sweep_for(table, gender, group, event_type):
    return table[(table["gender"] == gender) & (table["group"] == group) &
                 (table["event_type"] == event_type)].reset_index(drop=True)


def suggested_k_table(method="kmeans", min_stability=0.8):
    """One row per combo with the suggested K."""
    table = load_k_sweeps(method)
    if table.empty:
        raise FileNotFoundError(f"No {method} results in {_sweep_path(method)} yet - run the {method}.ipynb "
                                f"notebook first (it computes them).")
    rows = []
    for (gender, group, event_type), part in table.groupby(["gender", "group", "event_type"]):
        part = part.reset_index(drop=True)
        k = k_selection.suggest_k(part, min_stability)
        row = part[part["k"] == k].iloc[0]
        rows.append({"gender": gender, "group": group, "event_type": event_type, "k": k,
                     "elbow": k_selection.elbow(part["k"], part["inertia"]),
                     "silhouette": row["silhouette"], "stability": row["stability"],
                     "n_events": int(row["n_events"])})
    return pd.DataFrame(rows)
