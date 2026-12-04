"""Shared settings and data preparation for the event clusterings (one gender x position group x event type).

    df, X, info = runs.prepare("female", "Wingers", "shot")          # side handling + features for one combo
    df = runs.label_frame("female", "Wingers", "shot")               # every real event, side-handled for labelling

Flank groups (Outside Backs, Wingers) use SIDE_VARIANT 'mirror_role' (right-sided players mirrored). Central
groups use CENTRAL_VARIANT 'mirror_copy': every event plus its left-right mirror image, so their clusters are
symmetric. Their sample is SAMPLE_N / 2 real events + their copies (SAMPLE_N rows in total).

Every model is fit on a random sample of SAMPLE_N events (fixed seed); the labels for all events come from
predicting the rest with the fitted model. Passes are clustered with the nested zones x shapes method
(pass_zones.py); shots and aerial duels with K-means at CHOSEN_K; ground duels use the saved duel zones
(duel_clustering/).
"""

from event_clustering import event_data, features, methods, side_handling

SIDE_VARIANT = "mirror_role"          # flank groups (Outside Backs, Wingers)
CENTRAL_VARIANT = "mirror_copy"       # every other group

SAMPLE_N = 20_000         # events per combo; None = all events (slow)
SAMPLE_SEED = 0

# K per position group, picked from K-means K sweeps (inertia elbow, silhouette, stability; k_selection.py) and
# pitch plots of the clusters (at most 6 per group). The same K is used for women and men.
CHOSEN_K = {
    "shot": {"Outside Backs": 4, "Center Backs": 2, "Wingers": 4,
             "Center Forwards": 5, "Attacking Midfielders": 5, "Central Midfielders": 3},
    "aerial_duel": {"Outside Backs": 3, "Center Backs": 4, "Wingers": 3,
                    "Center Forwards": 4, "Attacking Midfielders": 4, "Central Midfielders": 4},
}

# Subsample sizes for k_selection.sweep_k inside the 20k-event sample (pass_zones.choose_zone_k).
SWEEP_SETTINGS = {
    "kmeans": {"fit_n": 20_000, "score_n": 4_000, "stability_n": 8_000, "n_stability": 2},
}

_cache = {}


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


def doubled(group):
    """True if this group's events get a mirrored copy (central groups)."""
    return group not in side_handling.FLANK_GROUPS


def prepare(gender, group, event_type, weights=None, sample_n="default", years=None):
    """Events of one combo (a random sample of SAMPLE_N of them unless sample_n=None) with side handling applied,
    plus the feature matrix. Doubled (mirror_copy) groups sample SAMPLE_N / 2 real events, then add their copies;
    df["is_copy"] marks the copies. info["n_total"] = real events in the combo before sampling."""
    if sample_n == "default":
        sample_n = SAMPLE_N
    if sample_n is not None and doubled(group):
        sample_n = sample_n // 2
    df = event_data.subset(events(gender, event_type, years), group)
    n_total = len(df)
    if sample_n is not None and n_total > sample_n:
        df = df.iloc[methods.sample_rows(n_total, sample_n, SAMPLE_SEED)].reset_index(drop=True)
    df = side_handling.apply_side(df, SIDE_VARIANT, CENTRAL_VARIANT)
    X, info = features.build_features(df, event_type, weights)
    info["n_total"] = n_total
    return df, X, info


def label_frame(gender, group, event_type, years=None):
    """Every REAL event of one combo, side-handled for LABELLING: prepare() (the same side handling as the fit,
    mirror copies removed) + side_handling.label_side (right-sided central positions mirrored too). The fitted
    models are not affected - only which events go to which cluster.
    years: None = the fitting seasons; e.g. (2026, 2026) labels later seasons with the same models."""
    df, _, _ = prepare(gender, group, event_type, sample_n=None, years=years)
    df = df[~df["is_copy"]].reset_index(drop=True)
    return side_handling.label_side(df)

