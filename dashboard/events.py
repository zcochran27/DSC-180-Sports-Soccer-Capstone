"""Event types of each player-season, shown the way player_archetypes/viewer.py shows an archetype.

For one gender x position group:
    clusters     every event cluster of the group: column (features.cluster_column), event type, plain words
                 (cluster_dictionary.describe_clusters, strong / weak side as in the viewer), mean start / end on
                 the pitch (viewer._cluster_places) and, for passes, the style tags (cluster_dictionary.PASS_STYLE)
    rows         per player-season: events of each type, events per 90 of each type, and the share of each
                 type's events in each cluster (actual shares; few-event rows are NOT filled with the mean, the app
                 shows the event count instead)
    group_avg    what the viewer compares with: the mean over the FIT rows (2021-2025, >= 270 minutes in the
                 group); shares averaged over rows with >= MIN_TYPE_EVENTS events of that type
    arch_avg     the same mean per archetype, for the blocks of each dimension (offense: offensive duels and shots;
                 defense: defensive duels and aerial duels; passing: passes)

    data = player_data.load_all()
    words, places = events.cluster_text(data, gender, group)
    part = events.group_payload(data, profiles, refs, gender, group, keep)
"""
import numpy as np
import pandas as pd

from player_archetypes import cluster_dictionary, features, naming, player_data, viewer

KEYS = ["gender", "player_id", "year", "group"]
EVENT_TYPES = player_data.EVENT_TYPES
DIMENSION_TYPES = {"offense": ["offensive_duel", "shot"], "defense": ["defensive_duel", "aerial_duel"],
                   "passing": ["pass"]}
TITLES = {"defensive_duel": "Defensive duels", "offensive_duel": "Offensive duels", "shot": "Shots",
          "aerial_duel": "Aerial duels", "pass": "Passes"}


def cluster_text(data, shapes, gender, group):
    """(words, places): column -> plain words (before viewer-style strong / weak wording), column -> [x, y,
    end_x, end_y]."""
    words = cluster_dictionary.describe_clusters(data["cluster_definitions"], shapes, data["cluster_locations"],
                                                 gender, group).set_index("column")["definition"]
    places = viewer._cluster_places(data["cluster_definitions"], data["cluster_locations"], gender, group)
    return words, places


def type_table(rows, profiles, definitions, group):
    """Volumes per 90, event counts and actual cluster shares of the given profile rows.
    Returns (volume DataFrame, counts DataFrame, {event_type: shares DataFrame})."""
    volume = features.volume_block(rows)
    counts = rows[[f"n_{t}" for t in EVENT_TYPES]].rename(columns=lambda c: c[2:]).reset_index(drop=True)
    shares = {t: features.share_block(rows, profiles["counts"], definitions, group, t, min_events=0)[0]
              for t in EVENT_TYPES}
    return volume, counts, shares


def _means(volume, counts, shares, mask=None):
    mask = np.ones(len(volume), bool) if mask is None else np.asarray(mask)
    out = {"volume": {c: round(float(volume.loc[mask, c].mean()), 3) for c in volume.columns}, "share": {}}
    for t, s in shares.items():
        ok = mask & (counts[t].to_numpy() >= features.MIN_TYPE_EVENTS)
        if ok.any():
            out["share"].update({c: round(float(v), 4) for c, v in s[ok].mean().items()})
    return out


def group_payload(data, shapes, profiles, refs, gender, group, keep):
    """JSON-ready event-type payload of one gender x group; keep = the gold rows to export (KEYS)."""
    definitions = data["cluster_definitions"]
    words, places = cluster_text(data, shapes, gender, group)
    styles = cluster_dictionary.PASS_STYLE.get(group, {})
    clusters = []
    for t in EVENT_TYPES:
        for n in features.cluster_numbers(definitions, group, t):
            col = features.cluster_column(t, n)
            tags = styles.get(col.split(":")[1], "").split() if t == "pass" else []
            clusters.append({"col": col, "type": t, "word": naming.strong_weak(str(words.get(col, col))), "place": places.get(col),
                             "tags": [cluster_dictionary.STYLE_NAMES.get(x, x) for x in tags]})
    order = [c["col"] for c in clusters]

    all_rows = profiles["rows"]
    rows_g = all_rows[(all_rows["gender"] == gender) & (all_rows["group"] == group)]

    # group average over the fit rows, and per archetype
    first, last = player_data.FIT_YEARS
    fit = rows_g[rows_g["year"].between(first, last) & (rows_g["minutes"] >= player_data.MIN_MINUTES)]
    fit = fit.reset_index(drop=True)
    fv, fc, fs = type_table(fit, profiles, definitions, group)
    group_avg = _means(fv, fc, fs)
    arch_avg = {}
    for d, types in DIMENSION_TYPES.items():
        ref = refs.get((gender, group, d))
        if ref is None:
            continue
        lab = fit[KEYS].merge(ref["fit_rows"][KEYS + ["archetype"]], on=KEYS, how="left")["archetype"]
        arch_avg[d] = {}
        for a in sorted(lab.dropna().unique()):
            m = _means(fv, fc, {t: fs[t] for t in types}, (lab == a).to_numpy())
            arch_avg[d][int(a)] = m

    # the exported rows
    rows = rows_g.merge(keep[KEYS].drop_duplicates(), on=KEYS).reset_index(drop=True)
    rv, rc, rs = type_table(rows, profiles, definitions, group)
    share = pd.concat([rs[t] for t in EVENT_TYPES], axis=1)[order]
    return {
        "gender": gender, "group": group, "types": EVENT_TYPES, "titles": TITLES, "clusters": clusters,
        "volume_cols": list(rv.columns), "group_avg": group_avg, "arch_avg": arch_avg,
        "keys": [f"{int(p)}_{int(y)}" for p, y in zip(rows["player_id"], rows["year"])],
        "minutes": np.round(rows["minutes"].to_numpy(dtype=float), 0).tolist(),
        "n": rc[EVENT_TYPES].astype(int).to_numpy().tolist(),
        "volume": np.round(rv.to_numpy(dtype=float), 3).tolist(),
        "share": np.round(share.to_numpy(dtype=float), 4).tolist(),
    }


def archetype_panels(data, shapes, refs, gender, group):
    """The archetype viewer's panels (viewer._panel) for the three dimensions of one gender x group."""
    names_table = naming.load_names()
    names = {(r["gender"], r["group"], r["dimension"], int(r["archetype_id"])): r
             for _, r in names_table.iterrows()}
    words, places = cluster_text(data, shapes, gender, group)
    out = {}
    for d in ("offense", "defense", "passing"):
        ref = refs.get((gender, group, d))
        if ref is not None:
            out[d] = viewer._panel(ref, words, places, names, data["players"])
    return out
