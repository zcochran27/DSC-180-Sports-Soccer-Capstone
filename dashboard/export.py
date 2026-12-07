"""Build the dashboard's data files: python -m dashboard.export

Reads MotherDuck (gold table, players, teams, conferences) and the archetype caches in player_archetypes/results/
(event-cluster counts, cluster locations, fitted references), and writes JSON into dashboard/web/public/data/:

    meta.json                          stats, categories per position group, archetype names, pool medians, build info
    players_<gender>.json              player-seasons of EXPORT_YEARS (finder, profile) + every season of those
                                       players for the profile trend
    similarity_<gender>_<group>.json   archetype-space vectors of the outfield rows (similar players)
    events_<gender>_<group>.json       event types per row + group / archetype averages (event-types tab)
    archetypes_<gender>_<group>.json   the archetype viewer's panels (archetype explorer)

Needs MOTHERDUCK_TOKEN in .env, and the player_archetypes caches (run gold_stats/notebooks/03_archetypes.ipynb
first; it writes archetype_refs.pkl and the 2026 event clusters).
"""
import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from dashboard import events, players, similarity
from dashboard import stat_groups as sg
from player_archetypes import cluster_dictionary, naming, player_data

OUT_DIR = Path(__file__).parent / "web" / "public" / "data"
EXPORT_YEARS = (2025, 2026)          # seasons a coach can browse; 2025 rows can be similar-player references
FOCUS_YEAR = 2026
STAT_DECIMALS = 3

PLAYER_COLUMNS = (["player_id", "year", "gender", "group", "name", "team", "team_logo", "conference", "photo",
                   "height", "weight", "foot", "birth_date", "minutes", "matches", "matches_in_start",
                   "was_reconstructed"] + players.ARCHETYPE_COLUMNS)
TREND_COLUMNS = ["player_id", "year", "group", "team", "minutes", "was_reconstructed"]


def slug(text):
    return "".join(ch if ch.isalnum() else "-" for ch in text.lower()).strip("-")


def _clean(value):
    """JSON-safe scalar: NaN / NA -> None, numpy -> python, dates -> ISO text."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.date().isoformat()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def table(df, columns):
    """Columnar JSON: {"cols": [...], "rows": [[...], ...]} (smaller than a list of objects)."""
    return {"cols": columns, "rows": [[_clean(v) for v in row] for row in df[columns].itertuples(index=False)]}


def _default(o):
    v = _clean(o)
    if v is o:
        raise TypeError(f"not JSON serializable: {type(o)}")
    return v


def write(name, payload):
    path = OUT_DIR / name
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False, default=_default),
                    encoding="utf-8")
    return path


def round_stats(rows):
    rows = rows.copy()
    for pre in ("", "raw_"):
        for s in sg.STATS:
            rows[pre + s] = rows[pre + s].round(STAT_DECIMALS)
            rows[f"{pre}pct_{s}"] = rows[f"{pre}pct_{s}"].astype("Int64")     # whole percentiles keep files small
        for c in sg.CATEGORIES:
            rows[pre + sg.score_column(c)] = rows[pre + sg.score_column(c)].astype("Int64")
    return rows


def meta(rows):
    medians = players.pool_medians(rows)
    names = naming.load_names()
    groups = sorted(rows["group"].dropna().unique(), key=lambda g: list(sg.CATEGORY_STATS).index(g))
    return {
        "built": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "focus_year": FOCUS_YEAR, "years": list(range(EXPORT_YEARS[0], EXPORT_YEARS[1] + 1)),
        "pool": {"years": list(players.POOL_YEARS), "min_minutes": players.POOL_MINUTES},
        "versions": sg.VERSIONS, "stats": sg.STATS, "categories": sg.CATEGORIES, "category_text": sg.CATEGORY_TEXT,
        "weighting": {"stability_steps": sg.STABILITY_STEPS, "twin_r": sg.TWIN_R, "twin_split": sg.TWIN_SPLIT}, "category_stats": sg.CATEGORY_STATS,
        "trend_stat": sg.TREND_STAT, "trend_stat_gk": sg.TREND_STAT_GK,
        "groups": groups, "group_slugs": {g: slug(g) for g in groups},
        "archetypes": [{"gender": r["gender"], "group": r["group"], "dimension": r["dimension"],
                        "id": int(r["archetype_id"]), "name": r["name"], "description": r["description"],
                        "share": float(r["share"])} for _, r in names.iterrows()],
        "pool_medians": {f"{g}|{grp}": {s: _clean(v) for s, v in row.items()}
                         for (g, grp), row in medians.iterrows()},
    }


def run(con=None, verbose=True):
    from low_minute_player_analysis import common
    con = con or common.connect()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a: None)

    say("players: loading gold rows ...")
    rows = players.load(con)
    weights = players.index_weights(rows)
    rows = players.add_category_scores(players.add_percentiles(rows), weights)
    say("players: raw (unadjusted) values ...")
    raw = players.load_raw(con, weights)
    assert not raw.duplicated(["player_id", "year"]).any()
    rows = rows.merge(raw, on=["player_id", "year"], how="left", validate="one_to_one")
    rows = round_stats(rows)
    write("meta.json", {**meta(rows), "index_weights": weights})

    pct_cols = [f"pct_{s}" for s in sg.STATS]
    shown_cols = list(sg.STATS) + pct_cols + [sg.score_column(c) for c in sg.CATEGORIES]
    cols = PLAYER_COLUMNS + shown_cols + [f"raw_{c}" for c in shown_cols]
    shown = rows[rows["year"].between(*EXPORT_YEARS)]
    for g, part in shown.groupby("gender"):
        trend = rows[(rows["gender"] == g) & rows["player_id"].isin(part["player_id"])].copy()
        for pre in ("", "raw_"):
            trend[f"{pre}trend_pct"] = np.where(trend["group"] == "GK", trend[f"{pre}pct_{sg.TREND_STAT_GK}"],
                                                trend[f"{pre}pct_{sg.TREND_STAT}"])
        path = write(f"players_{g}.json", {**table(part, cols),
                                           "trend": table(trend, TREND_COLUMNS + ["trend_pct", "raw_trend_pct"])})
        say(f"  {path.name}: {len(part):,} rows ({(part['year'] == FOCUS_YEAR).sum():,} in {FOCUS_YEAR})")

    say("archetype caches: loading ...")
    data = player_data.load_all(con)
    _, shapes = cluster_dictionary.load(con)
    refs = similarity.load_refs()
    profiles = player_data.build_profiles(data, min_minutes=0, years=None)
    keep = shown[["gender", "player_id", "year", "group"]]

    say("similarity vectors ...")
    for (g, grp), part in similarity.vectors(data, refs, profiles, keep).items():
        write(f"similarity_{g}_{slug(grp)}.json", similarity.to_json(part))

    say("event types and archetype panels ...")
    for g in player_data.GENDERS:
        for grp in player_data.GROUPS:
            write(f"events_{g}_{slug(grp)}.json", events.group_payload(data, shapes, profiles, refs, g, grp, keep))
            write(f"archetypes_{g}_{slug(grp)}.json", events.archetype_panels(data, shapes, refs, g, grp))
    total = sum(p.stat().st_size for p in OUT_DIR.glob("*.json"))
    say(f"done: {len(list(OUT_DIR.glob('*.json')))} files, {total / 1e6:.1f} MB in {OUT_DIR}")
    return OUT_DIR


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    run()


if __name__ == "__main__":
    main()
