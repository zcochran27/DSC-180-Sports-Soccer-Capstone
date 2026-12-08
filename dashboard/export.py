"""Build the dashboard's data files: python -m dashboard.export

Reads MotherDuck (gold table, players, teams, conferences) and the archetype caches in player_archetypes/results/
(event-cluster counts, cluster locations, fitted references), and writes JSON into dashboard/web/public/data/:

    meta.json                          stats, categories per position group, archetype names, pool medians, build info
    players_<gender>.json              player-seasons of EXPORT_YEARS (finder, profile) + every season of those
                                       players for the profile trend
    similarity_<gender>_<group>.json   archetype-space vectors of the outfield rows (similar players)
    events_<gender>_<group>.json       event types per row + group / archetype averages (event-types tab)
    archetypes_<gender>_<group>.json   the archetype viewer's panels (archetype explorer)

players_<gender>.json also carries each player's transfer status and news (transfers schema, written by
python -m transfers.run); without that schema the export still works and nobody is marked as a transfer.
Transfer players in Wyscout with no rows in EXPORT_YEARS (e.g. too few minutes) go in its "no_data" table, so the
finder can list them as "no data available".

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
                   "was_reconstructed", "transfer_status", "opp_elo", "opp_pct", "opp_games"] + players.ARCHETYPE_COLUMNS)
TREND_COLUMNS = ["player_id", "year", "group", "team", "minutes", "was_reconstructed", "opp_pct"]
TRANSFER_FIELDS = ["source", "status", "event_date", "title", "url", "position", "from_school", "to_school",
                   "from_logo", "to_logo", "level", "eligibility", "statement", "committed", "match_method"]
# Every NCAA Transfer Portal field, exported with each portal entry
PORTAL_FIELDS = ["portal_year", "portal_status", "ncaa_id", "conference", "last_updated", "notification_date",
                 "ok_to_contact", "contact_restrictions", "grad_transfer", "expected_graduation", "postgraduate",
                 "eligibility_model", "eligibility_start", "eligibility_end", "receiving_aid", "aid_cancelled_code",
                 "recruited", "previously_attended_4yr", "transferred_in_4yr", "prior_exception", "exception_type",
                 "exception_date", "app_postseason_ban", "multiple_transfers", "to_org_id", "matriculated_date",
                 "matriculated_year", "mat_enrolled_full_time", "mat_receiving_aid",
                 "hometown", "home_state", "home_country", "high_school"]     # hometown: transfers/hometowns.py
NO_DATA_COLUMNS = ["player_id", "name", "photo", "team", "team_logo", "role", "last_year", "transfer_status",
                   "in_wyscout"]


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


def load_transfers(con):
    """(status per player_id, transfer events, info for meta.json). Empty when transfers.run has not been run."""
    import duckdb
    try:
        status = con.execute("SELECT player_id, status AS transfer_status FROM transfers.player_transfer_status").df()
        events = con.execute("SELECT * FROM transfers.player_transfer_events "
                             "ORDER BY player_id, event_date DESC NULLS LAST").df()
        updated, snapshot = con.execute("""
            SELECT (SELECT max(last_seen) FROM transfers.portal_transfers),
                   (SELECT max(snapshot_date) FROM transfers.portal_transfers)""").fetchone()
    except duckdb.CatalogException:
        empty = pd.DataFrame({"player_id": pd.Series(dtype="int64"), "transfer_status": pd.Series(dtype=object)})
        return empty, empty[["player_id"]], None
    from transfers.match import PORTAL_DAYS
    try:                                          # portal players not linked to Wyscout: player_id = -ncaa_id
        unlinked = con.execute("SELECT -ncaa_id AS player_id, * FROM transfers.portal_unlinked_events "
                               "WHERE ncaa_id IS NOT NULL ORDER BY ncaa_id, event_date DESC NULLS LAST").df()
        events = pd.concat([events, unlinked.drop(columns="ncaa_id").assign(ncaa_id=unlinked["ncaa_id"])],
                           ignore_index=True)
    except duckdb.CatalogException:
        pass
    return status, events, {"updated": _clean(updated), "portal_snapshot": _clean(snapshot),
                            "portal_days": PORTAL_DAYS}


def unlinked_people(events):
    """NCAA Transfer Portal players not in Wyscout (negative player_id) whose newest entry, made within PORTAL_DAYS,
    is not a withdrawal: listed with the no-data players, named from the portal and with their outgoing school."""
    from transfers.match import PORTAL_DAYS
    part = events[events["player_id"] < 0]
    if part.empty:
        return pd.DataFrame(columns=NO_DATA_COLUMNS + ["gender"])
    latest = part.sort_values("event_date", ascending=False, na_position="last").groupby("player_id").head(1)
    since = pd.Timestamp.today().normalize() - pd.Timedelta(days=PORTAL_DAYS)
    latest = latest[(latest["status"] != "withdrawn") & (pd.to_datetime(latest["event_date"]) >= since)]
    return pd.DataFrame({
        "player_id": latest["player_id"], "gender": latest["gender"],
        "name": latest["player_name"].str.title(), "photo": None, "team": latest["from_school"],
        "team_logo": latest["from_logo"], "role": None, "last_year": None, "transfer_status": latest["status"],
        "in_wyscout": False})


def transfer_people(con):
    """Bio of every linked transfer player: name, photo, latest Wyscout roster team and season, role, status."""
    people = con.execute("""
        WITH latest AS (
            SELECT ps.player_id, arg_max(ps.team_id, st.year) AS team_id, max(st.year) AS last_year
            FROM wyscout.player_seasons ps
            JOIN wyscout.season_terms st ON st.season_id = ps.season_id AND st.comp_id = ps.comp_id
            GROUP BY ps.player_id)
        SELECT s.player_id, s.gender, s.status AS transfer_status, p.first_name, p.last_name, p.short_name,
               p.image_url AS photo, nullif(p.role_name, '') AS role, l.last_year, t.name AS team,
               t.image_url AS team_logo
        FROM transfers.player_transfer_status s
        JOIN wyscout.players p ON p.player_id = s.player_id
        LEFT JOIN latest l ON l.player_id = s.player_id
        LEFT JOIN wyscout.teams t ON t.team_id = l.team_id""").df()
    people["name"] = [players.display_name(r) for r in people.to_dict("records")]
    people["in_wyscout"] = True
    people["photo"] = people["photo"].where(~people["photo"].fillna("").str.contains(players.DEFAULT_PHOTO), None)
    return people


def transfer_events(events, player_ids):
    """{player_id: [event, ...]} (newest first) for the players in one file."""
    part = events[events["player_id"].isin(set(player_ids))]
    fields = TRANSFER_FIELDS + [f for f in PORTAL_FIELDS if f in part.columns]

    def event(row):
        out = {k: _clean(v) for k, v in zip(fields, row)}
        if out["source"] != "portal":
            return {k: out[k] for k in TRANSFER_FIELDS}
        # empty portal fields are left out (the page reads a missing key as null): keeps files under Pages' 25 MiB
        return {k: v for k, v in out.items() if v is not None or k in TRANSFER_FIELDS}

    return {str(int(pid)): [event(row) for row in grp[fields].itertuples(index=False)]
            for pid, grp in part.groupby("player_id")}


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
    say("transfers ...")
    status, transfer_rows, transfer_info = load_transfers(con)
    rows = rows.merge(status, on="player_id", how="left", validate="many_to_one")
    rows["transfer_status"] = rows["transfer_status"].astype(object).where(rows["transfer_status"].notna(), None)
    people = (pd.concat([transfer_people(con), unlinked_people(transfer_rows)], ignore_index=True) if transfer_info
              else pd.DataFrame(columns=NO_DATA_COLUMNS + ["gender"]))
    write("meta.json", {**meta(rows), "index_weights": weights, "transfers": transfer_info})

    pct_cols = [f"pct_{s}" for s in sg.STATS]
    shown_cols = list(sg.STATS) + pct_cols + [sg.score_column(c) for c in sg.CATEGORIES]
    cols = PLAYER_COLUMNS + shown_cols + [f"raw_{c}" for c in shown_cols]
    shown = rows[rows["year"].between(*EXPORT_YEARS)]
    for g, part in shown.groupby("gender"):
        trend = rows[(rows["gender"] == g) & rows["player_id"].isin(part["player_id"])].copy()
        for pre in ("", "raw_"):
            trend[f"{pre}trend_pct"] = np.where(trend["group"] == "GK", trend[f"{pre}pct_{sg.TREND_STAT_GK}"],
                                                trend[f"{pre}pct_{sg.TREND_STAT}"])
        no_data = people[(people["gender"] == g) & ~people["player_id"].isin(part["player_id"])]
        path = write(f"players_{g}.json", {
            **table(part, cols),
            "trend": table(trend, TREND_COLUMNS + ["trend_pct", "raw_trend_pct"]),
            "transfers": transfer_events(transfer_rows, pd.concat([part["player_id"], no_data["player_id"]])),
            "no_data": table(no_data, NO_DATA_COLUMNS)})
        n_transfer = part.loc[part["transfer_status"].notna(), "player_id"].nunique()
        say(f"  {path.name}: {len(part):,} rows ({(part['year'] == FOCUS_YEAR).sum():,} in {FOCUS_YEAR}), "
            f"{n_transfer} transfer players with data, {len(no_data)} without")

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
