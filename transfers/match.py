"""Link each scraped transfer entry to a Wyscout player and rebuild transfers.player_transfer_links + the views.

Order of evidence for one entry (gender, name, outgoing school, incoming school):
  1. override       a row in transfers.player_transfer_overrides
  2. team+exact     a player of the same gender who played for the outgoing (or incoming) school in the last three
                    seasons, with the same normalized name (accents, punctuation, Jr./III ignored)
  3. team+fuzzy     same school, name similarity >= 0.85, or same last name and first initial; only if one player
                    is clearly best
  4. roster+exact / roster+fuzzy
                    the outgoing school is a D1 program and the player is on its Wyscout roster in the last three
                    seasons but has no recruiting-table rows (too few minutes): same name rules as 2 and 3. The
                    dashboard lists these players as "no data available"
  5. name_unique    the school is not a Wyscout team but the source says it is a D1 school, and exactly one recent
                    player of that gender has the name
  6. unmatched      kept in the table (player_id NULL) so it can be reviewed and fixed with an override
"""
import re
import unicodedata
from difflib import SequenceMatcher

import pandas as pd

from transfers import store
from transfers.schools import match_school

RECENT_SEASONS = 3
FUZZY_MIN = 0.85
PORTAL_DAYS = 365                     # a portal announcement counts as "in the portal" for this long
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
LINK_COLUMNS = ["source", "source_id", "gender", "player_name", "from_school", "to_school", "from_team_id",
                "to_team_id", "player_id", "match_method", "match_score", "matched_at"]


def name_key(name):
    """'Cal L'Hommedieu Jr.' -> 'cal lhommedieu'; accents dropped, hyphens split words."""
    if not isinstance(name, str):
        return ""
    text = unicodedata.normalize("NFKD", name)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    text = re.sub(r"['’`.]", "", text).replace("-", " ")
    words = [w for w in re.sub(r"[^a-z ]", " ", text).split() if w not in SUFFIXES]
    return " ".join(words)


def compact(key):
    return key.replace(" ", "")


def player_keys(row):
    """The name keys a Wyscout player can be found under."""
    first, middle, last = (row.get(c) if isinstance(row.get(c), str) else "" for c in
                           ("first_name", "middle_name", "last_name"))
    keys = {name_key(f"{first} {last}"), name_key(f"{first} {middle} {last}")}
    if isinstance(row.get("short_name"), str) and "." not in row["short_name"]:
        keys.add(name_key(row["short_name"]))
    return {k for k in keys if k}


def similarity(entry_key, keys):
    best = max((SequenceMatcher(None, entry_key, k).ratio() for k in keys), default=0.0)
    e = entry_key.split()
    for k in keys:
        w = k.split()
        if len(e) >= 2 and len(w) >= 2 and e[-1] == w[-1] and e[0][0] == w[0][0]:
            best = max(best, 0.9)                # "Matt Smith" vs "Matthew Smith"
    return best


def load_players(con):
    """Recent Wyscout player-seasons with names: player_id, gender, year, team_id, keys."""
    seasons = con.execute(f"""
        SELECT g.player_id, g.gender, g.year, g.team_id, g.minutes
        FROM wyscout.player_term_gold_stats g
        WHERE g.term = 'Fall' AND g.year > (SELECT max(year) FROM wyscout.player_term_gold_stats) - {RECENT_SEASONS}
    """).df()
    names = con.execute("""
        SELECT player_id, first_name, middle_name, last_name, short_name FROM wyscout.players
        WHERE player_id IN (SELECT DISTINCT player_id FROM wyscout.player_term_gold_stats)
    """).df()
    people = (seasons.sort_values(["year", "minutes"], ascending=False)
              .groupby("player_id").agg(gender=("gender", "first"), year=("year", "first"),
                                        teams=("team_id", lambda s: set(s.dropna().astype(int))))
              .reset_index().merge(names, on="player_id", how="left"))
    people["keys"] = [player_keys(r) for r in people.to_dict("records")]
    return people


def load_roster_only(con):
    """Players on a Wyscout D1 roster in the last RECENT_SEASONS seasons who have no recruiting-table rows."""
    seasons = con.execute(f"""
        SELECT ps.player_id, t.gender, st.year, ps.team_id
        FROM wyscout.player_seasons ps
        JOIN wyscout.season_terms st ON st.season_id = ps.season_id AND st.comp_id = ps.comp_id
        JOIN wyscout.teams t ON t.team_id = ps.team_id
        WHERE st.year > (SELECT max(year) FROM wyscout.season_terms) - {RECENT_SEASONS}
          AND ps.player_id NOT IN (SELECT DISTINCT player_id FROM wyscout.player_term_gold_stats)
    """).df()
    names = con.execute("""
        SELECT player_id, first_name, middle_name, last_name, short_name FROM wyscout.players
        WHERE player_id NOT IN (SELECT DISTINCT player_id FROM wyscout.player_term_gold_stats)
    """).df()
    people = (seasons.sort_values("year", ascending=False)
              .groupby("player_id").agg(gender=("gender", "first"), year=("year", "first"),
                                        teams=("team_id", lambda s: set(s.dropna().astype(int))))
              .reset_index().merge(names, on="player_id", how="left"))
    people["keys"] = [player_keys(r) for r in people.to_dict("records")]
    return people


def load_d1_teams(con):
    """Team ids in a D1 conference in recent seasons. Not the "Non-conference matches" competitions: their teams
    include D2 / NAIA opponents."""
    return {int(r[0]) for r in con.execute(f"""
        SELECT DISTINCT ts.team_id FROM wyscout.team_seasons ts
        JOIN wyscout.season_terms st ON st.season_id = ts.season_id AND st.comp_id = ts.comp_id
        JOIN wyscout.competitions c ON c.comp_id = ts.comp_id
        WHERE st.year > (SELECT max(year) FROM wyscout.season_terms) - {RECENT_SEASONS}
          AND c.name LIKE 'NCAA D1 %' AND c.name NOT ILIKE '%non-conference%'
          AND c.format = 'Domestic league'""").fetchall()}


def load_teams(con):
    """Teams that appear in the recent gold seasons, with the number of player-seasons (tie-breaker)."""
    return con.execute(f"""
        SELECT t.team_id, t.name, t.official_name, t.gender, count(*) AS played
        FROM wyscout.player_term_gold_stats g JOIN wyscout.teams t ON t.team_id = g.team_id
        WHERE g.year > (SELECT max(year) FROM wyscout.player_term_gold_stats) - {RECENT_SEASONS}
        GROUP BY ALL
    """).df()


def entries(con):
    """Every scraped entry in one frame: source, source_id, gender, player_name, schools, d1_hint."""
    tds = con.execute("""
        SELECT 'tds' AS source, source_id, gender, player_name, from_school, to_school,
               from_url IS NOT NULL AS d1_hint, NULL::VARCHAR AS from_level
        FROM transfers.tds_transfers""").df()
    fl = con.execute("""
        SELECT 'fieldlevel' AS source, CAST(announcement_id AS VARCHAR) AS source_id, gender, player_name,
               from_school, NULL AS to_school, coalesce(from_level, '') LIKE 'NCAA D1%' AS d1_hint, from_level
        FROM transfers.fieldlevel_announcements WHERE gender IS NOT NULL""").df()
    return pd.concat([tds, fl], ignore_index=True)


def best_on_teams(people, key, teams):
    """(player_id, 'exact' / 'fuzzy', score) of the player on one of `teams` whose name matches `key`, or None."""
    if people is None or people.empty or not teams:
        return None
    pool = people[people["teams"].map(lambda t: bool(t & teams))]
    exact = pool[pool["keys"].map(lambda ks: key in ks or compact(key) in {compact(k) for k in ks})]
    if len(exact):
        return int(exact.sort_values("year", ascending=False).iloc[0]["player_id"]), "exact", 1.0
    if len(pool):
        scores = pool["keys"].map(lambda ks: similarity(key, ks)).sort_values(ascending=False)
        top = scores.iloc[0]
        clear = len(scores) == 1 or scores.iloc[1] < top - 0.05
        if top >= FUZZY_MIN and clear:
            return int(pool.loc[scores.index[0], "player_id"]), "fuzzy", round(float(top), 3)
    return None


def match_entry(entry, people_by_gender, team_ids, roster_by_gender=None, d1_teams=frozenset()):
    """(player_id, method, score) for one entry. team_ids: {school name: team_id or None} for its gender;
    roster_by_gender: players with no recruiting-table rows, tried only when the outgoing school is in d1_teams."""
    people = people_by_gender.get(entry["gender"])
    key = name_key(entry["player_name"])
    if people is None or people.empty or not key:
        return None, "unmatched", None
    from_id = team_ids.get(entry["from_school"])
    schools = {from_id, team_ids.get(entry["to_school"])} - {None}

    hit = best_on_teams(people, key, schools)
    if hit:
        return hit[0], f"team+{hit[1]}", hit[2]
    level = entry.get("from_level")
    level_ok = not isinstance(level, str) or level.startswith("NCAA D1")     # FieldLevel says which division
    if from_id is not None and from_id in d1_teams and level_ok:
        hit = best_on_teams((roster_by_gender or {}).get(entry["gender"]), key, {from_id})
        if hit:
            return hit[0], f"roster+{hit[1]}", hit[2]

    if from_id is None and entry.get("d1_hint"):
        same = people[people["keys"].map(lambda ks: key in ks)]
        if len(same) == 1:
            return int(same.iloc[0]["player_id"]), "name_unique", 0.6
    return None, "unmatched", None


def run(con, say=print):
    """Rebuild player_transfer_links and the two views. Returns the links frame."""
    rows = entries(con)
    overrides = con.execute("SELECT source, source_id, player_id FROM transfers.player_transfer_overrides").df()
    override = {(r.source, r.source_id): r.player_id for r in overrides.itertuples()}
    people = load_players(con)
    people_by_gender = {g: part for g, part in people.groupby("gender")}
    roster_by_gender = {g: part for g, part in load_roster_only(con).groupby("gender")}
    d1_teams = load_d1_teams(con)
    teams = load_teams(con)
    team_ids = {}
    for g, part in rows.groupby("gender"):
        gender_teams = teams[teams["gender"] == g]
        names = pd.concat([part["from_school"], part["to_school"]]).dropna().unique()
        team_ids[g] = {s: match_school(s, gender_teams) for s in names}

    out = []
    now = store.now()
    for e in rows.to_dict("records"):
        ids = team_ids.get(e["gender"], {})
        if (e["source"], e["source_id"]) in override:
            pid = override[(e["source"], e["source_id"])]
            pid, method, score = (None if pd.isna(pid) else int(pid)), "override", None
        else:
            pid, method, score = match_entry(e, people_by_gender, ids, roster_by_gender, d1_teams)
        out.append({**{k: e[k] for k in ("source", "source_id", "gender", "player_name", "from_school", "to_school")},
                    "from_team_id": ids.get(e["from_school"]), "to_team_id": ids.get(e["to_school"]),
                    "player_id": pid, "match_method": method, "match_score": score, "matched_at": now})
    links = pd.DataFrame(out, columns=LINK_COLUMNS)
    for c in ("from_team_id", "to_team_id", "player_id"):
        links[c] = links[c].astype("Int64")
    links["match_score"] = links["match_score"].astype("Float64")
    store.write_table(con, links, "transfers.player_transfer_links", ["source", "source_id"])
    create_views(con)
    counts = links.groupby(["source", "match_method"]).size()
    say("  matches: " + ", ".join(f"{s} {m} {n}" for (s, m), n in counts.items()))
    return links


def create_views(con):
    con.execute(f"""
        CREATE OR REPLACE VIEW transfers.player_transfer_events AS
        SELECT l.player_id, l.gender, l.source, l.source_id, 'confirmed' AS status,
               t.player_name, t.position, t.from_school, t.to_school, l.from_team_id, l.to_team_id,
               ft.image_url AS from_logo, tt.image_url AS to_logo,
               t.published_date AS event_date, t.tracker_url AS url, t.tracker_title AS title,
               NULL::VARCHAR AS statement, NULL::VARCHAR AS level, NULL::VARCHAR AS eligibility,
               NULL::BOOLEAN AS committed, l.match_method, l.match_score
        FROM transfers.player_transfer_links l
        JOIN transfers.tds_transfers t ON l.source = 'tds' AND t.source_id = l.source_id
        LEFT JOIN wyscout.teams ft ON ft.team_id = l.from_team_id
        LEFT JOIN wyscout.teams tt ON tt.team_id = l.to_team_id
        WHERE l.player_id IS NOT NULL
        UNION ALL BY NAME
        SELECT l.player_id, l.gender, l.source, l.source_id,
               CASE WHEN a.committed THEN 'committed'
                    WHEN a.last_listed IS NULL
                      OR a.last_listed >= (SELECT max(last_listed) FROM transfers.fieldlevel_announcements)
                                          - INTERVAL 2 DAY THEN 'portal'
                    ELSE 'withdrawn' END AS status,
               a.player_name, a.position, a.from_school, NULL AS to_school,
               l.from_team_id, NULL AS to_team_id, ft.image_url AS from_logo, NULL AS to_logo,
               a.posted_date AS event_date, a.url, 'FieldLevel transfer portal announcement' AS title,
               a.statement, a.from_level AS level, a.eligibility, a.committed, l.match_method, l.match_score
        FROM transfers.player_transfer_links l
        JOIN transfers.fieldlevel_announcements a
          ON l.source = 'fieldlevel' AND CAST(a.announcement_id AS VARCHAR) = l.source_id
        LEFT JOIN wyscout.teams ft ON ft.team_id = l.from_team_id
        WHERE l.player_id IS NOT NULL
    """)
    # One status per player, strongest first: confirmed (on a TopDrawerSoccer tracker) > committed (FieldLevel says
    # so) > portal (a FieldLevel announcement still up, not committed). FieldLevel news older than PORTAL_DAYS and
    # announcements taken down (withdrawn) give no status.
    con.execute(f"""
        CREATE OR REPLACE VIEW transfers.player_transfer_status AS
        SELECT player_id, any_value(gender) AS gender,
               CASE WHEN bool_or(status = 'confirmed') THEN 'confirmed'
                    WHEN bool_or(status = 'committed') THEN 'committed' ELSE 'portal' END AS status,
               max(event_date) AS latest_date,
               arg_max(from_school, coalesce(event_date, DATE '1900-01-01')) AS from_school,
               arg_max(to_school, coalesce(event_date, DATE '1900-01-01')) FILTER (WHERE status = 'confirmed')
                   AS to_school,
               count(*) AS n_events
        FROM transfers.player_transfer_events
        WHERE status = 'confirmed'
           OR (status IN ('committed', 'portal')
               AND (event_date IS NULL OR event_date >= current_date - INTERVAL {PORTAL_DAYS} DAY))
        GROUP BY player_id
    """)
