"""Link each NCAA Transfer Portal entry to a Wyscout player and rebuild transfers.player_transfer_links + the views.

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
  6. ncaa_id        (NCAA Transfer Portal) another portal entry of the same NCAA ID was matched by school
  7. unmatched      kept in the table (player_id NULL) so it can be reviewed and fixed with an override
Entries come from the NCAA Transfer Portal exports, men's and women's (transfers/portal.py).
"""
import re
import unicodedata
from difflib import SequenceMatcher

import pandas as pd

from transfers import store
from transfers.schools import match_school

RECENT_SEASONS = 3
FUZZY_MIN = 0.85
PORTAL_DAYS = 365                     # a portal entry gives a player a status for this long
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
LETTERS = str.maketrans({"ø": "o", "æ": "ae", "ß": "ss", "đ": "d", "ł": "l", "ð": "d", "þ": "th"})
# Given names and the short forms players go by (both directions are tried)
NICKNAMES = {"anthony": "tony", "antonio": "tony", "augustus": "gus", "gustavo": "gus", "robert": "bobby",
             "william": "will", "alexander": "alex", "alejandro": "alex", "nicholas": "nick", "nicolas": "nico",
             "christopher": "chris", "matthew": "matt", "michael": "mike", "benjamin": "ben", "samuel": "sam",
             "daniel": "dani", "joseph": "joe", "jonathan": "jon", "zachary": "zach", "abubakar": "buba",
             "emmanuel": "manu", "jesus": "chuy", "francisco": "paco", "guillermo": "memo", "eduardo": "lalo"}
LINK_COLUMNS = ["source", "source_id", "gender", "player_name", "from_school", "to_school", "from_team_id",
                "to_team_id", "player_id", "match_method", "match_score", "matched_at"]


def name_key(name):
    """'Cal L'Hommedieu Jr.' -> 'cal lhommedieu'; accents dropped, hyphens split words."""
    if not isinstance(name, str):
        return ""
    text = unicodedata.normalize("NFKD", name)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    text = text.translate(LETTERS).replace("aa", "a")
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
    """Players on a Wyscout roster in the last RECENT_SEASONS seasons who are not in load_players (no recent Fall
    recruiting-table row): fringe players, and players whose only stats season is older than the window."""
    recent_gold = f"""SELECT DISTINCT player_id FROM wyscout.player_term_gold_stats
        WHERE term = 'Fall' AND year > (SELECT max(year) FROM wyscout.player_term_gold_stats) - {RECENT_SEASONS}"""
    seasons = con.execute(f"""
        SELECT ps.player_id, t.gender, st.year, ps.team_id
        FROM wyscout.player_seasons ps
        JOIN wyscout.season_terms st ON st.season_id = ps.season_id AND st.comp_id = ps.comp_id
        JOIN wyscout.teams t ON t.team_id = ps.team_id
        WHERE st.year > (SELECT max(year) FROM wyscout.season_terms) - {RECENT_SEASONS}
          AND ps.player_id NOT IN ({recent_gold})
    """).df()
    names = con.execute(f"""
        SELECT player_id, first_name, middle_name, last_name, short_name FROM wyscout.players
        WHERE player_id NOT IN ({recent_gold})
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
    """Every entry in one frame: source, source_id, gender, player_name, schools, d1_hint, ncaa_id. Transfers come
    from the NCAA Transfer Portal exports (men's and women's)."""
    return con.execute("""
        SELECT 'portal' AS source, CAST(p.transfer_id AS VARCHAR) AS source_id, p.gender,
               p.first_name || ' ' || p.last_name AS player_name, p.from_school, o.name AS to_school,
               TRUE AS d1_hint, 'NCAA D1' AS from_level, p.ncaa_id, p.institution_name
        FROM transfers.portal_transfers p
        LEFT JOIN transfers.ncaa_orgs o ON o.org_id = p.to_org_id
        WHERE p.gender IS NOT NULL""").df()


def same_player(links, rows):
    """A player who entered the portal more than once has one NCAA ID: when one of their entries is matched by
    school, give their other unmatched entries the same player (match_method 'ncaa_id')."""
    ids = rows.set_index(["source", "source_id"])["ncaa_id"] if "ncaa_id" in rows else None
    if ids is None:
        return links
    links = links.copy()
    links["_ncaa"] = [ids.get((s, i)) for s, i in zip(links["source"], links["source_id"])]
    strong = links[links["player_id"].notna() & links["_ncaa"].notna()
                   & ~links["match_method"].isin(["name_unique", "ncaa_id"])]
    by_ncaa = strong.groupby("_ncaa")["player_id"].agg(lambda s: s.unique().tolist())
    by_ncaa = {k: v[0] for k, v in by_ncaa.items() if len(v) == 1}          # skip NCAA ids matched to two players
    fill = links["player_id"].isna() & links["_ncaa"].isin(by_ncaa.keys())
    links.loc[fill, "player_id"] = links.loc[fill, "_ncaa"].map(by_ncaa)
    links.loc[fill, "match_method"] = "ncaa_id"
    links.loc[fill, "match_score"] = 1.0
    return links.drop(columns="_ncaa")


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
        hits = pool[pool["keys"].map(lambda ks: any(words_within(key, k) for k in ks))]
        if hits["player_id"].nunique() == 1:
            return int(hits.iloc[0]["player_id"]), "subset", 0.8
    return None


def same_word(a, b):
    """Two name words that can be the same name: equal, a nickname pair, or one a short form (3+ letters) of the
    other ('maxi' / 'maximiliano')."""
    if a == b or NICKNAMES.get(a) == b or NICKNAMES.get(b) == a:
        return True
    short, long_ = sorted((a, b), key=len)
    return len(short) >= 3 and long_.startswith(short)


def words_within(a, b):
    """True when every word of the shorter name matches a different word of the longer one, the shorter has at
    least two words and one of them other than the first (a surname) is an exact match of 4+ letters. Catches the portal's legal names
    against Wyscout's playing names: 'mateo lorca ibarra' / 'mateo lorca', 'kofi ansah' / 'yaw kofi ansah',
    'maximiliano ferro diaz' / 'maxi ferro'."""
    small, big = sorted((a.split(), b.split()), key=len)
    # the exact word must not be just the shared first name ('pau serra marti' is not 'pau martin')
    if len(small) < 2 or not any(len(w) >= 4 and w in big for w in small[1:]):
        return False
    left = list(big)
    for w in small:
        hit = next((x for x in left if same_word(w, x)), None)
        if hit is None:
            return False
        left.remove(hit)
    return True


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
    level_ok = not isinstance(level, str) or level.startswith("NCAA D1")     # the source says which division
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
        names = pd.concat([part["from_school"], part["to_school"]] +
                          ([part["institution_name"]] if "institution_name" in part else [])).dropna().unique()
        team_ids[g] = {s: match_school(s, gender_teams) for s in names}
        if "institution_name" in part:                       # the portal's current name for a renamed school
            for old, cur in part[["from_school", "institution_name"]].dropna().drop_duplicates().itertuples(
                    index=False):
                if team_ids[g].get(old) is None:
                    team_ids[g][old] = team_ids[g].get(cur)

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
    links = same_player(pd.DataFrame(out, columns=LINK_COLUMNS), rows)
    for c in ("from_team_id", "to_team_id", "player_id"):
        links[c] = links[c].astype("Int64")
    links["match_score"] = links["match_score"].astype("Float64")
    store.write_table(con, links, "transfers.player_transfer_links", ["source", "source_id"])
    create_views(con)
    counts = links.groupby(["source", "match_method"]).size()
    say("  matches: " + ", ".join(f"{s} {m} {n}" for (s, m), n in counts.items()))
    return links


# The columns of a portal entry in player_transfer_events (and portal_unlinked_events), after player_id / source.
PORTAL_COLUMNS = """p.status,
    p.first_name || ' ' || p.last_name AS player_name, NULL::VARCHAR AS position,
    p.from_school, coalesce(o.name, CASE WHEN p.to_org_id IS NOT NULL
                   THEN 'NCAA org #' || p.to_org_id END) AS to_school,
    l.from_team_id, l.to_team_id, ft.image_url AS from_logo, tt.image_url AS to_logo,
    p.date_entered AS event_date, NULL::VARCHAR AS url,
    'NCAA Transfer Portal ' || p.portal_year AS title, NULL::VARCHAR AS statement,
    'NCAA D1' AS level,
    CASE WHEN p.eligibility_start IS NOT NULL
         THEN p.eligibility_start || ' to ' || coalesce(p.eligibility_end, '?') END AS eligibility,
    p.status IN ('committed', 'confirmed') AS committed, l.match_method, l.match_score,
    p.portal_year, p.portal_status, p.ncaa_id, p.conference, p.last_updated, p.notification_date,
    p.ok_to_contact, p.contact_restrictions, p.grad_transfer, p.expected_graduation, p.postgraduate,
    p.eligibility_model, p.eligibility_start, p.eligibility_end, p.receiving_aid, p.aid_cancelled_code,
    p.recruited, p.previously_attended_4yr, p.transferred_in_4yr, p.prior_exception, p.exception_type,
    p.exception_date, p.app_postseason_ban, p.multiple_transfers, p.to_org_id,
    CAST(p.matriculated_at AS DATE) AS matriculated_date, p.matriculated_year,
    p.mat_enrolled_full_time, p.mat_receiving_aid,
    h.hometown, h.home_state, h.home_country, h.high_school"""

def create_views(con):
    con.execute(f"""
        CREATE OR REPLACE VIEW transfers.player_transfer_events AS
        SELECT l.player_id, l.gender, l.source, l.source_id, {PORTAL_COLUMNS}
        FROM transfers.player_transfer_links l
        JOIN transfers.portal_transfers p ON l.source = 'portal' AND CAST(p.transfer_id AS VARCHAR) = l.source_id
        LEFT JOIN transfers.ncaa_orgs o ON o.org_id = p.to_org_id
        LEFT JOIN transfers.portal_hometowns h ON h.ncaa_id = p.ncaa_id
        LEFT JOIN wyscout.teams ft ON ft.team_id = l.from_team_id
        LEFT JOIN wyscout.teams tt ON tt.team_id = l.to_team_id
        WHERE l.player_id IS NOT NULL
    """)
    # NCAA Transfer Portal entries not linked to a Wyscout player (not in Wyscout, or not found), keyed by NCAA ID:
    # the dashboard lists the current ones as "no data available".
    con.execute(f"""
        CREATE OR REPLACE VIEW transfers.portal_unlinked_events AS
        SELECT p.gender, 'portal' AS source, CAST(p.transfer_id AS VARCHAR) AS source_id,
               {PORTAL_COLUMNS}
        FROM transfers.portal_transfers p
        JOIN transfers.player_transfer_links l ON l.source = 'portal' AND l.source_id = CAST(p.transfer_id AS VARCHAR)
        LEFT JOIN transfers.ncaa_orgs o ON o.org_id = p.to_org_id
        LEFT JOIN transfers.portal_hometowns h ON h.ncaa_id = p.ncaa_id
        LEFT JOIN wyscout.teams ft ON ft.team_id = l.from_team_id
        LEFT JOIN wyscout.teams tt ON tt.team_id = l.to_team_id
        WHERE l.player_id IS NULL
          AND p.ncaa_id NOT IN (SELECT p2.ncaa_id FROM transfers.portal_transfers p2
                                JOIN transfers.player_transfer_links l2 ON l2.source = 'portal'
                                 AND l2.source_id = CAST(p2.transfer_id AS VARCHAR)
                                WHERE l2.player_id IS NOT NULL AND p2.ncaa_id IS NOT NULL)
    """)
    # One status per player, from their newest portal entry, if they entered within PORTAL_DAYS: Matriculated =
    # confirmed, Signed = committed, Incomplete / Reactivated = portal; Withdrawn gives no status.
    con.execute(f"""
        CREATE OR REPLACE VIEW transfers.player_transfer_status AS
        WITH ranked AS (
            SELECT *, row_number() OVER (PARTITION BY player_id
                                         ORDER BY event_date DESC NULLS LAST, source_id DESC) AS nth,
                   count(*) OVER (PARTITION BY player_id) AS n_events
            FROM transfers.player_transfer_events
        )
        SELECT player_id, gender, status, event_date AS latest_date, from_school,
               CASE WHEN status = 'confirmed' THEN to_school END AS to_school, ok_to_contact, n_events
        FROM ranked
        WHERE nth = 1 AND status <> 'withdrawn'
          AND event_date >= current_date - INTERVAL {PORTAL_DAYS} DAY
    """)
