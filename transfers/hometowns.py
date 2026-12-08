"""Hometowns of NCAA Transfer Portal players, read from the soccer rosters on the schools' athletics websites.

    python -m transfers.hometowns sites      find each portal school's athletics site and soccer roster pages
    python -m transfers.hometowns scrape     read the rosters of the seasons the portal players were on, then link
    python -m transfers.hometowns link       rebuild transfers.portal_hometowns (no web requests)
    python -m transfers.hometowns missing    current portal players with no hometown, to fix by hand
    python -m transfers.hometowns set NCAA_ID "Cleveland, Ohio" [--high-school ...] [--note ...]
                                             a hand-found hometown (kept in MotherDuck, never in the repo)

The portal export has no hometown, but almost every D1 school publishes its roster with one ("Yorba Linda, Calif.").
A portal entry of year 2026-27 was made after the Fall 2026 season, so the player is on the outgoing school's 2026
roster (or 2025's). Pages are read in this order, the first that lists players wins:
  1. SIDEARM Sports API     <site>/api/v2/Rosters/bySport/<slug>?season=<year>   (JSON, most D1 sites)
  2. the roster page        <site>/sports/<slug>/roster[/<year> | /season/<year> | /<year>-<yy>]
     read as SIDEARM roster cards, a table with a Hometown column, or the Nuxt page data (WMT and new SIDEARM sites)
Schools come from Wikidata (NCAA D1 athletics programs and their official websites), matched by the university's
name and aliases; transfers/athletics_sites.csv overrides it by hand (site, roster slug or URL template, or 'none').

Tables (schema transfers): athletics_sites, roster_pages, roster_players, hometown_overrides, portal_hometowns.
Only public roster pages are read; the portal names never leave this machine and MotherDuck.
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from transfers import store
from transfers.match import best_on_teams, name_key, player_keys

SITES_CSV = Path(__file__).parent / "athletics_sites.csv"
USER_AGENT = "Mozilla/5.0 (compatible; college-soccer-roster-research)"
TIMEOUT = 25
WORKERS = 8
PAUSE = 0.3                               # seconds between two requests to the same site
YEARS_BACK = 2                            # portal years read by default: this one and the 2 before
SPORT_SLUGS = {"MSO": ["mens-soccer", "m-soccer", "msoc", "msoccer", "soccer-men", "mensoccer"],
               "WSO": ["womens-soccer", "w-soccer", "wsoc", "wsoccer", "soccer-women", "womensoccer", "soccer", "soc"]}
WIKIDATA = "https://query.wikidata.org/sparql"
WIKIDATA_D1 = """SELECT ?team ?teamLabel ?site ?schoolLabel (GROUP_CONCAT(DISTINCT ?alt; separator="|") AS ?alts) WHERE {
  ?team wdt:P118 wd:Q2842604 ; wdt:P856 ?site .
  OPTIONAL { ?team wdt:P127|wdt:P1268 ?school . OPTIONAL { ?school skos:altLabel ?alt FILTER(lang(?alt) = "en") } }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
} GROUP BY ?team ?teamLabel ?site ?schoolLabel"""


def current_season(today=None):
    """The latest fall season: 2026 from July 2026 to June 2027."""
    today = pd.Timestamp(today or pd.Timestamp.today())
    return today.year if today.month >= 7 else today.year - 1


# ---------------------------------------------------------------------------------------------- places

STATES = {
    "AL": ["alabama", "ala"], "AK": ["alaska"], "AZ": ["arizona", "ariz"], "AR": ["arkansas", "ark"],
    "CA": ["california", "calif", "cal"], "CO": ["colorado", "colo"], "CT": ["connecticut", "conn"],
    "DE": ["delaware", "del"], "DC": ["district of columbia", "dc", "washington dc"], "FL": ["florida", "fla"],
    "GA": ["georgia", "ga"], "HI": ["hawaii"], "ID": ["idaho"], "IL": ["illinois", "ill"], "IN": ["indiana", "ind"],
    "IA": ["iowa"], "KS": ["kansas", "kan", "kans"], "KY": ["kentucky", "ky"], "LA": ["louisiana", "la"],
    "ME": ["maine"], "MD": ["maryland", "md"], "MA": ["massachusetts", "mass"], "MI": ["michigan", "mich"],
    "MN": ["minnesota", "minn"], "MS": ["mississippi", "miss"], "MO": ["missouri", "mo"], "MT": ["montana", "mont"],
    "NE": ["nebraska", "neb", "nebr"], "NV": ["nevada", "nev"], "NH": ["new hampshire", "nh"],
    "NJ": ["new jersey", "nj"], "NM": ["new mexico", "nm"], "NY": ["new york", "ny"], "NC": ["north carolina", "nc"],
    "ND": ["north dakota", "nd"], "OH": ["ohio"], "OK": ["oklahoma", "okla"], "OR": ["oregon", "ore", "oreg"],
    "PA": ["pennsylvania", "pa", "penn"], "RI": ["rhode island", "ri"], "SC": ["south carolina", "sc"],
    "SD": ["south dakota", "sd"], "TN": ["tennessee", "tenn"], "TX": ["texas", "tex"], "UT": ["utah"],
    "VT": ["vermont", "vt"], "VA": ["virginia", "va"], "WA": ["washington", "wash"],
    "WV": ["west virginia", "wva", "w va"], "WI": ["wisconsin", "wis", "wisc"], "WY": ["wyoming", "wyo"],
    "PR": ["puerto rico"], "GU": ["guam"], "VI": ["us virgin islands", "virgin islands"],
}
STATE_OF = {alias: code for code, aliases in STATES.items() for alias in aliases + [code.lower()]}
PROVINCES = {"ontario", "ont", "on", "quebec", "que", "qc", "british columbia", "bc", "alberta", "alta", "ab",
             "manitoba", "man", "mb", "saskatchewan", "sask", "sk", "nova scotia", "ns", "new brunswick", "nb",
             "newfoundland", "newfoundland and labrador", "nl", "prince edward island", "pei", "pe", "yukon",
             "northwest territories", "nunavut"}
COUNTRY_ALIASES = {"usa": "United States", "us": "United States", "united states": "United States",
                   "united states of america": "United States", "uk": "United Kingdom",
                   "great britain": "United Kingdom", "the netherlands": "Netherlands", "holland": "Netherlands",
                   "south korea": "South Korea", "korea": "South Korea", "republic of ireland": "Ireland",
                   "czechia": "Czech Republic", "trinidad": "Trinidad and Tobago", "trinidad & tobago":
                   "Trinidad and Tobago", "drc": "DR Congo", "ivory coast": "Ivory Coast",
                   "cote divoire": "Ivory Coast", "uae": "United Arab Emirates"}
# Countries written alone or without a comma ('Norway', 'Lindome Sweden'); any other text after the last comma is
# taken as a country as written.
COUNTRIES = {c: c.title() for c in """afghanistan albania algeria andorra angola argentina armenia aruba australia
    austria bahamas bahrain bangladesh barbados belarus belgium belize benin bermuda bolivia bosnia botswana brazil
    bulgaria burundi cameroon cambodia canada chile china colombia congo croatia cuba curacao cyprus denmark
    dominica ecuador egypt england estonia ethiopia fiji finland france gabon gambia georgia germany ghana gibraltar
    greece grenada guatemala guinea guyana haiti honduras hungary iceland india indonesia iran iraq ireland israel
    italy jamaica japan jordan kazakhstan kenya kosovo kuwait latvia lebanon liberia libya liechtenstein lithuania
    luxembourg madagascar malawi malaysia mali malta mexico moldova monaco mongolia montenegro morocco mozambique
    namibia nepal netherlands nicaragua niger nigeria norway oman pakistan palestine panama paraguay peru philippines
    poland portugal qatar romania russia rwanda scotland senegal serbia singapore slovakia slovenia somalia spain
    sudan suriname sweden switzerland syria taiwan tanzania thailand togo tunisia turkey uganda ukraine uruguay
    uzbekistan venezuela vietnam wales yemen zambia zimbabwe""".split()}
COUNTRIES.update({"hong kong": "Hong Kong", "new zealand": "New Zealand", "south africa": "South Africa",
                  "costa rica": "Costa Rica", "el salvador": "El Salvador", "puerto rico": "Puerto Rico",
                  "northern ireland": "Northern Ireland", "dominican republic": "Dominican Republic",
                  "cayman islands": "Cayman Islands", "saudi arabia": "Saudi Arabia", "sri lanka": "Sri Lanka",
                  "czech republic": "Czech Republic", "sierra leone": "Sierra Leone", "cape verde": "Cape Verde",
                  "british virgin islands": "British Virgin Islands", "faroe islands": "Faroe Islands",
                  "antigua and barbuda": "Antigua and Barbuda", "st lucia": "St. Lucia", "saint lucia": "St. Lucia",
                  "st kitts and nevis": "St. Kitts and Nevis", "turks and caicos": "Turks and Caicos"})
# Cities a roster gives without a state or country (hand-added as they turn up)
CITIES = {"seattle": ("WA", "United States"), "phoenix": ("AZ", "United States"), "chicago": ("IL", "United States"),
          "san diego": ("CA", "United States"), "orlando": ("FL", "United States"),
          "milwaukee": ("WI", "United States"), "oahu": ("HI", "United States"), "honolulu": ("HI", "United States"),
          "los angeles": ("CA", "United States"), "new york city": ("NY", "United States"),
          "montreal": (None, "Canada"), "laval": (None, "Canada"), "toronto": (None, "Canada"),
          "vancouver": (None, "Canada"), "london": (None, "England")}
SQUEEZED = {k.replace(" ", ""): v for k, v in STATE_OF.items()}               # 'W. Va.' -> 'wva'


def _plain(text):
    text = str(text).replace("\u2019", "'").replace("’", "")
    return re.sub(r"\s+", " ", re.sub(r"[.'`]", "", text)).strip().lower()


def clean_hometown(text):
    """'Hometown Cleveland, Ohio / St. Ignatius' -> 'Cleveland, Ohio' (label and high school dropped)."""
    if not isinstance(text, str):
        return None
    text = re.sub(r"^[\s/]*(home\s*town(\s*/\s*(last|previous|high)\s*school)?|last school)\s*:?\s*", "",
                  text.strip(), flags=re.I)
    text = re.split(r"\s*/\s*|\s*\(|\s*\|\s*|\n", text)[0]
    text = re.sub(r"\s+", " ", text).strip(" ,;-")
    return text or None


def _region(word):
    """(state, country) when a piece of text names a US state, Canadian province or country, else None."""
    w = _plain(word)
    if not w:
        return None
    if w.replace(" ", "") in SQUEEZED:
        return SQUEEZED[w.replace(" ", "")], "United States"
    if w in PROVINCES or w == "canada":
        return None, "Canada"
    if w in COUNTRY_ALIASES:
        return None, COUNTRY_ALIASES[w]
    if w in COUNTRIES:
        return None, COUNTRIES[w]
    return None


def place(hometown):
    """(US state code or None, country or None) of a roster hometown. 'Yorba Linda, Calif.' -> ('CA', 'United
    States'); 'Toronto, Ont.' -> (None, 'Canada'); 'Kopavogur, Iceland' -> (None, 'Iceland'); 'Frisco TX' -> ('TX',
    'United States'); 'Seattle' -> ('WA', 'United States') from CITIES."""
    text = clean_hometown(hometown)
    if not text:
        return None, None
    parts = [p.strip() for p in re.split(r",|\.\s+(?=\S+\.?$)", text) if p.strip()]   # 'Lindome. Sweden'
    if len(parts) >= 2 and _plain(parts[-1]) in COUNTRY_ALIASES and COUNTRY_ALIASES[_plain(parts[-1])] == "United States":
        parts = parts[:-1]                                 # 'Austin, Texas, USA'
        if len(parts) == 1:
            return _region(parts[0]) or (None, "United States")
    found = _region(parts[-1])
    if found:
        if len(parts) == 1 and found[0] == "GA" and _plain(parts[0]) == "georgia":
            return found                                   # 'Georgia' alone: the state, more likely on a US roster
        return found
    words = parts[-1].split()
    for n in (3, 2, 1):                                    # no comma: 'Frisco TX', 'North Vancouver British Columbia'
        if len(words) > n:
            found = _region(" ".join(words[-n:]))
            if found:
                return found
    if _plain(parts[-1]) in CITIES:
        return CITIES[_plain(parts[-1])]
    if len(parts) == 1:
        return None, None                                  # a place alone that we do not know
    return None, parts[-1].strip().rstrip(".")


# ---------------------------------------------------------------------------------------------- reading rosters

def _text(el):
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip() if el is not None else ""


def _player(name, hometown, high_school=None, previous_school=None):
    name = re.sub(r"^#?\d+\s+", "", re.sub(r"\s+", " ", name or "")).strip()
    words = name.split()
    if len(words) >= 4 and len(words) % 2 == 0 and words[:len(words) // 2] == words[len(words) // 2:]:
        name = " ".join(words[:len(words) // 2])           # 'Melina Ford Melina Ford' (desktop + mobile text)
    home = clean_hometown(hometown)
    if not name or not home or len(name) > 60:
        return None
    return {"name": name, "hometown": home, "high_school": (high_school or "").strip() or None,
            "previous_school": (previous_school or "").strip() or None}


def parse_api(data):
    """Players of a SIDEARM /api/v2/Rosters/bySport response."""
    out = []
    for p in (data or {}).get("players") or []:
        row = _player(f"{p.get('firstName') or ''} {p.get('lastName') or ''}", p.get("hometown"),
                      p.get("highSchool"), p.get("previousSchool"))
        if row:
            out.append(row)
    return out


def _nuxt_players(soup):
    """Players in a Nuxt page's data (WMT sites: first_name / hometown; new SIDEARM: firstName / hometown). The data
    is one flat JSON array; an object's values are indexes into it."""
    el = soup.find("script", id="__NUXT_DATA__")
    if el is None or not el.string:
        return []
    try:
        data = json.loads(el.string)
    except ValueError:
        return []
    if not isinstance(data, list):
        return []

    def value(i):
        v = data[i] if isinstance(i, int) and 0 <= i < len(data) else None
        return v if isinstance(v, str) else None

    out = []
    for obj in data:
        if not isinstance(obj, dict) or "hometown" not in obj:
            continue
        first = value(obj.get("first_name", obj.get("firstName")))
        last = value(obj.get("last_name", obj.get("lastName")))
        name = f"{first or ''} {last or ''}".strip() or value(obj.get("full_name"))
        row = _player(name, value(obj["hometown"]), value(obj.get("high_school", obj.get("highSchool"))),
                      value(obj.get("previous_school", obj.get("previousSchool"))))
        if row:
            out.append(row)
    return out


def _script_players(soup):
    """A "players": [...] JSON array inside a script (SIDEARM's Vue roster template: first_name / hometown /
    highschool)."""
    out = []
    decoder = json.JSONDecoder()
    for script in soup.find_all("script"):
        text = script.string or ""
        for m in re.finditer(r'"players"\s*:\s*\[', text):
            try:
                players, _ = decoder.raw_decode(text, m.end() - 1)
            except ValueError:
                continue
            for p in players if isinstance(players, list) else []:
                if isinstance(p, dict) and "hometown" in p:
                    row = _player(f"{p.get('first_name') or p.get('firstName') or ''} "
                                  f"{p.get('last_name') or p.get('lastName') or ''}", p.get("hometown"),
                                  p.get("highschool") or p.get("high_school") or p.get("highSchool"),
                                  p.get("previous_school") or p.get("previousSchool"))
                    if row:
                        out.append(row)
    return out


def _card_players(soup):
    """SIDEARM roster cards (li.sidearm-roster-player)."""
    out = []
    for card in soup.select("li.sidearm-roster-player"):
        name_el = (card.select_one(".sidearm-roster-player-name h3 a") or card.select_one(".sidearm-roster-player-name a")
                   or card.select_one(".sidearm-roster-player-name h3") or card.select_one(".sidearm-roster-player-name"))
        home = card.select_one(".sidearm-roster-player-hometown")
        row = _player(_text(name_el), _text(home), _text(card.select_one(".sidearm-roster-player-highschool")),
                      _text(card.select_one(".sidearm-roster-player-previous-school")))
        if row:
            out.append(row)
    return out


def _table_players(soup):
    """Any table with a name column and a hometown column ('Hometown / High School' is cut at the slash)."""
    out = []
    for table in soup.select("table"):
        heads = [_text(th).lower() for th in table.select("thead th")] or \
                [_text(c).lower() for c in (table.select_one("tr") or soup.new_tag("tr")).select("th,td")]
        home = next((i for i, h in enumerate(heads) if "hometown" in h), None)
        name = next((i for i, h in enumerate(heads) if h in ("name", "full name", "player", "athlete")), None)
        if home is None or name is None:
            continue
        school = next((i for i, h in enumerate(heads) if h.startswith("high school")), None)
        for tr in table.select("tbody tr") or table.select("tr")[1:]:
            cells = [_text(c) for c in tr.select("th,td")]
            # cells that repeat their column label for phones: 'Hometown/Last School: Portland'
            cells = [c[len(heads[i]) + 1:].strip() if i < len(heads) and heads[i] and c.lower().startswith(heads[i] + ":")
                     else c for i, c in enumerate(cells)]
            if len(cells) <= max(home, name):
                continue
            hs = cells[school] if school is not None and school < len(cells) else None
            if hs is None and "/" in cells[home]:
                hs = cells[home].split("/", 1)[1]
            row = _player(cells[name], cells[home], hs)
            if row:
                out.append(row)
    return out


def parse_page(html):
    """Players on a roster page, by the first reader that finds any (each player once)."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    title = _text(soup.find("title"))
    if "@sport" in title or "@season" in title:          # a SIDEARM page that did not render
        return []
    for reader in (_card_players, _nuxt_players, _script_players, _table_players):
        rows = reader(soup)
        if rows:
            seen, out = set(), []
            for r in rows:
                k = name_key(r["name"])
                if k and k not in seen:
                    seen.add(k)
                    out.append(r)
            return out
    return []


def site_root(url):
    """'http://www.gopoly.com/landing/index' -> 'https://www.gopoly.com' (Wikidata often gives a page, not the site)."""
    m = re.match(r"^(?:https?://)?([^/?#]+)", str(url).strip())
    return f"https://{m.group(1).lower()}" if m else str(url)


class Site:
    """One school's athletics website: finds the roster of a sport and season."""

    def __init__(self, base, session=None, say=print):
        import requests
        self.base = site_root(base)
        self.http = session or requests.Session()
        self.http.headers.update({"User-Agent": USER_AGENT})
        self.say = say
        self._last = 0.0

    def get(self, url, json_=False):
        wait = PAUSE - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        try:
            r = self.http.get(url, timeout=TIMEOUT, headers={"Accept": "application/json"} if json_ else None)
        except Exception:                                 # noqa: BLE001 (any network failure: try the next URL)
            return None
        return r

    def api(self, slug, season):
        r = self.get(f"{self.base}/api/v2/Rosters/bySport/{slug}?season={season}", json_=True)
        if r is None or r.status_code != 200 or "json" not in r.headers.get("content-type", ""):
            return None
        try:
            return parse_api(r.json())
        except ValueError:
            return None

    def page_urls(self, roster, season, current):
        """Roster page URLs to try for one season. `roster` is a slug or a URL (template with {y} / {yy})."""
        y, yy = season, f"{season}-{(season + 1) % 100:02d}"
        if "{" in roster or roster.startswith("http") or roster.startswith("/"):
            url = roster if roster.startswith("http") else self.base + roster
            return [url.format(y=y, yy=yy)] if "{" in url else ([url] if season == current else [])
        base = f"{self.base}/sports/{roster}/roster"
        urls = [f"{base}/{y}", f"{base}/season/{y}", f"{base}/{yy}", f"{base}/season/{yy}",
                f"{self.base}/sports/{roster}/{yy}/roster"]
        return ([base] + urls) if season == current else urls

    def roster(self, roster, season, current):
        """(players, url, method) of one season; players is [] when nothing was found."""
        if not ("{" in roster or "/" in roster):
            rows = self.api(roster, season)
            if rows:
                return rows, f"{self.base}/api/v2/Rosters/bySport/{roster}?season={season}", "sidearm_api"
        for url in self.page_urls(roster, season, current):
            r = self.get(url)
            if r is None or r.status_code != 200:
                continue
            # a past season that redirected to the current roster is not that season
            if season != current and str(season) not in r.url:
                continue
            slug = roster if "/" not in roster else None
            if slug and f"/{slug}/" not in r.url + "/":
                continue                                  # redirected to another sport (WMT season ids)
            rows = parse_page(r.text)
            if rows:
                return rows, url, "page"
        return [], None, None

    def find_slug(self, code, current):
        """The roster slug of a sport (mens-soccer, m-soccer, ...) that lists players, or None."""
        for slug in SPORT_SLUGS[code]:
            for season in (current, current - 1):
                rows, _, _ = self.roster(slug, season, current)
                if rows:
                    return slug
        return None


# ---------------------------------------------------------------------------------------------- schools -> sites

SCHOOL_DROP = {"the", "of", "at", "university", "college", "campus", "main", "and", "&", "inc"}


def school_key(name):
    """'University of North Carolina, Chapel Hill' -> 'chapel hill north carolina' (word set, sorted)."""
    words = re.sub(r"[^a-z0-9 ]", " ", name_key(str(name).replace("&", " and ")).replace("saint", "st")).split()
    return " ".join(sorted(w for w in words if w not in SCHOOL_DROP))


def wikidata_programs():
    """NCAA D1 athletics programs on Wikidata with their website and the university's names."""
    import requests
    r = requests.get(WIKIDATA, params={"query": WIKIDATA_D1, "format": "json"},
                     headers={"User-Agent": "college-soccer-research/0.1"}, timeout=120)
    r.raise_for_status()
    rows = [{k: v["value"] for k, v in b.items()} for b in r.json()["results"]["bindings"]]
    return pd.DataFrame(rows, columns=["team", "teamLabel", "site", "schoolLabel", "alts"])


def map_schools(schools, programs):
    """{org_id: site} for portal schools (org_id, name) whose name is a Wikidata university's name or alias."""
    by_key = {}
    for p in programs.itertuples(index=False):
        names = [p.schoolLabel] + (p.alts.split("|") if isinstance(p.alts, str) else [])
        for n in names:
            if isinstance(n, str) and len(n) > 4:
                by_key.setdefault(school_key(n), set()).add(p.site)
    out = {}
    for org_id, name in schools:
        sites = by_key.get(school_key(name), set())
        if len(sites) == 1:
            out[org_id] = next(iter(sites))
    return out


def hand_sites():
    """transfers/athletics_sites.csv: org_id, school, site, men_roster, women_roster, note."""
    if not SITES_CSV.exists():
        return pd.DataFrame(columns=["org_id", "school", "site", "men_roster", "women_roster", "note"])
    return pd.read_csv(SITES_CSV, dtype={"org_id": "Int64"}, keep_default_na=False, na_values=[""])


def portal_schools(con):
    """(org_id, current name, sport codes) of every outgoing school in the portal."""
    return con.execute("""
        SELECT from_org_id AS org_id, arg_max(institution_name, date_entered) AS school,
               list(DISTINCT sport_code ORDER BY sport_code) AS sports
        FROM transfers.portal_transfers WHERE from_org_id IS NOT NULL GROUP BY 1 ORDER BY 2""").df()


def build_sites(con, say=print, recheck=False):
    """Fill transfers.athletics_sites: each portal school's site and the roster slug of each of its sports."""
    schools = portal_schools(con)
    known = store.read(con, "SELECT * FROM transfers.athletics_sites")
    hand = hand_sites().set_index("org_id")
    say("Wikidata: NCAA D1 athletics programs ...")
    auto = map_schools(zip(schools["org_id"], schools["school"]), wikidata_programs())
    current = current_season()
    rows, todo = [], []
    for s in schools.itertuples(index=False):
        h = hand.loc[s.org_id] if s.org_id in hand.index else None
        old = known[known["org_id"] == s.org_id]
        site = (h["site"] if h is not None and isinstance(h["site"], str) else None) or auto.get(s.org_id) or \
               (old["site"].iloc[0] if len(old) else None)
        row = {"org_id": s.org_id, "school": s.school, "site": site,
               "source": "hand" if h is not None and isinstance(h["site"], str) else ("wikidata" if s.org_id in auto else
                                                                                       "unknown")}
        for code, col in (("MSO", "men_roster"), ("WSO", "women_roster")):
            given = h[col] if h is not None and isinstance(h[col], str) else None
            prev = old[col].iloc[0] if len(old) and isinstance(old[col].iloc[0], str) else None
            row[col] = given or (None if recheck else prev)
            if code in s.sports and site and not row[col] and given != "none":
                todo.append((s.org_id, code, col, site))
        rows.append(row)
    sites = pd.DataFrame(rows)
    say(f"{len(sites)} portal schools: {sites['site'].notna().sum()} with a site "
        f"({(sites['source'] == 'wikidata').sum()} Wikidata, {(sites['source'] == 'hand').sum()} by hand); "
        f"finding {len(todo)} roster pages ...")

    def find(task):
        org_id, code, col, site = task
        return task, Site(site).find_slug(code, current)

    with ThreadPoolExecutor(WORKERS) as pool:
        for fut in as_completed([pool.submit(find, t) for t in todo]):
            (org_id, code, col, site), slug = fut.result()
            sites.loc[sites["org_id"] == org_id, col] = slug
            if slug is None:
                say(f"  no {code} roster found: {sites.loc[sites['org_id'] == org_id, 'school'].iloc[0]} ({site})")
    sites["checked_at"] = store.now()
    store.write_table(con, sites[["org_id", "school", "site", "men_roster", "women_roster", "source", "checked_at"]],
                      "transfers.athletics_sites", ["org_id"])
    missing = sites[sites["site"].isna()]
    for s in missing.itertuples(index=False):
        say(f"  no site: {s.school} (org {s.org_id}): add it to {SITES_CSV.name}")
    return sites


# ---------------------------------------------------------------------------------------------- scraping

def needed(con, years_back=YEARS_BACK, all_years=False):
    """Portal entries to find, with the roster seasons to read: (org_id, sport_code) -> {season: [name keys]}."""
    entries = con.execute("""
        SELECT p.from_org_id AS org_id, p.sport_code, p.ncaa_id, p.first_name, p.last_name,
               TRY_CAST(left(p.portal_year, 4) AS INTEGER) AS year
        FROM transfers.portal_transfers p WHERE p.from_org_id IS NOT NULL""").df()
    current = current_season()
    if not all_years:
        entries = entries[entries["year"] >= current - years_back]
    entries = entries.dropna(subset=["year"])
    jobs = {}
    for e in entries.itertuples(index=False):
        key = name_key(f"{e.first_name} {e.last_name}")
        for season in (int(e.year), int(e.year) - 1):
            if season <= current:
                jobs.setdefault((int(e.org_id), e.sport_code), {}).setdefault(season, set()).add(key)
    return jobs


def scrape(con, years_back=YEARS_BACK, all_years=False, refresh=False, only=None, say=print):
    """Read the roster seasons the portal players were on; store pages and players. Past seasons already read are
    skipped (unless refresh; seasons that gave no players are tried again); the current season is read again every run."""
    sites = store.read(con, "SELECT * FROM transfers.athletics_sites").set_index("org_id")
    done = store.read(con, "SELECT org_id, sport_code, season, n_players FROM transfers.roster_pages")
    have = store.read(con, "SELECT org_id, sport_code, name_key FROM transfers.roster_players")
    found = have.groupby(["org_id", "sport_code"])["name_key"].agg(set).to_dict()
    tried = {(r.org_id, r.sport_code, r.season) for r in done.itertuples(index=False) if r.n_players}   # empty: retry
    current = current_season()
    tasks = []
    for (org_id, code), seasons in needed(con, years_back, all_years).items():
        if org_id not in sites.index or (only and only.lower() not in str(sites.loc[org_id, "school"]).lower()):
            continue
        site = sites.loc[org_id]
        roster = site["men_roster"] if code == "MSO" else site["women_roster"]
        if not isinstance(site["site"], str) or not isinstance(roster, str) or roster == "none":
            continue
        todo = sorted((s for s in seasons if refresh or s == current or (org_id, code, s) not in tried), reverse=True)
        want = set().union(*seasons.values()) - found.get((org_id, code), set())
        if todo and want:
            tasks.append((org_id, code, site["site"], roster, todo, want))
    say(f"reading {sum(len(t[4]) for t in tasks)} roster seasons of {len(tasks)} school teams ...")

    def run(task):
        org_id, code, base, roster, seasons, want = task
        web, pages, players = Site(base), [], []
        for season in seasons:
            rows, url, method = web.roster(roster, season, current)
            pages.append({"org_id": org_id, "sport_code": code, "season": season, "url": url, "method": method,
                          "n_players": len(rows), "fetched_at": store.now()})
            for r in rows:
                players.append({"org_id": org_id, "sport_code": code, "season": season, "name_key": name_key(r["name"]),
                                **r, "url": url, "fetched_at": store.now()})
            want = want - {name_key(r["name"]) for r in rows}
            if not want:
                break                                     # everyone this team's entries need is found
        return pages, players

    pages, players, n = [], [], 0
    with ThreadPoolExecutor(WORKERS) as pool:
        for fut in as_completed([pool.submit(run, t) for t in tasks]):
            p, pl = fut.result()
            pages += p
            players += pl
            n += 1
            if n % 50 == 0:
                say(f"  {n}/{len(tasks)} teams, {len(players)} roster players")
    if pages:
        store.upsert(con, "roster_pages", pd.DataFrame(pages), ["org_id", "sport_code", "season"], keep=())
    if players:
        frame = pd.DataFrame(players)
        frame = frame[frame["name_key"] != ""]
        store.upsert(con, "roster_players", frame, ["org_id", "sport_code", "season", "name_key"], keep=())
    empty = sum(1 for p in pages if not p["n_players"])
    say(f"read {len(pages)} roster pages ({empty} without players), {len(players)} roster players")


# ---------------------------------------------------------------------------------------------- linking

HOMETOWN_COLUMNS = ["ncaa_id", "roster_name", "hometown", "home_state", "home_country", "high_school", "previous_school", "source",
                    "match_method", "org_id", "season", "url", "linked_at"]


# Given names and the names players go by on rosters, besides match.NICKNAMES (used only here)
ROSTER_NICKNAMES = {frozenset(p.split("/")) for p in """john/jack john/johnny margaret/maggie margaret/peggy
    margot/maggie madeline/maddie madison/maddie madelyn/maddie elizabeth/liz elizabeth/lizzie elizabeth/beth
    elizabeth/eliza elizabeth/ellie william/bill william/billy william/liam robert/bob robert/rob richard/rick
    james/jim james/jimmy james/jamie charles/charlie charles/chuck edward/ned edward/ted theodore/teddy
    alexandra/sasha jacqueline/jackie gabrielle/gabby gabriella/gabby isabella/izzy isabella/bella
    isabel/izzy josephine/josie catherine/cate catherine/kate catherine/katie katherine/katie kathryn/kate
    caroline/carly caroline/carrie nicole/nikki victoria/tori francesca/frankie eleanor/ellie eleanor/nora
    christina/tina christine/chrissy patricia/tricia rebecca/becky mackenzie/kenzie mckenna/kenna
    benjamin/benji matthew/matty daniel/danny thomas/tommy thomas/tom henry/hank nathaniel/nate
    nathan/nate joshua/josh jacob/jake samuel/sammy margaret/molly katherine/kit francisco/kiko francisco/paco
    rebecca/bex amelia/mimi maria/mia julianna/jules juliana/jules james/jeb breeanne/breezie gabriel/gabe
    gabriela/gabi gabriella/gabi gabriel/gabi lucas/luke lukas/luke sophia/sophie sofia/sophie valeria/valerie
    brooklyn/brooke zacarias/zack zachary/zack evangelique/eve giulianna/gia giuliana/gia josiah/jo
    nicholas/nico nicolas/nick jose/chuy vasileios/vasilis gwyneth/gwen manuel/mano jason/jax katherine/kate
    fionnan/finn carl/calle brayden/brady alexandre/xande victoria/vickie joel/joey abubakar/abubaker""".split()}


def first_names_loose(portal_key, roster_key):
    """For a roster player with the portal player's surname who is the only one on that team that fits:
    first_names_fit, or a nickname of 4 letters or fewer with the same first two letters ('gisella' / 'gigi'), or initials ('andrew' / 'aj'), or a short
    form inside the full name ('alexandra' / 'lexi', 'oluwatobi' / 'tobi')."""
    if first_names_fit(portal_key, roster_key):
        return True
    given = portal_key.split()[:-1] or portal_key.split()
    first = roster_key.split()[0] if roster_key else ""
    stem = re.sub(r"(ie|ey|y|i)$", "", first)
    for g in given:
        pet = first[-1:] in ("i", "y") or first[:2] == first[2:4]                 # 'gigi', 'kiki', 'tori'
        if 2 <= len(first) <= 4 and pet and len(g) > len(first) and g[:2] == first[:2]:   # not 'ava' for 'averi'
            return True
        if len(first) == 2 and first[0] == g[0] and first[1] not in "aeiou":      # 'aj', 'jp', 'tj'
            return True
        if len(stem) >= 3 and stem in g:
            return True
    return False


def by_surname(people, key, org_id):
    """(index, 'surname', 0.7) of the only player on the team with the portal player's surname (its last word, or any
    word of a compound one) whose first name fits loosely; None when there are none or several."""
    words = key.split()
    if len(words) < 2:
        return None
    team = people[people["org_id"] == org_id]
    same = team[team["name_key"].map(lambda k: len(k.split()) >= 2 and k.split()[-1] in words[1:]).astype(bool)]
    if same.empty:
        return None
    fits = same[same["name_key"].map(lambda k: first_names_loose(key, k)).astype(bool)]
    if fits["name_key"].nunique() == 1:
        return int(fits.index[0]), "surname", 0.7
    return None


def first_names_fit(portal_key, roster_key):
    """A fuzzy or words-within match on one school's roster also needs a given name that can be the same person:
    equal, a nickname pair or short form (match.same_word, ROSTER_NICKNAMES), one inside the other ('olivia' / 'liv', 'delaney' /
    'laney'), or a diminutive whose stem starts the full name ('abigail' / 'abby', 'kathryn'
    / 'katie' by a diminutive ending). Keeps 'mary smith' from 'mackenzie smith' and 'keith larson' from 'kellen larson'."""
    from transfers.match import same_word
    given = portal_key.split()[:-1] or portal_key.split()
    first = roster_key.split()[0] if roster_key else ""
    for g in given:
        short, long_ = sorted((g, first), key=len)
        stem = re.sub(r"(ie|ey|y|i)$", "", short)          # 'abby' -> 'abb' -> 'ab', 'katie' -> 'kat'
        stem = re.sub(r"(.)\1$", r"\1", stem)
        if (same_word(g, first) or frozenset((g, first)) in ROSTER_NICKNAMES
                or (len(short) >= 3 and short in long_) or (stem != short and len(stem) >= 2 and long_.startswith(stem))):
            return True
    return False


def link(con, say=print):
    """Rebuild transfers.portal_hometowns: one row per NCAA ID, from a hand override or the outgoing school's roster
    (the newest portal entry that matched). Names: match.py's rules (exact, similar, words within)."""
    entries = con.execute("""
        SELECT ncaa_id, from_org_id AS org_id, sport_code, first_name, last_name, date_entered,
               TRY_CAST(left(portal_year, 4) AS INTEGER) AS year
        FROM transfers.portal_transfers WHERE ncaa_id IS NOT NULL AND from_org_id IS NOT NULL
        ORDER BY date_entered DESC NULLS LAST""").df()
    roster = store.read(con, "SELECT * FROM transfers.roster_players")
    found = []
    for code, part in roster.groupby("sport_code"):
        # one row per player and school (the newest season): a player on several seasons' rosters would otherwise
        # tie with himself and fail best_on_teams' "clearly the best" test
        people = (part.sort_values("season", ascending=False).drop_duplicates(["org_id", "name_key"])
                  .reset_index(drop=True).rename(columns={"season": "year"}))
        people["player_id"] = people.index
        people["teams"] = [{int(o)} for o in people["org_id"]]
        people["keys"] = [player_keys({"first_name": n, "last_name": ""}) | {k} for n, k in
                          zip(people["name"], people["name_key"])]
        for e in entries[entries["sport_code"] == code].itertuples(index=False):
            key = name_key(f"{e.first_name} {e.last_name}")
            # prefer the seasons the player was there: the entry's year and the one before
            near = people[people["year"].isin([e.year, e.year - 1]) & (people["org_id"] == e.org_id)]
            hit = best_on_teams(near, key, {int(e.org_id)}) or best_on_teams(people, key, {int(e.org_id)})
            if hit and hit[1] != "exact" and not first_names_fit(key, people.loc[hit[0], "name_key"]):
                hit = None
            hit = hit or by_surname(people, key, e.org_id)
            if hit:
                r = people.loc[hit[0]]
                found.append({"ncaa_id": e.ncaa_id, "date_entered": e.date_entered, "roster_name": r["name"],
                              "hometown": r["hometown"],
                              "high_school": r["high_school"], "previous_school": r["previous_school"],
                              "source": "roster", "match_method": hit[1], "org_id": r["org_id"],
                              "season": r["year"], "url": r["url"]})
    out = pd.DataFrame(found, columns=HOMETOWN_COLUMNS + ["date_entered"])
    out = out.sort_values("date_entered", ascending=False, na_position="last").drop_duplicates("ncaa_id")
    hand = store.read(con, "SELECT * FROM transfers.hometown_overrides")
    if len(hand):
        hand = hand.assign(source="hand", match_method="override", previous_school=None, org_id=None, season=None,
                           roster_name=None,
                           url=hand["note"])
        out = pd.concat([hand[[c for c in HOMETOWN_COLUMNS if c in hand.columns]],
                         out[~out["ncaa_id"].isin(hand["ncaa_id"])]], ignore_index=True)
    places = [place(h) for h in out["hometown"]]
    out["home_state"] = [p[0] for p in places]
    out["home_country"] = [p[1] for p in places]
    out["linked_at"] = store.now()
    for c in ("org_id", "season", "ncaa_id"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int64")
    store.write_table(con, out[HOMETOWN_COLUMNS].reset_index(drop=True), "transfers.portal_hometowns", ["ncaa_id"])
    total = entries["ncaa_id"].nunique()
    say(f"hometowns: {len(out)} of {total} portal players ({len(out) / max(total, 1):.0%}); "
        f"{out['home_state'].notna().sum()} in a US state, "
        f"{(out['home_country'].notna() & (out['home_country'] != 'United States')).sum()} abroad, "
        f"{(out['source'] == 'hand').sum()} by hand")
    return out


def missing(con, days=365):
    """Portal players who entered in the last `days` days with no hometown yet."""
    return con.execute(f"""
        SELECT p.ncaa_id, any_value(p.sport_code) AS sport, arg_max(p.first_name, p.date_entered) AS first_name,
               arg_max(p.last_name, p.date_entered) AS last_name,
               arg_max(p.institution_name, p.date_entered) AS school, max(p.date_entered) AS entered,
               any_value(s.site) AS site
        FROM transfers.portal_transfers p
        LEFT JOIN transfers.athletics_sites s ON s.org_id = p.from_org_id
        WHERE p.date_entered >= current_date - INTERVAL {int(days)} DAY AND p.ncaa_id IS NOT NULL
          AND p.ncaa_id NOT IN (SELECT ncaa_id FROM transfers.portal_hometowns)
        GROUP BY p.ncaa_id ORDER BY school, last_name""").df()


def set_override(con, ncaa_id, hometown, high_school=None, note=None):
    frame = pd.DataFrame([{"ncaa_id": int(ncaa_id), "hometown": clean_hometown(hometown), "high_school": high_school,
                           "note": note, "added_at": store.now()}])
    store.upsert(con, "hometown_overrides", frame, ["ncaa_id"], keep=())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sites")
    s.add_argument("--recheck", action="store_true", help="look for every roster slug again")
    s = sub.add_parser("scrape")
    s.add_argument("--years", type=int, default=YEARS_BACK, help="portal years before this one to read")
    s.add_argument("--all-years", action="store_true", help="every portal year (since 2018-19)")
    s.add_argument("--refresh", action="store_true", help="read past seasons again")
    s.add_argument("--school", help="only schools whose name contains this")
    sub.add_parser("link")
    s = sub.add_parser("missing")
    s.add_argument("--days", type=int, default=365)
    s.add_argument("--csv", help="write the list to this file (keep it out of the repo)")
    s = sub.add_parser("set")
    s.add_argument("ncaa_id", type=int)
    s.add_argument("hometown")
    s.add_argument("--high-school")
    s.add_argument("--note", help="where it was found (a URL)")
    args = parser.parse_args(argv)

    con = store.connect()
    store.ensure_schema(con)
    if args.cmd == "sites":
        build_sites(con, recheck=args.recheck)
    elif args.cmd == "scrape":
        scrape(con, years_back=args.years, all_years=args.all_years, refresh=args.refresh, only=args.school)
        link(con)
    elif args.cmd == "link":
        link(con)
    elif args.cmd == "missing":
        rows = missing(con, args.days)
        if args.csv:
            rows.to_csv(args.csv, index=False)
        print(f"{len(rows)} current portal players without a hometown")
        print(rows.groupby("school").size().sort_values(ascending=False).head(40).to_string())
    elif args.cmd == "set":
        set_override(con, args.ncaa_id, args.hometown, args.high_school, args.note)
        link(con)


if __name__ == "__main__":
    sys.exit(main())
