"""Match school names (as rankings and transfer sites write them) to Wyscout team ids.

    match_teams(["Duke", "South Florida"], teams)      # {school: team_id}, used by ratings/
    match_school("University of Michigan", teams)      # one team_id or None, also tries teams.official_name

Moved here from ratings/compare_rpi.py so the transfer pipeline can use it without the ratings model's imports.
"""
import re

import pandas as pd

# Short forms that appear in school names. Expanded on both sides before comparing.
ABBREVIATIONS = {"st": "state", "fla": "florida", "ga": "georgia", "col": "college", "ky": "kentucky",
                 "ill": "illinois", "ind": "indiana", "ark": "arkansas", "conn": "connecticut",
                 "mich": "michigan", "mich.": "michigan", "n": "north", "s": "south"}

# School name in the ranking -> start of the team name in Wyscout.
# Only needed where the two names are too different to match automatically.
ALIASES = {
    "boston u": "boston university",
    "boston university": "boston",
    "cal state bakersfield": "csu bakersfield",
    "cal state fullerton": "cal st fullerton",
    "cal state northridge": "csun",
    "central conn st": "ccsu",
    "central conn state": "central connecticut",
    "central connecticut": "ccsu",
    "col of charleston": "charleston",
    "east tennessee state": "etsu",
    "etsu": "east tennessee",
    "fdu": "fairleigh dickinson",
    "fgcu": "florida gulf coast",
    "fla atlantic": "fau",
    "florida atlantic": "fau",
    "florida gulf coast": "fgcu",
    "ga southern": "georgia southern",
    "iu indy": "iu indianapolis",
    "iupui": "iu indianapolis",
    "james madison": "jmu",
    "kansas city": "umkc",
    "lmu ca": "loyola marymount",
    "loyola maryland": "loyola greyhounds",
    "loyola marymount": "lmu",
    "massachusetts": "umass",
    "niu": "northern illinois",
    "northern kentucky": "nku",
    "northern ky": "nku",
    "purdue fort wayne": "ipfw",
    "queens nc": "queens",
    "saint marys": "st marys",
    "saint marys ca": "saint marys",
    "seattle u": "seattle",
    "south fla": "usf",
    "south florida": "usf",
    "southern illinois edwardsville": "siue",
    "southern ind": "southern indiana",
    "st johns ny": "st johns",
    "ualbany": "albany",
    "uiw": "incarnate word",
    "unc greensboro": "uncg",
    "unc wilmington": "uncw",
    "west florida argos": "west florida",
}

# Long official names used by FieldLevel -> the short form Wyscout starts its team name with.
FULL_NAMES = {
    "new jersey institute of technology": "njit",
    "university of connecticut": "uconn",
    "university of california los angeles": "ucla",
    "university of southern california": "usc",
    "university of central florida": "ucf",
    "virginia polytechnic institute and state university": "virginia tech",
    "massachusetts institute of technology": "mit",
    "university of north carolina at chapel hill": "north carolina",
    "university of north carolina": "north carolina",
    "louisiana state university": "lsu",
    "southern methodist university": "smu",
    "texas christian university": "tcu",
    "brigham young university": "byu",
    # TopDrawerSoccer's short forms; a list tries each (men's and women's teams are named differently)
    "grambling state": "grambling",
    "miami fl": ["miami hurricane", "miami hurricanes"],
    "miami oh": ["miami redhawks", "miami oh"],
    "st thomas minn": ["st thomas tommies", "st thomas"],
    # FieldLevel's "University of X - Campus" names (normalize turns the dash into a space)
    "university of massachusetts amherst": "umass",
    "university of arkansas little rock": "little rock",
    "university of texas rio grande valley": "utrgv",
    "university of nebraska omaha": "omaha",
    "university of missouri kansas city": "umkc",
    "university of maryland baltimore county": "umbc",
    "university of north carolina greensboro": "uncg",
    "university of north carolina wilmington": "uncw",
    "university of north carolina charlotte": "charlotte",
    "university of tennessee martin": "ut martin",
    "university of wisconsin milwaukee": "milwaukee",
    "university of wisconsin green bay": "green bay",
    "presbyterian college": "presbyterian",
    "providence college": "providence",
    "davidson college": "davidson",
    "dartmouth college": "dartmouth",
    "lafayette college": "lafayette",
    # NCAA Transfer Portal official institution names
    "st johns university new york": "st johns",
    "fairleigh dickinson university metropolitan campus": "fairleigh dickinson",
    "the university of texas rio grande valley": "utrgv",
    "saint marys college of california": "st marys college of ca",
    "university of south carolina columbia": "south carolina gamecocks",
    "university at albany": "albany",
    "the university of north carolina at greensboro": "uncg",
    "the university of north carolina at charlotte": "charlotte",
    "university of north carolina chapel hill": "north carolina",
    "california state university fullerton": "cal state fullerton",
    "california state university bakersfield": "csu bakersfield",
    "california state university sacramento": "sacramento state",
    "california polytechnic state university": "cal poly",
    "wofford college": "wofford",
    "rutgers the state university of new jersey new brunswick": "rutgers",
    "university of the incarnate word": "uiw",
    "southern illinois university edwardsville": "siue",
    "pennsylvania state university": "penn state",
    "university of pennsylvania": "penn quakers",
    "university of wisconsin madison": "wisconsin",
    "loyola university chicago": "loyola chicago",
    "indiana university bloomington": "indiana hoosiers",
    "indiana university indianapolis": "iu indianapolis",
    "indiana university purdue university indianapolis": "iu indianapolis",
    "purdue university fort wayne": "ipfw",
    "university of illinois chicago": "uic",
    "queens university of charlotte": "queens",
    "college of charleston south carolina": "charleston",
    "university of st thomas minnesota": ["st thomas tommies", "st thomas"],
    "us air force academy": "air force",
    "us military academy": "army",
    "columbia university barnard college": "columbia",
    "le moyne college": "le moyne",
    "university of nebraska at omaha": "omaha",
    "canisius college": "canisius",
    "marist college": "marist",
    "iona college": "iona",
    "manhattan college": "manhattan",
    "siena college": "siena",
    "saint francis university pennsylvania": "sfu",
    "houston baptist university": "houston christian",
    # NCAA Transfer Portal official names, women's teams (Wyscout names the women's teams differently)
    "texas aandm university college station": "Texas A&M Aggies",
    "texas aandm university corpus christi": "Texas A&M Islanders",
    "grambling state university": "grambling",
    "university of tennessee knoxville": "Tennessee Vols",
    "university of tennessee at chattanooga": "chattanooga",
    "tennessee technological university": "tennessee tech",
    "university of miami florida": ["miami hurricane", "miami hurricanes"],
    "miami university ohio": ["miami redhawks", "miami oh"],
    "southern illinois university at carbondale": "southern illinois salukis",
    "university of arkansas fayetteville": "arkansas razorbacks",
    "university of arkansas at little rock": "little rock",
    "university of louisiana at lafayette": "louisiana ragin",
    "mcneese state university": "mcneese",
    "university of missouri columbia": "missouri tigers",
    "university of texas at austin": "texas longhorns",
    "university of nevada reno": "nevada",
    "university of nebraska lincoln": "nebraska cornhuskers",
    "austin peay state university": "austin peay",
    "university at buffalo the state university of new york": "buffalo bulls",
    "university of illinois urbana champaign": "illinois fighting illini",
    "california state university fresno": "fresno st",
    "university of minnesota twin cities": "minnesota golden gophers",
    "university of colorado boulder": "colorado buffs",
    "texas aandm university commerce": "east texas a&m",
    "university of hawaii manoa": "university of hawaii",
}

# Words FieldLevel and others wrap around a school's name ("University of X", "X University"). Not "College":
# "Boston College" and "Connecticut College" are different schools from Boston / Connecticut.
_WRAPPERS = (r"^the ", r"^university of ", r" university$")


def normalize(name, expand=True):
    """Lowercase a school name, drop punctuation, and (optionally) spell out abbreviations."""
    name = name.lower().replace("&", "and")
    name = re.sub(r"[().'`,]", "", name)
    name = name.replace("-", " ")
    words = name.split()
    if expand:
        words = [ABBREVIATIONS.get(word, word) for word in words]
    return " ".join(words)


def match_teams(schools, teams):
    """Match each school name to a team id. Returns {school: team_id}; unmatched schools are left out.

    A Wyscout team is a candidate when its name equals the school name or starts with it
    (e.g. "duke" matches "duke blue devils"). If several teams are candidates we pick the one
    with the fewest words, then the one that played the most matches this season.
    """
    teams = teams.assign(clean_name=teams["name"].map(normalize))
    matched = {}
    for school in schools:
        key = normalize(ALIASES.get(normalize(school, expand=False), school))
        is_candidate = teams["clean_name"].map(lambda n: n == key or n.startswith(key + " "))
        candidates = teams[is_candidate]
        if candidates.empty:
            continue
        candidates = candidates.assign(n_words=candidates["clean_name"].str.split().str.len())
        best = candidates.sort_values(["n_words", "played"], ascending=[True, False]).iloc[0]
        matched[school] = int(best["team_id"])
    return matched


def school_keys(school):
    """The normalized forms of a school name to try, most specific first."""
    plain = normalize(school, expand=False)
    full = FULL_NAMES.get(plain, [])
    raw = [ALIASES.get(plain, school), *([full] if isinstance(full, str) else full), school]
    keys = []
    for name in raw:
        key = normalize(name)
        keys.append(key)
        stripped = key
        for pattern in _WRAPPERS:
            stripped = re.sub(pattern, " " if pattern.startswith(" ") else "", stripped).strip()
        keys.append(stripped)
    return [k for k in dict.fromkeys(keys) if k]


def match_school(school, teams):
    """One team_id for a school name, or None. `teams` has team_id, name, played and optionally official_name.

    Tries the team name first, then the official name (Wyscout writes "UCONN Huskies" but
    "Connecticut Huskies University"). Ties: fewest words, then most played.
    """
    if not school or not isinstance(school, str):
        return None
    for column in ("name", "official_name"):
        if column not in teams:
            continue
        clean = teams[column].fillna("").map(normalize)
        for key in school_keys(school):
            hit = clean.map(lambda n: n == key or n.startswith(key + " "))
            candidates = teams[hit]
            if candidates.empty:
                continue
            candidates = candidates.assign(n_words=clean[hit].str.split().str.len())
            best = candidates.sort_values(["n_words", "played"], ascending=[True, False]).iloc[0]
            return int(best["team_id"])
    return None


def match_schools(schools, teams):
    """{school: team_id or None} for each distinct school name."""
    return {s: match_school(s, teams) for s in pd.Series(list(schools)).dropna().unique()}
