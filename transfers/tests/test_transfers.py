"""Tests for the transfer scrapers' parsing and the player / school matching (no network, no database)."""
from datetime import date

import pandas as pd

from transfers import fieldlevel, match, schools, tds

TRACKER_HTML = """
<html><body>
<h1 class="title-context">Women's DI Transfer Tracker: Winter 2026</h1>
<div class="col-auto date"><span>November 30, 2026</span></div>
<table><tr><td>Something else</td></tr></table>
<table border="5"><tbody>
<tr><td><strong>Name</strong></td><td><strong>Outgoing College</strong></td><td><strong>Incoming College</strong></td></tr>
<tr><td>F Natalie Wagner</td><td><a href="/college-soccer/college-soccer-details/women/arkansas/clgid-1">Arkansas</a>&nbsp;</td>
    <td>Auburn(w)</td></tr>
<tr><td>M/D <a href="/college-soccer/college-player-profile/x/pid-9">Ana  Lopez</a></td><td>Trevecca Nazarene</td>
    <td><a href="/college-soccer/college-soccer-details/women/ucla/clgid-2">UCLA</a></td></tr>
<tr><td>AJ Smith</td><td>Duke</td><td>Stanford</td></tr>
<tr><td></td><td></td><td></td></tr>
</tbody></table>
</body></html>
"""

INDEX_HTML = """
<a href="/college-soccer-articles/mens-di-transfer-tracker -winter-2026_aid56680"> </a>
<a href="/college-soccer-articles/mens-di-transfer-tracker:-winter-2026_aid56680">Men's DI Transfer Tracker: Winter 2026</a>
<a href="/college-soccer-articles/womens-di-transfer-tracker:-winter-2026_aid56681">Women's DI Transfer Tracker</a>
<a href="/college-soccer-articles/mens-team-of-the-week:-dec-1_aid56702">Men's Team of the Week</a>
"""

DETAIL_TEXT = """Discover
Log in
Transfer portal announcement
2:54
Highlights
1/6
Kailyn Jackson • 11/16/25
HS 2024 • Committed • F, M • 3.85 GPA
Wichita, KS
I am officially in the transfer portal.

I have two years of eligibility.

Transfer from

Southern University
NCAA D1 in Baton Rouge, LA
2 years eligibility left
Child Development
Share
More transfer portal announcements
Someone Else • Yesterday
"""


def test_tracker_rows_positions_and_schools():
    info, rows = tds.parse_tracker(TRACKER_HTML, "https://x/womens-di-transfer-tracker:-winter-2026_aid56681")
    assert info["gender"] == "female" and info["article_id"] == 56681
    assert info["published_date"] == date(2026, 11, 30)
    assert rows["player_name"].tolist() == ["Natalie Wagner", "Ana Lopez", "AJ Smith"]
    assert rows["position"].tolist()[:2] == ["F", "M/D"] and pd.isna(rows["position"].iloc[2])   # AJ is a name
    assert rows["to_school"].tolist() == ["Auburn", "UCLA", "Stanford"]                         # (w) removed
    assert rows["from_url"].iloc[0].startswith("https://www.topdrawersoccer.com/")
    assert rows["player_url"].iloc[1].endswith("pid-9")
    assert rows["source_id"].is_unique


def test_find_trackers_keeps_linked_text_version():
    found = tds.find_trackers(INDEX_HTML)
    assert set(found) == {56680, 56681}
    assert ":-winter" in found[56680]


def test_fieldlevel_detail_text():
    row = fieldlevel.parse_detail_text(DETAIL_TEXT, date(2026, 12, 7))
    assert row["player_name"] == "Kailyn Jackson"
    assert row["posted_date"] == date(2025, 11, 16)
    assert row["grad_year"] == 2024 and row["committed"] is True and row["position"] == "F, M"
    assert row["hometown"] == "Wichita, KS"
    assert row["statement"] == "I am officially in the transfer portal.\n\nI have two years of eligibility."
    assert row["from_school"] == "Southern University"
    assert (row["from_level"], row["from_location"]) == ("NCAA D1", "Baton Rouge, LA")
    assert row["eligibility"] == "2 years eligibility left" and row["major"] == "Child Development"


def test_fieldlevel_dates():
    today = date(2026, 12, 7)
    assert fieldlevel.parse_date("Yesterday", today) == date(2026, 12, 6)
    assert fieldlevel.parse_date("Dec 5", today) == date(2026, 12, 5)
    assert fieldlevel.parse_date("Dec 25", today) == date(2025, 12, 25)          # not in the future
    assert fieldlevel.parse_date("11/24/25", today) == date(2025, 11, 24)
    assert fieldlevel.parse_date("3h ago", today) == today


def test_fieldlevel_ids_and_org():
    html = ('<a href="/app/portal-announcements/a.b/soccermen/4158">x</a>'
            '<a href="/app/portal-announcements/c.d/soccerwomen/4150">y</a>'
            '<a href="/app/organization/subr/soccerwomen/overview">Southern</a>')
    assert fieldlevel.ids_in(html, "soccermen") == [4158]
    assert fieldlevel.org_from_html(html) == ("subr", "soccerwomen")


def test_name_key():
    assert match.name_key("Cal L'Hommedieu Jr.") == "cal lhommedieu"
    assert match.name_key("José Núñez-García") == "jose nunez garcia"


TEAMS = pd.DataFrame({
    "team_id": [1, 2, 3, 4, 5],
    "name": ["UCONN Huskies", "Boston College Eagles", "Michigan Wolverines", "Michigan State Spartans", "NJIT Highlanders"],
    "official_name": ["Connecticut Huskies University", None, "University of Michigan Wolverines", None, None],
    "played": [30, 30, 30, 30, 30],
})


def test_school_matching():
    assert schools.match_school("Connecticut", TEAMS) == 1                         # via the official name
    assert schools.match_school("Connecticut College", TEAMS) is None              # a different school
    assert schools.match_school("Boston College", TEAMS) == 2
    assert schools.match_school("University of Michigan", TEAMS) == 3
    assert schools.match_school("Michigan State University", TEAMS) == 4
    assert schools.match_school("New Jersey Institute of Technology", TEAMS) == 5
    assert schools.match_school("Trevecca Nazarene", TEAMS) is None


def _people():
    rows = [(10, "Kristjan", "Fortier", {1}), (11, "Pablo", "Matavele", {3}), (12, "Ryan", "Farr", {1}),
            (13, "Ryan", "Farr", {4}), (14, "Jordan", "Smith", {3}), (15, "Jordan", "Smyth", {3}),
            (16, "Unique", "Person", {4})]
    people = pd.DataFrame([{"player_id": i, "gender": "male", "year": 2026, "teams": t, "first_name": f,
                            "middle_name": None, "last_name": last, "short_name": None} for i, f, last, t in rows])
    people["keys"] = [match.player_keys(r) for r in people.to_dict("records")]
    return {"male": people}


def _entry(name, frm, to=None, d1=True):
    return {"gender": "male", "player_name": name, "from_school": frm, "to_school": to, "d1_hint": d1}


def test_player_matching():
    people = _people()
    ids = {"UConn": 1, "Michigan": 3, "Michigan State": 4, "Biola": None}
    # same name on two teams: the school decides
    assert match.match_entry(_entry("Ryan Farr", "Michigan State"), people, ids) == (13, "team+exact", 1.0)
    # spelling variant at the right school
    pid, method, _ = match.match_entry(_entry("Kristijan Fortier", "UConn"), people, ids)
    assert (pid, method) == (10, "team+fuzzy")
    # two similar names at one school: no clear winner -> unmatched
    assert match.match_entry(_entry("Jordan Smeth", "Michigan"), people, ids)[1] == "unmatched"
    # the incoming school also counts
    assert match.match_entry(_entry("Pablo Matavele", "Biola", "Michigan"), people, ids)[0] == 11
    # school not in Wyscout: unique name only with a D1 hint
    assert match.match_entry(_entry("Unique Person", "Biola"), people, ids)[1] == "name_unique"
    assert match.match_entry(_entry("Unique Person", "Biola", d1=False), people, ids)[1] == "unmatched"
    assert match.match_entry(_entry("Ryan Farr", "Biola"), people, ids)[1] == "unmatched"        # not unique


def test_roster_only_fallback_needs_a_d1_outgoing_school():
    people = _people()
    roster = pd.DataFrame([{"player_id": 99, "gender": "male", "year": 2026, "teams": {3}, "first_name": "Elsa",
                            "middle_name": None, "last_name": "Maurer", "short_name": None}])
    roster["keys"] = [match.player_keys(r) for r in roster.to_dict("records")]
    ids = {"Michigan": 3, "Biola": None, "Michigan State": 4}
    entry = _entry("Elsa Maurer", "Michigan", "Michigan State")
    assert match.match_entry(entry, people, ids, {"male": roster}, d1_teams={3}) == (99, "roster+exact", 1.0)
    # outgoing school not a D1 program: no roster fallback
    assert match.match_entry(entry, people, ids, {"male": roster}, d1_teams=set())[1] == "unmatched"
    # only the outgoing school's roster counts
    entry = _entry("Elsa Maurer", "Michigan State", "Michigan")
    assert match.match_entry(entry, people, ids, {"male": roster}, d1_teams={3, 4})[1] == "unmatched"


def test_listing_card_committed():
    assert fieldlevel.card_committed("Luke Linville • Yesterday\nHS 2025 · Committed · F, M\nCold Spring, KY\nTransfer from")
    assert not fieldlevel.card_committed("Sam Jones • Dec 5\nHS 2024 · GK\nMuncie, IN\nI am committed to growing.\nTransfer from")
