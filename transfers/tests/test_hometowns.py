"""Tests for reading hometowns off roster pages (made-up players; no network, no database)."""
import json

from transfers import hometowns as h


def test_place():
    assert h.place("Yorba Linda, Calif.") == ("CA", "United States")
    assert h.place("Cleveland, Ohio") == ("OH", "United States")
    assert h.place("Dallas, TX") == ("TX", "United States")
    assert h.place("Washington, D.C.") == ("DC", "United States")
    assert h.place("Charleston, W.Va.") == ("WV", "United States")
    assert h.place("Austin, Texas, USA") == ("TX", "United States")
    assert h.place("Hometown Baltimore, Md. / Gilman School") == ("MD", "United States")
    assert h.place("Toronto, Ont.") == (None, "Canada")
    assert h.place("Mississauga, Ontario, Canada") == (None, "Canada")
    assert h.place("Kopavogur, Iceland") == (None, "Iceland")
    assert h.place("London, England") == (None, "England")
    assert h.place("Springfield") == (None, None)
    assert h.place(None) == (None, None)


def test_site_root_and_school_key():
    assert h.site_root("http://www.gopoly.com/landing/index") == "https://www.gopoly.com"
    assert h.site_root("goduke.com") == "https://goduke.com"
    assert h.school_key("University of North Carolina, Chapel Hill") == h.school_key(
        "University of North Carolina at Chapel Hill")
    assert h.school_key("Saint Louis University") == h.school_key("St. Louis University")


def test_sidearm_cards():
    html = """<html><head><title>2025 Roster</title></head><body><ul>
      <li class="sidearm-roster-player"><div class="sidearm-roster-player-name"><span>7</span><h3><a>Alex Example</a></h3></div>
        <span class="sidearm-roster-player-hometown">Hometown Fresno, Calif.</span>
        <span class="sidearm-roster-player-highschool">Fresno High</span></li>
      <li class="sidearm-roster-player"><div class="sidearm-roster-player-name"><h3><a>Sam Sample</a></h3></div>
        <span class="sidearm-roster-player-hometown">Madrid, Spain</span></li></ul></body></html>"""
    rows = h.parse_page(html)
    assert [(r["name"], r["hometown"], r["high_school"]) for r in rows] == [
        ("Alex Example", "Fresno, Calif.", "Fresno High"), ("Sam Sample", "Madrid, Spain", None)]


def test_table():
    html = """<table><thead><tr><th>No.</th><th>Name</th><th>Pos.</th><th>Hometown / High School</th></tr></thead>
      <tbody><tr><td>3</td><td>Jo Placeholder</td><td>M</td><td>Tulsa, Okla. / Tulsa Prep</td></tr></tbody></table>"""
    assert h.parse_page(html) == [{"name": "Jo Placeholder", "hometown": "Tulsa, Okla.", "high_school": "Tulsa Prep",
                                   "previous_school": None}]


def test_nuxt_payload():
    data = [{"roster": 1}, {"first_name": 2, "last_name": 3, "hometown": 4, "high_school": 5}, "Pat", "Testcase",
            "Reno, Nev.", "Reno High"]
    html = f'<html><script id="__NUXT_DATA__" type="application/json">{json.dumps(data)}</script></html>'
    assert h.parse_page(html) == [{"name": "Pat Testcase", "hometown": "Reno, Nev.", "high_school": "Reno High",
                                   "previous_school": None}]


def test_script_players_and_api():
    players = [{"first_name": "Lee", "last_name": "Madeup", "hometown": "Boise, Idaho", "highschool": "Boise HS"}]
    html = f'<html><script>var x = {{"season":{{"title":"2026"}},"players":{json.dumps(players)}}};</script></html>'
    assert h.parse_page(html)[0]["hometown"] == "Boise, Idaho"
    api = {"players": [{"firstName": "Lee", "lastName": "Madeup", "hometown": "Boise, Idaho", "highSchool": ""}]}
    assert h.parse_api(api) == [{"name": "Lee Madeup", "hometown": "Boise, Idaho", "high_school": None,
                                 "previous_school": None}]


def test_unrendered_page_is_empty():
    html = "<html><head><title>@season @sport Roster</title></head><body>Hometown</body></html>"
    assert h.parse_page(html) == []


def test_season_urls():
    site = h.Site("https://example.edu/index.aspx")
    assert site.page_urls("mens-soccer", 2024, 2026)[:2] == ["https://example.edu/sports/mens-soccer/roster/2024",
                                                             "https://example.edu/sports/mens-soccer/roster/season/2024"]
    assert site.page_urls("mens-soccer", 2026, 2026)[0] == "https://example.edu/sports/mens-soccer/roster"
    assert site.page_urls("https://example.edu/sport/w-soccer/roster/?season={yy}", 2024, 2026) == [
        "https://example.edu/sport/w-soccer/roster/?season=2024-25"]


def test_table_with_phone_labels_and_doubled_names():
    html = """<table><thead><tr><th>No.</th><th>Name</th><th>Hometown/Last School</th></tr></thead><tbody>
      <tr><td>1</td><th scope="row">Robin Fakename Robin Fakename</th><td>Hometown/Last School: Hartford, Conn. / Hall HS</td></tr>
      </tbody></table>"""
    rows = h.parse_page(html)
    assert [(r["name"], r["hometown"]) for r in rows] == [("Robin Fakename", "Hartford, Conn.")]


def test_place_without_commas():
    assert h.place("Frisco TX") == ("TX", "United States")
    assert h.place("/Last School: Phoenix AZ") == ("AZ", "United States")
    assert h.place("Lindome. Sweden") == (None, "Sweden")
    assert h.place("Norway") == (None, "Norway")
    assert h.place("Seattle") == ("WA", "United States")


def test_first_names_fit():
    assert h.first_names_fit("abigail dolge", "abby dolge")
    assert h.first_names_fit("delaney reishus", "laney reishus")
    assert h.first_names_fit("olivia leonard", "liv leonard")
    assert h.first_names_fit("john labelle", "jack labelle")
    assert h.first_names_fit("luis adolfo feoli garcia", "adolfo feoli")
    assert not h.first_names_fit("mary smith", "mackenzie smith")
    assert not h.first_names_fit("keith larson", "kellen larson")
    assert not h.first_names_fit("audrey smith", "alexis smith")


def test_by_surname():
    import pandas as pd
    people = pd.DataFrame({"org_id": [1, 1, 1, 1, 2], "name_key": ["gabe sample", "aj example", "trenton blake",
                                                                   "jo madeup", "gabe sample"]})
    assert h.by_surname(people, "gabriel sample", 1)[0] == 0
    assert h.by_surname(people, "andrew example", 1)[0] == 1
    assert h.by_surname(people, "oliver blake", 1) is None           # a different first name
    assert h.by_surname(people, "gabriel sample", 3) is None         # another school
    assert h.first_names_loose("oluwatobi osoba", "tobi osoba")
    assert h.first_names_loose("alexandra grundler", "lexi grundler")
    assert h.first_names_loose("gisella sweet", "gigi sweet")
    assert not h.first_names_loose("madison mcreynolds", "mallory mcreynolds")
    assert not h.first_names_loose("keith larson", "kellen larson")
    assert not h.first_names_loose("mary smith", "mackenzie smith")
    assert not h.first_names_loose("averi talley", "ava talley")
