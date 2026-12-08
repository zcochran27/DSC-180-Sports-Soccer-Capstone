"""Tests for reading NCAA Transfer Portal exports and the player / school matching (no network, no database)."""
from datetime import date

import pandas as pd

from transfers import match, portal, schools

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


# NCAA Transfer Portal export: made-up rows only (the real files are compliance data and stay out of git)
DETAILS_HEAD = ",".join(portal.DETAILS)
SUMMARY_HEAD = ",".join(portal.SUMMARY)


def details_row(tid, ncaa, first, status, sport="Men's Soccer", notified="12/07/0026", to_org=""):
    values = {c: "" for c in portal.DETAILS}
    values.update({"Transfer ID": tid, "NCAA ID": ncaa, "First Name": first, "Last Name": "Testplayer",
                   "Portal Year": "2026-27", "Institution (From)": "Example State University",
                   "Conference": "Test Conference ", "Status": status, "Date Entered Portal": "2026-12-08",
                   "Last Updated": "2026-12-08", "OK to Contact": "Y", "Grad Transfer": "N",
                   "Prior Exception": "-", "Sports": sport, "Notification Date": notified, "To Org ID": to_org,
                   "Matriculated Date": "01/16/2027 11:51 AM" if status == "Matriculated" else ""})
    return ",".join(f'"{values[c]}"' for c in portal.DETAILS)


def summary_row(tid):
    values = {c: "" for c in portal.SUMMARY}
    values.update({"transferId": tid, "fromInstitutionName": "Example State College", "orgId": "900",
                   "initiatedDate": "2026-12-08T13:39:23.772292", "multipleTransfers": "N", "division": "1"})
    return ",".join(f'"{values[c]}"' for c in portal.SUMMARY)


def write_export(tmp_path):
    summary = tmp_path / "ncaa_transfer_portal_D1_MSO_2026-12-08.csv"
    details = tmp_path / "ncaa_transfer_portal_D1_MSO_details_2026-12-08.csv"
    summary.write_text("\n".join([SUMMARY_HEAD] + [summary_row(i) for i in ("1", "2", "3")]), encoding="utf-8")
    details.write_text("\n".join([DETAILS_HEAD,
                                  details_row("1", "111", "ANA", "Incomplete"),
                                  details_row("2", "222", "BEN", "Matriculated", notified="11/30/2203", to_org="901"),
                                  details_row("3", "333", "CAL", "Incomplete", sport="Men's Cross Country")]),
                       encoding="utf-8")
    return summary, details


def test_portal_export_join_types_and_fixes(tmp_path):
    write_export(tmp_path)
    summary, details, day = portal.find_export(tmp_path)
    assert day == date(2026, 12, 8)
    frame = portal.read_export(summary, details).set_index("transfer_id")
    assert list(frame.index) == [1, 2]                                   # cross country row dropped
    assert frame.loc[1, "notification_date"] == date(2026, 12, 7)       # '0026' read as 2026
    assert pd.isna(frame.loc[2, "notification_date"])                    # 2203 is a typo: blanked
    assert frame.loc[1, "status"] == "portal" and frame.loc[2, "status"] == "confirmed"
    assert frame.loc[1, "ok_to_contact"] and not frame.loc[1, "grad_transfer"]
    assert pd.isna(frame.loc[1, "prior_exception"])                      # '-' -> NA
    assert frame.loc[1, "conference"] == "Test Conference"
    assert frame.loc[1, "from_school"] == "Example State College"        # the name at the time
    assert frame.loc[2, "to_org_id"] == 901 and frame.loc[2, "matriculated_at"].year == 2027
    assert frame.loc[1, "snapshot_date"] == date(2026, 12, 8)


def test_same_ncaa_id_links_other_portal_entries():
    rows = pd.DataFrame({"source": ["portal"] * 4, "source_id": ["1", "2", "3", "4"],
                         "ncaa_id": [10, 10, 20, 20]})
    links = pd.DataFrame({"source": ["portal"] * 4, "source_id": ["1", "2", "3", "4"],
                          "player_id": [7, None, 8, None], "match_method": ["team+exact", "unmatched",
                                                                             "name_unique", "unmatched"],
                          "match_score": [1.0, None, 0.6, None]})
    out = match.same_player(links, rows).set_index("source_id")
    assert out.loc["2", "player_id"] == 7 and out.loc["2", "match_method"] == "ncaa_id"
    assert pd.isna(out.loc["4", "player_id"])                            # name-only matches are not spread


def test_legal_names_against_playing_names():
    def within(a, b):
        return match.words_within(match.name_key(a), match.name_key(b))
    # made-up names (the repo is public: never use real portal entries here)
    assert within("Mateo Lorca Ibarra", "Mateo Lorca")                    # two surnames
    assert within("Kofi Ansah", "Yaw Kofi Ansah")                         # goes by a second given name
    assert within("Maximiliano Ferro Diaz", "Maxi Ferro")                 # short first name
    assert within("Anthony Calloway", "Tony Calloway")                    # nickname
    assert within("Jonas Braaten", "Jonas Eik Bråten")                    # aa = å
    assert within("Tesfay Gebre", "Gebre Tesfay")                         # first / last swapped
    assert not within("Owen Pellerin", "Cole Pellerin")                   # brothers
    assert not within("Pau Serra Marti", "Pau Martin")                    # only the first name is exact
    assert not within("Daniel O'Hare", "Aiden O'Hare")


def test_womens_export_blank_sport_and_summary_only_rows(tmp_path):
    # the women's details leave Sports blank; one transfer is only in the summary, one only in the details
    summary_rows = []
    for tid in ("1", "4"):
        values = {c: "" for c in portal.SUMMARY}
        values.update({"transferId": tid, "fromInstitutionName": "Example College", "sports": "Women's Soccer (D1, X)"})
        summary_rows.append(values)
    head = list(portal.SUMMARY) + [c for c in portal.SUMMARY_FALLBACK if c not in portal.SUMMARY]
    summary_rows[1].update({"ncaaId": "444", "firstName": "DANA", "lastName": "Testplayer",
                            "academicYearString": "2026-27", "statusDescription": "Incomplete",
                            "initiatedDate": "2026-12-01T09:00:00", "okToContact": "Y"})
    summary = tmp_path / "ncaa_transfer_portal_D1_WSO_2026-12-08.csv"
    summary.write_text("\n".join([",".join(head)] + [",".join(f'"{r.get(c, "")}"' for c in head)
                                                       for r in summary_rows]), encoding="utf-8")
    details = tmp_path / "ncaa_transfer_portal_D1_WSO_details_2026-12-08.csv"
    details.write_text("\n".join([DETAILS_HEAD, details_row("1", "111", "ANA", "Incomplete", sport=""),
                                  details_row("2", "222", "BEA", "Reactivated", sport="")]), encoding="utf-8")
    found = portal.find_export(tmp_path, "WSO")
    assert found and portal.find_export(tmp_path, "MSO") is None
    frame = portal.read_export(found[0], found[1], code="WSO").set_index("transfer_id")
    assert sorted(frame.index) == [1, 2, 4]
    assert set(frame["gender"]) == {"female"} and frame.loc[2, "status"] == "portal"     # Reactivated
    assert frame.loc[4, "first_name"] == "DANA" and frame.loc[4, "ok_to_contact"]
    assert frame.loc[4, "date_entered"] == date(2026, 12, 1)
