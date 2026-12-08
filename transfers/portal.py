"""NCAA Transfer Portal exports (D1 men's and women's soccer) -> transfers.portal_transfers in MotherDuck.

    python -m transfers.portal data/transfer_portal          load the newest export pair of each sport in the folder

An export is two CSVs per sport (MSO = men's soccer, WSO = women's soccer), downloaded the same day and joined on the
transfer id:
    ncaa_transfer_portal_D1_<MSO|WSO>_<YYYY-MM-DD>.csv            summary: org / conference ids, timestamps, sports
    ncaa_transfer_portal_D1_<MSO|WSO>_details_<YYYY-MM-DD>.csv    details: eligibility window, aid, To Org ID, ...
The portal can give the details in parts (..._details_part01.csv, ...): combine them into one file first
(combine_parts). Rows are upserted on transfer_id (ids are unique across sports), so a newer export updates statuses
and adds new entrants, and older entries stay.

The files are NCAA compliance-system data about student-athletes. They live in data/transfer_portal/, which is
gitignored (the repo is public); never commit them or put real rows in tests.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from transfers import store

SPORTS = {"MSO": ("Men's Soccer", "male"), "WSO": ("Women's Soccer", "female")}    # code -> (name, gender)
DATE_IN_NAME = re.compile(r"(\d{4}-\d{2}-\d{2})\.csv$")
ORG_NAMES_CSV = Path(__file__).parent / "portal_org_names.csv"
EARLIEST = pd.Timestamp("2017-01-01").date()          # the portal opened in October 2018

# details column -> our name (the details file is the main one; the summary adds the columns below)
DETAILS = {
    "Transfer ID": "transfer_id", "NCAA ID": "ncaa_id", "First Name": "first_name", "Last Name": "last_name",
    "Portal Year": "portal_year", "Institution (From)": "institution_name", "Conference": "conference",
    "Status Code": "status_code", "Status": "portal_status", "Date Entered Portal": "date_entered",
    "Last Updated": "last_updated", "OK to Contact": "ok_to_contact", "Grad Transfer": "grad_transfer",
    "Expected Graduation Date": "expected_graduation", "Postgraduate": "postgraduate",
    "Eligibility Model Applied": "eligibility_model", "Eligibility Period Start": "eligibility_start",
    "Eligibility Period End": "eligibility_end", "Receiving Athletic Aid": "receiving_aid",
    "Aid Cancelled (code)": "aid_cancelled_code",
    "Previously Attended Another 4-Yr Full-Time": "previously_attended_4yr",
    "Transferred In From Another 4-Yr": "transferred_in_4yr", "Recruited": "recruited", "Sports": "sport",
    "Notification Date": "notification_date", "Prior Exception": "prior_exception",
    "Exception Type": "exception_type", "Exception Date": "exception_date",
    "APP Postseason Ban": "app_postseason_ban", "Tracer Status": "tracer_status", "To Org ID": "to_org_id",
    "Matriculated Date": "matriculated_at", "Matriculated Year": "matriculated_year",
    "Mat. Enrolled Full-Time": "mat_enrolled_full_time", "Mat. Receiving Athletic Aid": "mat_receiving_aid",
}
SUMMARY = {
    "transferId": "transfer_id", "fromInstitutionName": "from_school", "orgId": "from_org_id", "confId": "conf_id",
    "division": "division", "initiatedDate": "initiated_at", "createTimestamp": "created_at",
    "updateTimestamp": "updated_at", "isContactRestrictions": "contact_restrictions",
    "isTracerOnlyRequest": "tracer_only_request", "multipleTransfers": "multiple_transfers",
    "sports": "sports_registered", "designatedSaSports": "designated_sa_sports",
}
FLAGS = ["ok_to_contact", "grad_transfer", "postgraduate", "receiving_aid", "previously_attended_4yr",
         "transferred_in_4yr", "recruited", "prior_exception", "app_postseason_ban", "mat_enrolled_full_time",
         "mat_receiving_aid", "contact_restrictions", "tracer_only_request", "multiple_transfers"]
DATES = ["date_entered", "last_updated", "expected_graduation", "notification_date", "exception_date"]
TIMESTAMPS = ["matriculated_at", "initiated_at", "created_at", "updated_at"]
INTS = ["transfer_id", "ncaa_id", "to_org_id", "from_org_id", "conf_id", "division"]
# the portal's statuses -> the dashboard's event statuses (Reactivated: back in the portal after a withdrawal)
STATUS = {"Matriculated": "confirmed", "Signed": "committed", "Incomplete": "portal", "Reactivated": "portal",
          "Withdrawn": "withdrawn"}
# summary column -> details name, for a transfer the summary has and the details do not (downloaded minutes apart)
SUMMARY_FALLBACK = {"ncaaId": "ncaa_id", "firstName": "first_name", "lastName": "last_name",
                    "academicYearString": "portal_year", "institutionName": "institution_name",
                    "conferenceName": "conference", "statusCode": "status_code", "statusDescription": "portal_status",
                    "initiatedDate": "date_entered", "updateTimestamp": "last_updated", "okToContact": "ok_to_contact",
                    "isReceivingAthleticAid": "receiving_aid", "isTransferGraduateStudent": "grad_transfer"}


def find_export(folder, code="MSO"):
    """(summary path, details path, snapshot date) of the newest export pair of one sport in a folder, or None."""
    folder = Path(folder)
    by_date = {}
    for kind, pattern in (("summary", f"ncaa_transfer_portal_D1_{code}_[0-9]*.csv"),
                          ("details", f"ncaa_transfer_portal_D1_{code}_details_[0-9]*.csv")):
        for path in folder.glob(pattern):
            m = DATE_IN_NAME.search(path.name)
            if m:
                by_date.setdefault(m.group(1), {})[kind] = path
    pairs = sorted(d for d, files in by_date.items() if len(files) == 2)
    if not pairs:
        return None
    day = pairs[-1]
    return by_date[day]["summary"], by_date[day]["details"], pd.Timestamp(day).date()


def combine_parts(parts, out_path):
    """Write details files the portal gave in parts as one CSV (same header, each transfer once, newest first)."""
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in parts]
    if len({tuple(f.columns) for f in frames}) != 1:
        raise ValueError("the detail parts do not share one header")
    whole = pd.concat(frames, ignore_index=True).drop_duplicates("Transfer ID", keep="first")
    whole = whole.iloc[pd.to_numeric(whole["Transfer ID"]).sort_values(ascending=False).index]
    whole.to_csv(out_path, index=False)
    return len(whole)


def flag(series):
    """'Y' / 'N' -> True / False; anything else ('-', blank) -> NA."""
    return series.map({"Y": True, "N": False}).astype("boolean")


def parse_date(series):
    """MM/DD/YYYY or YYYY-MM-DD (time ignored). Some portal dates have a two-digit year written as 00YY
    ('12/07/0026'): those are read as 20YY."""
    text = series.astype("string").str.strip().str.replace(r"/00(\d\d)\b", r"/20\1", regex=True)
    text = text.str.replace(r"^00(\d\d)-", r"20\1-", regex=True)
    out = pd.to_datetime(text, format="%m/%d/%Y", errors="coerce")
    iso = pd.to_datetime(text.str[:10], format="%Y-%m-%d", errors="coerce")
    return out.fillna(iso).dt.date


def parse_timestamp(series):
    text = series.astype("string").str.strip()
    us = pd.to_datetime(text, format="%m/%d/%Y %I:%M %p", errors="coerce")
    iso = pd.to_datetime(text, format="ISO8601", errors="coerce")
    return us.fillna(iso)


def read_export(summary_path, details_path, snapshot_date=None, code="MSO"):
    """One typed row per soccer transfer of one sport: every column of both files, renamed (DETAILS, SUMMARY)."""
    sport, gender = SPORTS[code]
    details = pd.read_csv(details_path, dtype=str, keep_default_na=False, na_values=[""])
    summary = pd.read_csv(summary_path, dtype=str, keep_default_na=False, na_values=[""])
    missing = (set(DETAILS) - set(details.columns)) | (set(SUMMARY) - set(summary.columns))
    if missing:
        raise ValueError(f"portal export is missing columns: {sorted(missing)}")
    frame = details[list(DETAILS)].rename(columns=DETAILS).merge(
        summary[list(SUMMARY)].rename(columns=SUMMARY), on="transfer_id", how="left", validate="one_to_one")
    only = summary[~summary["transferId"].isin(details["Transfer ID"])]
    if len(only):
        extra = only[list(SUMMARY) + [c for c in SUMMARY_FALLBACK if c not in SUMMARY]].rename(
            columns={**SUMMARY, **SUMMARY_FALLBACK})
        extra["date_entered"] = extra["date_entered"].str[:10]
        extra["last_updated"] = extra["last_updated"].str[:10]
        frame = pd.concat([frame, extra], ignore_index=True)
    # the men's details name the sport; the women's leave it blank, so the summary's sport list decides (and a row
    # with neither, in the details only, belongs to the export's sport)
    registered = frame["sports_registered"]
    blank = frame["sport"].isna()
    frame = frame[(frame["sport"] == sport) |
                  (blank & (registered.isna() | registered.fillna("").str.contains(sport, regex=False)))].copy()
    frame["sport"] = sport
    for c in frame.columns:
        if pd.api.types.is_string_dtype(frame[c]):
            frame[c] = frame[c].str.strip()
    frame["from_school"] = frame["from_school"].fillna(frame["institution_name"])
    frame["prior_exception"] = frame["prior_exception"].replace("-", pd.NA)
    for c in FLAGS:
        frame[c] = flag(frame[c])
    for c in DATES:
        frame[c] = parse_date(frame[c])
    for c in TIMESTAMPS:
        frame[c] = parse_timestamp(frame[c])
    for c in INTS:
        frame[c] = pd.to_numeric(frame[c], errors="coerce").astype("Int64")
    frame["status"] = frame["portal_status"].map(STATUS).fillna("portal")
    frame["gender"] = gender
    frame["sport_code"] = code
    if snapshot_date is None:
        m = DATE_IN_NAME.search(Path(details_path).name)
        snapshot_date = pd.Timestamp(m.group(1)).date() if m else None
    frame["snapshot_date"] = snapshot_date
    # a few notification dates are typos (1924, 2203): blank them; the raw tables keep the text as written
    latest = (pd.Timestamp(snapshot_date or pd.Timestamp.today()) + pd.DateOffset(years=1)).date()
    plausible = frame["notification_date"].map(lambda d: pd.isna(d) or EARLIEST <= d <= latest)
    frame.loc[~plausible, "notification_date"] = None
    return frame.reset_index(drop=True)


def org_names(frame):
    """NCAA org id -> school name, from the export's own outgoing schools (current name), then the hand-kept
    transfers/portal_org_names.csv for the other destinations (D2, D3, schools without the sport)."""
    own = (frame.dropna(subset=["from_org_id"])
           .sort_values("date_entered")
           .groupby("from_org_id")
           .agg(name=("institution_name", "last"), conference=("conference", "last"))
           .reset_index().rename(columns={"from_org_id": "org_id"}))
    own["division"] = "D1"
    own["source"] = "portal_export"
    if ORG_NAMES_CSV.exists():
        hand = pd.read_csv(ORG_NAMES_CSV, dtype={"org_id": "Int64"})
        hand = hand[~hand["org_id"].isin(own["org_id"])]
        hand["source"] = "hand"
        own = pd.concat([own, hand], ignore_index=True)
    own["org_id"] = own["org_id"].astype("Int64")
    return own[["org_id", "name", "division", "conference", "source"]]


def load(con, summary_path, details_path, code="MSO", say=print):
    """Upsert one sport's export into transfers.portal_transfers, keep verbatim copies of both files (one pair of raw
    tables per sport), rebuild ncaa_orgs. Returns the number of new transfers."""
    frame = read_export(summary_path, details_path, code=code)
    now = store.now()
    frame["first_seen"] = now
    frame["last_seen"] = now
    new = store.upsert(con, "portal_transfers", frame, ["transfer_id"], keep=("first_seen",))
    for name, path in ((f"portal_summary_raw_{code.lower()}", summary_path),
                       (f"portal_details_raw_{code.lower()}", details_path)):
        raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
        raw.columns = [c.strip() for c in raw.columns]
        store.write_table(con, raw, f"transfers.{name}", [raw.columns[0]])
    stored = con.execute("SELECT from_org_id, institution_name, conference, date_entered "
                         "FROM transfers.portal_transfers").df()
    store.write_table(con, org_names(stored), "transfers.ncaa_orgs", ["org_id"])
    unnamed = con.execute("""
        SELECT count(DISTINCT to_org_id), count(*) FROM transfers.portal_transfers p
        WHERE to_org_id IS NOT NULL AND to_org_id NOT IN (SELECT org_id FROM transfers.ncaa_orgs)""").fetchone()
    say(f"  {code}: {len(frame)} portal transfers in the export, {new} new; "
        f"{unnamed[1]} destinations at {unnamed[0]} unnamed orgs (add them to {ORG_NAMES_CSV.name})")
    return new


def load_folder(con, folder, say=print):
    """Load the newest export of each sport found in the folder. Returns the number of new transfers."""
    new = 0
    for code in SPORTS:
        found = find_export(folder, code)
        if found is None:
            say(f"  {code}: no export in {folder}")
            continue
        summary, details, day = found
        say(f"NCAA Transfer Portal export {code} {day} ...")
        new += load(con, summary, details, code=code, say=say)
    return new


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", default="data/transfer_portal")
    args = parser.parse_args(argv)
    con = store.connect()
    store.ensure_schema(con)
    load_folder(con, args.folder)


if __name__ == "__main__":
    sys.exit(main())
