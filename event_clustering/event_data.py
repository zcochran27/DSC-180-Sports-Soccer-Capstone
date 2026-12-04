"""Load the events we cluster: shots, defensive / offensive / aerial duels and open-play passes.

Rules (agreed with the user):
  - seasons 2021-2025, Fall regular season, tournament matches removed (match_filter.py)
  - men and women loaded separately
  - the position is the RAW label Wyscout puts on each event (events.player_position, e.g. LB, RCMF, SS);
    it is only mapped to a position group to decide which clustering the event belongs to
  - GK events and events with no / unknown position are dropped
  - passes: type_primary = 'pass' only (open play), passes with no end location or an end of (0, 0) dropped

From a notebook:
    con = common.connect()
    passes = event_data.load_events(con, "female", "pass")       # reads the parquet cache if it exists
    event_data.coverage_table(con)                               # rows kept / dropped per group
"""
from pathlib import Path

import numpy as np
import pandas as pd

from low_minute_player_analysis import common
from possession_team_strength_adjustment import match_filter

RESULTS_DIR = Path(__file__).parent / "results"
CACHE_DIR = RESULTS_DIR / "events"
YEARS = (2021, 2025)
GENDERS = ["female", "male"]

# Raw event position label (uppercase in the events table) -> position group.
# Same groups as the rest of the project, plus SS (second striker) -> Center Forwards.
POSITION_GROUPS = {code.upper(): group for code, group in common.TACTICAL_MAPPING.items()}
POSITION_GROUPS["SS"] = "Center Forwards"
OUTFIELD_GROUPS = [g for g in dict.fromkeys(POSITION_GROUPS.values()) if g != "GK"]

# One entry per event type: the SQL condition that picks the events, and the extra columns we need.
PASS_COLUMNS = ["e.pass_end_location_x AS end_x", "e.pass_end_location_y AS end_y",
                "e.pass_length", "e.pass_angle", "e.pass_height", "e.pass_accurate"]
EVENT_TYPES = {
    "shot": {"where": "e.type_primary = 'shot'",
             "columns": ["e.shot_xg", "e.shot_body_part", "e.shot_is_goal"]},
    "defensive_duel": {"where": "e.ground_duel_duel_type = 'defensive_duel'", "columns": []},
    "offensive_duel": {"where": "list_contains(e.type_secondary, 'offensive_duel')",   # includes dribbles
                       "columns": ["e.ground_duel_duel_type"]},
    "aerial_duel": {"where": "list_contains(e.type_secondary, 'aerial_duel')", "columns": []},
    "pass": {"where": "e.type_primary = 'pass'", "columns": PASS_COLUMNS},
}


def _sql(gender, event_type, years):
    spec = EVENT_TYPES[event_type]
    extra = "".join(", " + c for c in spec["columns"])
    return f"""
        SELECT e.match_id, e.event_id, e.player_id, e.team_id, t.year,
               e.player_position AS position, e.loc_x AS x, e.loc_y AS y {extra}
        FROM wyscout.events e
        JOIN wyscout.matches ma ON e.match_id = ma.match_id
        JOIN wyscout.season_terms t ON ma.season_id = t.season_id AND ma.comp_id = t.comp_id
        JOIN wyscout.competitions c ON c.comp_id = ma.comp_id
        WHERE t.term = 'Fall' AND t.kind = 'regular' AND ma.status = 'Played'
          AND c.gender = '{gender}' AND t.year BETWEEN {years[0]} AND {years[1]}
          AND {spec["where"]}
          {match_filter.REGULAR_ONLY_SQL}
    """


def clean_events(df, event_type):
    """Add the position group and drop rows we cannot use. Returns (clean table, dict of drop counts)."""
    drops = {"loaded": len(df)}
    df = df.copy()
    df["group"] = df["position"].map(POSITION_GROUPS)
    keep = df["group"].notna()
    drops["no_or_unknown_position"] = int((~keep).sum())
    is_gk = df["group"].eq("GK")
    drops["goalkeeper"] = int(is_gk.sum())
    keep &= ~is_gk
    no_loc = df["x"].isna() | df["y"].isna()
    drops["no_location"] = int((keep & no_loc).sum())
    keep &= ~no_loc
    if event_type == "pass":
        bad_end = df["end_x"].isna() | df["end_y"].isna() | ((df["end_x"] == 0) & (df["end_y"] == 0))
        drops["no_or_zero_end_location"] = int((keep & bad_end).sum())
        keep &= ~bad_end
        bad_shape = df["pass_length"].isna() | df["pass_angle"].isna()
        drops["no_length_or_angle"] = int((keep & bad_shape).sum())
        keep &= ~bad_shape
    df = df[keep].reset_index(drop=True)
    if event_type == "pass":
        # Height: NULL = ground (checked: avg length 16.9m, almost no long-pass tags). User choice:
        # ground vs high only, so 'low' (crosses) -> ground and 'blocked' (crosses) -> high.
        df["is_high"] = df["pass_height"].isin(["high", "blocked"]).astype(np.int8)
    df["group"] = df["group"].astype("category")
    df["position"] = df["position"].astype("category")
    drops["kept"] = len(df)
    return df, drops


def years_suffix(years=YEARS):
    """'' for the default years, else e.g. '_2026' or '_2026_2027' (other years get their own cache files)."""
    years = tuple(years)
    if years == tuple(YEARS):
        return ""
    return f"_{years[0]}" if years[0] == years[1] else f"_{years[0]}_{years[1]}"


def cache_path(gender, event_type, years=YEARS):
    return CACHE_DIR / f"{gender}_{event_type}{years_suffix(years)}.parquet"


def load_events(con, gender, event_type, years=YEARS, refresh=False):
    """Clean events of one type for one gender. Reads the parquet cache unless refresh=True or it is missing
    (con may be None when the cache exists)."""
    if gender not in GENDERS or event_type not in EVENT_TYPES:
        raise ValueError(f"gender must be one of {GENDERS}, event_type one of {list(EVENT_TYPES)}")
    path = cache_path(gender, event_type, years)
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    raw = con.execute(_sql(gender, event_type, years)).df()
    df, drops = clean_events(raw, event_type)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    pd.DataFrame([drops]).assign(gender=gender, event_type=event_type).to_csv(
        path.with_suffix(".drops.csv"), index=False)
    return df


def build_all(con, refresh=False):
    """Load and cache every gender x event type (the slow step: ~25M rows in total)."""
    for gender in GENDERS:
        for event_type in EVENT_TYPES:
            df = load_events(con, gender, event_type, refresh=refresh)
            print(f"{gender:6s} {event_type:15s} {len(df):>10,d} rows")


def drop_table():
    """The drop counts saved next to each cache file, as one table."""
    files = sorted(CACHE_DIR.glob("*.drops.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def coverage_table():
    """Rows per gender x event type x position group (from the cache)."""
    rows = []
    for gender in GENDERS:
        for event_type in EVENT_TYPES:
            path = cache_path(gender, event_type)
            if not path.exists():
                continue
            counts = pd.read_parquet(path, columns=["group"])["group"].value_counts()
            for group, n in counts.items():
                rows.append({"gender": gender, "event_type": event_type, "group": group, "rows": int(n)})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.pivot_table(index=["gender", "group"], columns="event_type", values="rows",
                             aggfunc="sum", observed=True).reset_index()


def subset(df, group):
    """Events of one position group."""
    return df[df["group"] == group].reset_index(drop=True)
