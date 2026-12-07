"""Compare our team rankings with published men's D1 rankings (NCAA RPI and Shortlistr).

    table, summary = compare("elo_sqrt", "2026-11-03", 2026, ref="rpi")

The RPI is from https://www.ncaa.com/rankings/soccer-men/d1/ncaa-mens-soccer-rpi (games through
Nov. 3, 2026). Both files are saved in ratings/reference/. Our ratings only use matches up to
`as_of`. School names are matched to Wyscout team names; schools that cannot be matched are
listed in the table (team_id is empty).
"""
from pathlib import Path

import pandas as pd
from scipy.stats import kendalltau, spearmanr

from ratings.data import connect, load_matches
from ratings.matchup import fit_model, rankings
from transfers.schools import ABBREVIATIONS, ALIASES, match_teams, normalize  # noqa: F401 (re-exported)

REFERENCE_DIR = Path(__file__).parent / "reference"
REFERENCES = {  # name -> csv file with columns: rank, school
    "rpi": REFERENCE_DIR / "ncaa_rpi_men_2026-11-03.csv",
    "shortlistr": REFERENCE_DIR / "shortlistr_men_2026fall.csv",
}


def compare(model_name, as_of, year, matches=None, con=None, ref="rpi"):
    """Rank teams with `model_name` using matches up to `as_of` and compare with the reference.

    Returns (table of reference rank vs our rank, dict of summary numbers).
    """
    matches = load_matches("male") if matches is None else matches
    matches = matches[matches["date"] <= pd.Timestamp(as_of) + pd.Timedelta(days=1)].reset_index(drop=True)
    con = con or connect()

    # Teams that played this season, with how many matches they played (used to break name ties).
    this_year = matches[matches["year"] == year]
    played = pd.concat([this_year["home"], this_year["away"]]).value_counts()
    teams = con.execute("SELECT team_id, name FROM wyscout.teams WHERE gender = 'male'").df()
    teams = teams[teams["team_id"].isin(played.index)]
    teams = teams.assign(played=teams["team_id"].map(played))

    reference = pd.read_csv(REFERENCES[ref])
    reference["team_id"] = reference["school"].map(match_teams(reference["school"].tolist(), teams))

    model, _, _ = fit_model("male", model_name, matches)
    ours = rankings(model, matches, {}, year)
    ours["model_rank"] = range(1, len(ours) + 1)

    table = reference.merge(ours[["team_id", "strength", "model_rank"]], on="team_id", how="left")
    found = table.dropna(subset=["model_rank"])
    top10_ref = set(found.nsmallest(10, "rank")["team_id"])
    top10_ours = set(found.nsmallest(10, "model_rank")["team_id"])
    top25_ref = set(found.nsmallest(25, "rank")["team_id"])
    top25_ours = set(found.nsmallest(25, "model_rank")["team_id"])
    summary = {
        "ref": ref,
        "model": model_name,
        "ref_teams": len(reference),
        "matched": len(found),
        "spearman": spearmanr(found["rank"], found["model_rank"])[0],
        "kendall": kendalltau(found["rank"], found["model_rank"])[0],
        "top10_overlap": len(top10_ref & top10_ours),
        "top25_overlap": len(top25_ref & top25_ours),
        "mean_abs_rank_diff": (found["rank"] - found["model_rank"]).abs().mean(),
    }
    return table, summary

