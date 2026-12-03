"""Local player / team TERM tables of VAEP stats (Parquet), summed from the match tables.

  total_<stem>     sum of the match totals per (player or team, year, term)
  average_<stem>   total_<stem> / exposure_vaep   (per 90)
  exposure_vaep    summed exposure (tagged minutes / 90) of the matches that HAVE VAEP values
  exposure_term    all the term's matches: players = total_minutes_tagged / 90 of player_term_stats,
                   teams = team_term_stats.exposure
  vaep_exposure_share = exposure_vaep / exposure_term (coverage of the term by valued matches)

The per 90 uses exposure_vaep so that matches without VAEP values (no event data, or rejected by the
converter because its goals do not match the score) do not pull the rate down. Dividing by exposure_term
instead (the expected_outcome_stats convention) is total_<stem> / exposure_term.

MotherDuck is only READ (term exposure).

    term_tables.build(con)      -> vaep/outputs/oof/stats/{player,team}_term_vaep.parquet
"""
import pandas as pd

from vaep import match_tables

OUT = match_tables.OUT
TERM_TABLES = {"player": "player_term_stats", "team": "team_term_stats"}


def build(con):
    out = {}
    for scope, table in TERM_TABLES.items():
        key = match_tables.SCOPES[scope]["key"]
        stems = match_tables.SCOPES[scope]["stems"]
        matches = match_tables.load(scope)
        group = [key, "year", "term"]
        totals = matches.groupby(group, as_index=False).agg(
            matches_vaep=("match_id", "nunique"), exposure_vaep=("exposure", "sum"),
            **{f"total_{s}": (f"total_{s}", "sum") for s in stems})
        # Players: tagged minutes / 90 (the term table's `exposure` misses the ~30% of match rows whose
        # average_ inputs are empty, so it undercounts minutes). Teams: the term exposure.
        base = "total_minutes_tagged / 90.0" if scope == "player" else "exposure"
        terms = con.execute(f"SELECT {key}, year, term, {base} AS exposure_term FROM wyscout.{table} "
                            "WHERE year >= 2021").df()
        totals = totals.merge(terms, on=group, how="left")
        exposure = totals["exposure_vaep"].where(totals["exposure_vaep"] > 0)
        for s in stems:
            totals[f"average_{s}"] = totals[f"total_{s}"] / exposure
        totals["vaep_exposure_share"] = totals["exposure_vaep"] / totals["exposure_term"]
        totals = totals[group + ["matches_vaep", "exposure_vaep", "exposure_term", "vaep_exposure_share"]
                        + match_tables.stat_columns(scope)]
        totals.to_parquet(OUT / f"{scope}_term_vaep.parquet", index=False)
        out[scope] = totals
        print(f"{scope}_term_vaep: {len(totals):,} rows")
    return out


def load(scope):
    return pd.read_parquet(OUT / f"{scope}_term_vaep.parquet")
