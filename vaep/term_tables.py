"""Local player / team TERM tables of VAEP stats (Parquet), summed from the match tables.

  total_<stem>     sum of the match totals per (player or team, year, term)
  average_<stem>   total_<stem> / exposure_vaep   (per 90)
  exposure_vaep    summed exposure (tagged minutes / 90) of the matches that HAVE VAEP values
  exposure_term    all the term's matches: players = total_minutes_tagged / 90 of player_term_stats,
                   teams = team_term_stats.exposure
  vaep_exposure_share = exposure_vaep / exposure_term (coverage of the term by valued matches)
  phase columns    when the match tables have them (phase_stats.add_match_columns): total_<stem>_in_<phase>
                   and seconds_in_<phase> summed, average_ by exposure_vaep, team per10_ by the summed seconds

The per 90 uses exposure_vaep so that matches without VAEP values (no event data, or rejected by the
converter because its goals do not match the score) do not pull the rate down. Dividing by exposure_term
instead (the expected_outcome_stats convention) is total_<stem> / exposure_term.

MotherDuck is only READ (term exposure).

    term_tables.build(con)      -> vaep/outputs/oof/stats/{player,team}_term_vaep.parquet
"""
import pandas as pd

from vaep import match_tables, oof_scoring, phase_stats

TERM_TABLES = {"player": "player_term_stats", "team": "team_term_stats"}


def build(con, source=oof_scoring):
    """Term tables from the match tables of this value source (oof_scoring or final_values)."""
    folder = match_tables.out_dir(source)
    out = {}
    for scope, table in TERM_TABLES.items():
        key = match_tables.SCOPES[scope]["key"]
        stems = match_tables.SCOPES[scope]["stems"]
        matches = match_tables.load(scope, source)
        # one row per (id, year, term), so it joins wyscout.<scope>_term_stats; gender = that of most of its
        # matches (Wyscout has a few women's players in a men's match row with no minutes)
        group = [key, "year", "term"]
        totals = matches.groupby(group, as_index=False).agg(
            gender=("gender", lambda g: g.mode().iat[0]),
            matches_vaep=("match_id", "nunique"), exposure_vaep=("exposure", "sum"),
            **{f"total_{s}": (f"total_{s}", "sum") for s in stems})
        # Players: tagged minutes / 90 (the term table's `exposure` misses the ~30% of match rows whose
        # average_ inputs are empty, so it undercounts minutes). Teams: the term exposure.
        base = "total_minutes_tagged / 90.0" if scope == "player" else "exposure"
        terms = con.execute(f"SELECT {key}, year, term, {base} AS exposure_term FROM wyscout.{table}").df()
        totals = totals.merge(terms, on=[key, "year", "term"], how="left")
        exposure = totals["exposure_vaep"].where(totals["exposure_vaep"] > 0)
        for s in stems:
            totals[f"average_{s}"] = totals[f"total_{s}"] / exposure
        totals["vaep_exposure_share"] = totals["exposure_vaep"] / totals["exposure_term"]
        totals = totals[[key, "gender", "year", "term"] + ["matches_vaep", "exposure_vaep", "exposure_term", "vaep_exposure_share"]
                        + match_tables.stat_columns(scope)]
        if phase_stats.has_phase_columns(matches):
            # VAEP by phase of play (phase_stats.py): summed, then per 90 of exposure_vaep / per 10 phase min
            totals = phase_stats.term_columns(matches, totals, scope, key)
        totals.to_parquet(folder / f"{scope}_term_vaep.parquet", index=False)
        out[scope] = totals
        print(f"{scope}_term_vaep: {len(totals):,} rows")
    return out


def load(scope, source=oof_scoring):
    return pd.read_parquet(match_tables.out_dir(source) / f"{scope}_term_vaep.parquet")
