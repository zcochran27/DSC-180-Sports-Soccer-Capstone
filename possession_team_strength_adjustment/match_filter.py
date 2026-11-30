"""Which matches count as regular Fall-season games? One shared rule for Stage 1 and Stage 2.

On top of "Fall term, regular season, played" (from season_terms), we drop tournament matches:
  1. NCAA tournament: the "College Cup" competitions.
  2. Any match decided by a penalty shootout (duration = 'Penalties'): shootouts only happen in tournaments,
     regular-season games end as draws.
  3. Conference tournaments. They sit inside the conference competitions with no round label, so we use a
     date rule: a match in a conference competition on or after October 30 of the season's year is dropped.
     (Regular conference play fades out around Oct 27-29; the tournaments start about Oct 30.)
     Non-conference matches are always regular games and are kept.
This date rule is an approximation: it can drop a few real regular games played on or after Oct 30.

Both SQL fragments need these table aliases in the query:  ma = wyscout.matches,  c = wyscout.competitions,
t = wyscout.season_terms.

From a notebook:
    match_filter.count_excluded(con, "female")      # how many matches each rule removes
"""
import pandas as pd

TOURNAMENT_CUTOFF = "make_date(t.year, 10, 30)"       # conference matches on/after this date are dropped

IS_COLLEGE_CUP = "c.name LIKE '%College Cup%'"
IS_SHOOTOUT = "ma.duration = 'Penalties'"
IS_LATE_CONFERENCE = f"(c.name NOT LIKE '%Non-conference%' AND ma.date_utc >= {TOURNAMENT_CUTOFF})"

# add this to a WHERE clause (it starts with AND)
REGULAR_ONLY_SQL = f"AND NOT {IS_COLLEGE_CUP} AND NOT {IS_SHOOTOUT} AND NOT {IS_LATE_CONFERENCE}"


def count_excluded(con, gender):
    """Fall regular played matches for one gender, and how many each tournament rule removes (a match can
    be caught by several rules, so the rule columns can add up to more than the total removed)."""
    sql = f"""
        SELECT t.year,
               COUNT(*) AS matches,
               SUM(CASE WHEN {IS_COLLEGE_CUP} THEN 1 ELSE 0 END) AS college_cup,
               SUM(CASE WHEN {IS_SHOOTOUT} THEN 1 ELSE 0 END) AS shootout,
               SUM(CASE WHEN {IS_LATE_CONFERENCE} THEN 1 ELSE 0 END) AS late_conference,
               SUM(CASE WHEN {IS_COLLEGE_CUP} OR {IS_SHOOTOUT} OR {IS_LATE_CONFERENCE} THEN 1 ELSE 0 END) AS removed
        FROM wyscout.matches ma
        JOIN wyscout.season_terms t ON ma.season_id = t.season_id AND ma.comp_id = t.comp_id
        JOIN wyscout.competitions c ON c.comp_id = ma.comp_id
        WHERE t.term = 'Fall' AND t.kind = 'regular' AND ma.status = 'Played' AND c.gender = '{gender}'
        GROUP BY t.year ORDER BY t.year
    """
    table = con.execute(sql).df()
    table["kept"] = table["matches"] - table["removed"]
    return table
