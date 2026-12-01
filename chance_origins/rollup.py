"""Add chance stats to the season rollup (team_term_stats / player_term_stats).

wyscout.rollup builds term rows from the API's season-stats endpoint, which has no chance columns. This sums
the match-level total_<stem> columns (written by store.py) per (entity, year, term) and joins them on, then
adds the per-90 average_<stem> = summed total / summed exposure - the same per-exposure basis rollup() uses
for every other average. Called from wyscout.rollup.run_scope before the derived stats, so the chance ratios
in wyscout/derived.py can use these totals.

If the player rollup is built from match rows (--source match), the totals are already summed there; only
missing columns are added.

Note: the term exposure comes from the season-stats rows, the chance totals from matches with event data. The
two cover nearly the same matches; season stats can include a few matches without events.
"""
import pandas as pd

from chance_origins.match_stats import PLAYER_STEMS, TEAM_STEMS

GROUP = "Chance Origins"
NOTE = "Summed from per-match chance stats (chance_origins/); average_ = total / exposure."


def _sums_sql(scope, stems, include_friendlies):
    kinds = "('regular','friendly')" if include_friendlies else "('regular')"
    sums = ", ".join(f"sum(s.total_{s}) AS total_{s}" for s in stems)
    if scope == "player":
        return f"""SELECT s.player_id, t.year, t.term, {sums}
                   FROM wyscout.player_match_stats s
                   JOIN wyscout.season_terms t ON t.season_id = s.season_id AND t.comp_id = s.comp_id
                   WHERE t.kind IN {kinds} AND t.term <> 'Unknown' AND s.player_id IS NOT NULL
                   GROUP BY ALL"""
    return f"""SELECT s.team_id, t.year, t.term, {sums}
               FROM wyscout.team_match_stats s
               JOIN wyscout.matches x ON x.match_id = s.match_id
               JOIN wyscout.season_terms t ON t.season_id = x.season_id
               WHERE t.kind IN {kinds} AND t.term <> 'Unknown'
               GROUP BY ALL"""


def add_chance_stats(con, result, scope, include_friendlies=False):
    """Join summed chance totals and their per-90 averages onto a rolled-up table.
    Returns (result, stat_formulas rows). Does nothing if the chance columns are not in the database yet."""
    key = "player_id" if scope == "player" else "team_id"
    table = "player_match_stats" if scope == "player" else "team_match_stats"
    stems = PLAYER_STEMS if scope == "player" else TEAM_STEMS
    have = {r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema='wyscout' AND table_name=?",
        [table]).fetchall()}
    stems = [s for s in stems if f"total_{s}" in have]
    if not stems:
        print(f"{scope}: no chance stats in {table} yet (run chance_origins.store.run_matches)")
        return result, []
    missing = [s for s in stems if f"total_{s}" not in result.columns]
    if missing:
        sums = con.execute(_sums_sql(scope, missing, include_friendlies)).df()
        result = result.merge(sums, on=[key, "year", "term"], how="left")
    exposure = result["exposure"].where(result["exposure"] > 0)
    new = {f"average_{s}": result[f"total_{s}"] / exposure for s in stems if f"average_{s}" not in result.columns}
    if new:
        result = pd.concat([result, pd.DataFrame(new, index=result.index)], axis=1)
    rows = []
    for s in stems:
        base = {"scope": scope, "weight": None, "fit": None, "origin": "chances", "groups": GROUP,
                "description": NOTE, "min_den": None}
        rows.append({**base, "stat_col": f"total_{s}", "method": "chance_match_sum",
                     "numerator": f"sum of match total_{s}", "denominator": None})
        rows.append({**base, "stat_col": f"average_{s}", "method": "per_exposure",
                     "numerator": f"total_{s}", "denominator": "exposure"})
    return result, rows
