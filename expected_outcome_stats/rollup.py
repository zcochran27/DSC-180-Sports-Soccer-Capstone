"""Expected-outcome stats on the term rollups (wyscout.player_term_stats, wyscout.team_term_stats).

Same approach as chance_origins/rollup.py: total_<stem> = sum of the match totals per (entity, year, term),
average_<stem> = summed total / the term row's exposure (the basis of every other average_ column), and
percent_* recomputed from the summed totals (never averaged across matches).

Two entry points:
  add_expected_outcome_stats(con, result, scope)   hook called by wyscout.rollup.run_scope, so every future
                                                   rollup carries the columns
  update_term_tables(con)                          fills the columns on the EXISTING term tables with UPDATE
                                                   (no other column touched; no rollup rebuild needed)
"""
import pandas as pd

from expected_outcome_stats import stats
from expected_outcome_stats.store import SCOPES

GROUP = "Expected Outcomes"
NOTE = ("Summed from per-match expected-outcome stats (expected_outcome_stats/, from wyscout.pass_completion_probs "
        "and wyscout.duel_outcome_probs).")
TERM_TABLES = {"player": "player_term_stats", "team": "team_term_stats"}


def _key(scope):
    return SCOPES[scope]["key"]


def sums_sql(scope, stems, include_friendlies=False):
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


def _have(con, table):
    return {r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema='wyscout' AND table_name=?",
        [table]).fetchall()}


def term_values(con, scope, keys_exposure, include_friendlies=False):
    """keys_exposure: key, year, term, exposure. Returns key, year, term + totals, averages, percents."""
    stems = SCOPES[scope]["stems"]
    have = _have(con, SCOPES[scope]["table"])
    stems = [s for s in stems if f"total_{s}" in have]
    if not stems:
        return None
    key = [_key(scope), "year", "term"]
    sums = con.execute(sums_sql(scope, stems, include_friendlies)).df()
    out = keys_exposure.merge(sums, on=key, how="left")
    exposure = pd.to_numeric(out["exposure"], errors="coerce")
    exposure = exposure.where(exposure > 0)
    averages = pd.DataFrame({f"average_{s}": out[f"total_{s}"] / exposure for s in stems}, index=out.index)
    out = pd.concat([out, averages, stats.percents(out, scope)], axis=1)
    return out.drop(columns="exposure")


def formula_rows(scope):
    rows = []
    base = {"scope": scope, "weight": None, "fit": None, "origin": "expected_outcomes", "groups": GROUP,
            "description": NOTE, "min_den": None}
    for s in SCOPES[scope]["stems"]:
        rows.append({**base, "stat_col": f"total_{s}", "method": "expected_outcome_match_sum",
                     "numerator": f"sum of match total_{s}", "denominator": None})
        rows.append({**base, "stat_col": f"average_{s}", "method": "per_exposure",
                     "numerator": f"total_{s}", "denominator": "exposure"})
    for p in SCOPES[scope]["percents"]:
        rows.append({**base, "stat_col": f"percent_{p}", "method": "expected_outcome_percent",
                     "numerator": "see expected_outcome_stats/stats.py", "denominator": None})
    return rows


def add_expected_outcome_stats(con, result, scope, include_friendlies=False):
    """Hook for wyscout.rollup.run_scope. Returns (result, stat_formulas rows)."""
    key = [_key(scope), "year", "term"]
    values = term_values(con, scope, result[key + ["exposure"]], include_friendlies)
    if values is None:
        print(f"{scope}: no expected-outcome stats in {SCOPES[scope]['table']} yet "
              "(run expected_outcome_stats.store.run_matches)")
        return result, []
    new = [c for c in values.columns if c not in key and c not in result.columns]
    result = result.merge(values[key + new], on=key, how="left")
    return result, formula_rows(scope)


def update_term_tables(con, include_friendlies=False):
    """Add and fill the columns on the existing term tables (UPDATE only). Returns rows updated per scope."""
    from wyscout import load as L
    from expected_outcome_stats.store import stat_columns

    counts = {}
    for scope, table in TERM_TABLES.items():
        key = [_key(scope), "year", "term"]
        for col in stat_columns(scope):
            con.execute(f'ALTER TABLE wyscout.{table} ADD COLUMN IF NOT EXISTS "{col}" DOUBLE')
        keys = con.execute(f"SELECT {', '.join(key)}, exposure FROM wyscout.{table}").df()
        values = term_values(con, scope, keys, include_friendlies)
        cols = [c for c in values.columns if c not in key]
        values[cols] = values[cols].astype("Float64")
        sets = ", ".join(f'"{c}" = s."{c}"' for c in cols)
        where = " AND ".join(f"t.{k} = s.{k}" for k in key)
        con.register("_xo_term", values)
        try:
            con.execute(f"UPDATE wyscout.{table} AS t SET {sets} FROM _xo_term AS s WHERE {where}")
        finally:
            con.unregister("_xo_term")
        L.upsert(con, "stat_formulas", pd.DataFrame(formula_rows(scope)))
        counts[scope] = len(values)
        print(f"{table}: {len(values):,} rows updated")
    return counts
