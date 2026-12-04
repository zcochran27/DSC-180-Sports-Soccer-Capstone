"""Step 1: the match-level data and the context adjustment of counts and VAEP.

  load_match_rows(con)          every Fall player-match 2021+ (minutes > 0) from MotherDuck: raw totals of every
                                gold stem (stat_list.ALL_STEMS), VAEP columns, position, minutes, start flag
  model_table(gender, rows)     the Poisson model's v2 table (outfield, 15+ min, regular season, with context)
                                plus the chance and VAEP columns joined from `rows` (no re-export, so the
                                context and the existing fits stay identical)
  fit_new_stats(table, gender)  Poisson rate model fits for stat_list.POISSON_NEW (45-minute cohort)
  fit_vaep(table, gender)       VAEP linear model fits (vaep_linear.py, same cohort and split)
  adjust_model_rows(table, g)   raw + adjusted values of every adjusted stem for the v2 rows of 2021-2026
  build_match_table(rows, adj)  every Fall player-match row with <stem> (raw) and <stem>_adj; rows the models
                                cannot adjust keep raw values, with adjust_reason saying why
"""
from pathlib import Path

import numpy as np
import pandas as pd

from gold_stats import stat_list as sl
from gold_stats import vaep_linear
from low_minute_player_analysis import common
from possession_team_strength_adjustment import data as pdata
from possession_team_strength_adjustment import poisson_rate_model as prm
from possession_team_strength_adjustment import within_season as ws
from possession_team_strength_adjustment.stats import STATS

RESULTS = Path(__file__).parent / "results"
NEW_ROOT = RESULTS / "poisson_new_45min"
VAEP_ROOT = RESULTS / "vaep_linear_45min"
ADJUSTED_DIR = RESULTS / "adjusted"
YEARS_ALL = (2021, 2026)
KEYS = ["match_id", "player_id"]


def _base_sql():
    base = [s for s in sl.ALL_STEMS if s not in sl.VAEP_COLUMNS and s != "xpass_risk_sum"]
    stat_sql = ",\n               ".join(f"m.total_{s} AS {s}" for s in base)
    vaep_sql = ",\n               ".join(f"v.total_{s} AS {s}" for s in sl.VAEP_COLUMNS)
    return f"""
        SELECT m.match_id, m.player_id, m.team_id, t.year, t.term, c.gender, ma.date_utc, m.position_code,
               m.total_minutes_on_field AS minutes, m.total_matches_in_start AS started,
               {stat_sql},
               m.percent_xpass_mean_risk / 100.0 * m.total_xpass_passes AS xpass_risk_sum,
               {vaep_sql}
        FROM wyscout.player_match_stats m
        JOIN wyscout.season_terms t ON m.season_id = t.season_id AND m.comp_id = t.comp_id
        JOIN wyscout.competitions c ON c.comp_id = m.comp_id
        JOIN wyscout.matches ma ON ma.match_id = m.match_id
        LEFT JOIN wyscout.player_match_vaep_stats v ON v.match_id = m.match_id AND v.player_id = m.player_id
        WHERE t.term = 'Fall' AND t.year >= {YEARS_ALL[0]} AND m.total_minutes_on_field > 0
    """


def load_match_rows(con):
    rows = con.execute(_base_sql()).df()
    rows[KEYS] = rows[KEYS].astype("int64")
    rows["team_id"] = rows["team_id"].astype("Int64")      # 110 rows have no team
    if rows.duplicated(KEYS).any():
        raise ValueError("player_match_stats has duplicate (match_id, player_id) rows")
    return rows


def model_table(gender, rows):
    """v2 table + the chance / VAEP columns it does not hold."""
    table = pdata.load_table(gender)
    extra = rows[KEYS + sl.CHANCE + sl.VAEP_COLUMNS]
    table = table.merge(extra, on=KEYS, how="left", validate="one_to_one")
    return table


def fit_new_stats(table, gender, n_boot=1000):
    """Poisson rate model for the chance stats and the VAEP phase action counts (fits + test-fold evaluation)."""
    return ws.run_all(table, gender, stats=sl.POISSON_NEW, output_root=NEW_ROOT, n_boot=n_boot,
                      combined=False, min_minutes=ws.MIN_MINUTES_45)


def fit_vaep(table, gender):
    return vaep_linear.run_all(table, gender, sl.VAEP_LINEAR, VAEP_ROOT)


def adjust_model_rows(table, gender):
    """Raw and adjusted values of every adjusted stem for the v2 rows of 2021-2026 (index = table index).
    Existing stems: the v4 45-minute fits (all 93 stats are run so accuracy pairs and caps work as before)."""
    v4, _ = ws.build_adjusted_table_v4(
        table, gender, STATS, v3_root=ws.OUTPUT_ROOT_45, output_root=ws.OUTPUT_ROOT_V4_45,
        min_minutes=ws.MIN_MINUTES_45, years=YEARS_ALL, output_path=ADJUSTED_DIR / f"v4_{gender}.parquet")
    rows = table[table.year.between(*YEARS_ALL)]
    columns = {}
    for stat in sl.POISSON_EXISTING:
        columns[f"{stat}_adj"] = v4[f"{stat}_adj"]
    for stat in sl.POISSON_NEW:
        path = NEW_ROOT / gender / stat / "poisson_rate_model.json"
        raw = rows[stat].astype(float)
        columns[f"{stat}_adj"] = (prm.adjust(rows, stat, prm.load_fit(path)).where(raw.notna()).fillna(raw)
                                  if path.exists() else raw)
    for stat in sl.VAEP_LINEAR:
        columns[f"{stat}_adj"] = vaep_linear.adjust(rows, stat, vaep_linear.load(VAEP_ROOT, gender, stat))
    # raw values as the models saw them (checked against MotherDuck in the validation step)
    for stat in sl.ADJUSTED:
        columns[f"{stat}_model_raw"] = rows[stat].astype(float)
    columns["group"] = rows["group"]
    return pd.concat([rows[KEYS], pd.DataFrame(columns, index=rows.index)], axis=1)


def _reason(rows, model_keys, model_matches):
    """Why a row has no model adjustment."""
    in_model = pd.MultiIndex.from_frame(rows[KEYS]).isin(model_keys)
    reason = np.where(in_model, "adjusted",
             np.where(rows.position_code.eq("gk"), "goalkeeper",
             np.where(rows.minutes < 15, "under_15_minutes",
             np.where(~rows.match_id.isin(model_matches), "excluded_match", "excluded_row"))))
    return pd.Series(reason, index=rows.index)


def build_match_table(rows, adjusted):
    """Every Fall player-match row: keys, minutes, raw <stem> for every gold stem, <stem>_adj for the adjusted
    stems (raw where the row is not adjustable or a value could not be adjusted), adjusted / adjust_reason."""
    adjusted = pd.concat(adjusted, ignore_index=True)
    model_keys = pd.MultiIndex.from_frame(adjusted[KEYS])
    out = rows.copy()
    out["adjust_reason"] = _reason(out, model_keys, set(adjusted.match_id))
    out["adjusted"] = out["adjust_reason"].eq("adjusted")
    adj_cols = [f"{s}_adj" for s in sl.ADJUSTED]
    out["match_group"] = out.position_code.map(common.TACTICAL_MAPPING)     # position group of this match
    out = out.merge(adjusted[KEYS + adj_cols], on=KEYS, how="left", validate="one_to_one")
    for stem in sl.ADJUSTED:
        out[f"{stem}_adj"] = out[f"{stem}_adj"].where(out[f"{stem}_adj"].notna(), out[stem])
    return out


def check_match_table(table, rows, adjusted):
    """Validation numbers for the gate: row counts, raw equality with the model rows, adjusted share by year,
    part <= whole after adjustment, and the size of the adjustment (adjusted / raw season totals)."""
    adjusted = pd.concat(adjusted, ignore_index=True)
    joined = adjusted.merge(rows[KEYS + sl.ADJUSTED], on=KEYS, how="left")
    raw_mismatch = {s: int((~np.isclose(joined[f"{s}_model_raw"], joined[s], equal_nan=True, atol=1e-6)).sum())
                    for s in sl.ADJUSTED}
    pairs = [("successful_progressive_passes", "progressive_passes"), ("successful_long_passes", "long_passes"),
             ("successful_passes_to_final_third", "passes_to_final_third"), ("successful_dribbles", "dribbles"),
             ("defensive_duels_won", "defensive_duels"), ("aerial_duels_won", "aerial_duels"),
             ("successful_crosses", "crosses"), ("shots_on_target", "shots"), ("goals", "shots")]
    part_over = {p: int((table[f"{p}_adj"] > table[f"{w}_adj"] + 1e-9).sum()) for p, w in pairs}
    ratio = {s: float(table[f"{s}_adj"].sum() / table[s].sum()) if table[s].sum() else np.nan
             for s in sl.ADJUSTED if s in table}
    return {
        "rows": len(table), "unique_keys": not table.duplicated(KEYS).any(),
        "adjust_reason": table.adjust_reason.value_counts().to_dict(),
        "adjusted_share_by_year": table.groupby("year").adjusted.mean().round(3).to_dict(),
        "raw_mismatch_model_vs_motherduck": {k: v for k, v in raw_mismatch.items() if v},
        "part_over_whole_after_adjustment": part_over,
        "adjusted_over_raw_total": ratio,
    }
