"""Step 3: the gold player-season table (one row per player_id, year, term = 'Fall').

Rows: player-seasons 2021+ kept by audit_counts.assign_groups (main group = most minutes) with >= 150 minutes.
Per stem and combined stat, three per-90 layers:
    raw_<stat>_p90     observed, all Fall games
    adj_<stat>_p90     context-adjusted totals (Poisson / VAEP linear; unadjusted stems = raw)
    final_<stat>_p90   ridge estimate for 150-750 minute seasons (was_reconstructed), else adj
Per rate (stat_list.RATES): raw_<rate>, adj_<rate>, final_<rate>, rebuilt from that layer's per-90 volumes
(NaN when the season total of the denominator is below the rate's minimum).
"""
import numpy as np
import pandas as pd

from gold_stats import minutes_model as mm
from gold_stats import stat_list as sl
from low_minute_player_analysis import rate_rebuild

KEYS = ["player_id", "year"]
# player-seasons removed by the user (2026-12-03): implausible minutes (3,409 in 18 matches)
EXCLUDE = [(476243, 2021)]
BANDS = [150, 375, 750.0001, 900, np.inf]
BAND_LABELS = ["150-375", "375-750", "750-900", "900+"]


def add_combined(p90):
    out = p90.copy()
    for name, terms in sl.COMBINED.items():
        out[name] = sum(c * p90[s] for c, s in terms)
    return out


def season_info(rows):
    """Minutes, matches, starts, main team and VAEP coverage per player-season."""
    info = rows.groupby(KEYS).agg(gender=("player_gender", "first"), group=("group", "first"),
                                  minutes=("minutes", "sum"), matches=("minutes", "size"),
                                  matches_in_start=("started", "sum"))
    team_minutes = rows.groupby(KEYS + ["team_id"])["minutes"].sum().reset_index()
    main_team = (team_minutes.sort_values(["minutes", "team_id"]).drop_duplicates(KEYS, keep="last")
                 .set_index(KEYS)["team_id"])
    info["team_id"] = main_team
    vaep_minutes = rows["minutes"].where(rows["vaep"].notna(), 0).groupby([rows[k] for k in KEYS]).sum()
    info["vaep_minutes_share"] = vaep_minutes / info["minutes"]
    info["percent_starter_rate"] = 100 * info["matches_in_start"] / info["matches"]
    info["minutes_per_appearance"] = info["minutes"] / info["matches"]
    return info


def build(match_table, keep, estimates):
    """The gold table. estimates = minutes_model.apply(...) (index player_id, year)."""
    rows = mm.season_rows(match_table, keep)
    info = season_info(rows)
    info = info[info["minutes"] >= mm.MIN_MINUTES]
    info = info.drop(index=[k for k in EXCLUDE if k in info.index])
    info["was_reconstructed"] = info["minutes"] <= mm.MAX_MINUTES
    info["minutes_band"] = pd.cut(info["minutes"], BANDS, right=False, labels=BAND_LABELS).astype(str)
    info.insert(0, "term", "Fall")

    raw = mm.season_p90(rows, "raw").loc[info.index]
    adj = mm.season_p90(rows, "adj").loc[info.index]
    final = adj.copy()
    rec = info.index[info["was_reconstructed"]]
    est = estimates.reindex(rec)
    final.loc[rec, est.columns] = est.to_numpy()
    # stems a group's ridge did not use (e.g. GK stats for outfield players, no variance) keep the adjusted value
    final = final.where(final.notna(), adj)

    blocks = [info]
    for layer, p90 in (("raw", raw), ("adj", adj), ("final", final)):
        full = add_combined(p90)
        blocks.append(full.add_prefix(f"{layer}_").add_suffix("_p90"))
        rates = rate_rebuild.rebuild_rates(full, sl.RATES, info["minutes"])
        blocks.append(rates.add_prefix(f"{layer}_"))
    return pd.concat(blocks, axis=1).reset_index()


def check(gold, keep):
    """Validation numbers for the gate."""
    final_cols = [c for c in gold.columns if c.startswith("final_") and c.endswith("_p90")]
    observed = gold[~gold["was_reconstructed"]]
    same = all(np.allclose(observed[c], observed["adj_" + c[len("final_"):]], equal_nan=True) for c in final_cols)
    nonneg = [c for c in final_cols if c[len("final_"):-len("_p90")] in sl.ALL_STEMS
              and c[len("final_"):-len("_p90")] not in sl.SIGNED]
    return {
        "rows": len(gold), "unique_keys": not gold.duplicated(KEYS).any(),
        "min_minutes": float(gold["minutes"].min()),
        "rows_by_band": gold["minutes_band"].value_counts().to_dict(),
        "rows_by_year": gold["year"].value_counts().sort_index().to_dict(),
        "kept_player_seasons_with_150_plus": int((keep["minutes"] >= mm.MIN_MINUTES).sum()),
        "final_equals_adj_when_observed": bool(same),
        "negative_final_counts": int((gold[nonneg] < -1e-9).sum().sum()),
        "columns": gold.shape[1],
    }


def compare_player(gold, player_id, year, stems):
    """raw / adj / final side by side for one player-season (spot checks)."""
    row = gold[(gold.player_id == player_id) & (gold.year == year)].iloc[0]
    return pd.DataFrame({layer: [row[f"{layer}_{s}" + ("" if s in {r['name'] for r in sl.RATES} else "_p90")]
                                 for s in stems] for layer in ("raw", "adj", "final")}, index=stems)
