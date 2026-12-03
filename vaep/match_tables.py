"""Local player / team MATCH tables of VAEP stats (Parquet; nothing is written to MotherDuck).

Same conventions as expected_outcome_stats/store.py:
  - every stat-table row (wyscout.player_match_stats / team_match_stats) of a valued match gets a value:
    totals are 0 when the player had no credited action
  - average_<stem> = total_<stem> / the row's exposure (tagged minutes / 90), the basis of every other
    average_ column (chance_origins.match_stats.row_exposure); NULL when the row has no exposure

MotherDuck is only READ (stat rows + exposure inputs).

    from low_minute_player_analysis import common
    con = common.connect()
    match_tables.build(con)      -> vaep/outputs/oof/stats/{player,team}_match_vaep.parquet
"""
import json

import pandas as pd

from chance_origins.match_stats import row_exposure
from chance_origins.store import stat_rows
from vaep import oof_scoring, player_team_stats

def out_dir(source=oof_scoring):
    return source.DATA / "stats"

SCOPES = {"player": {"key": "player_id", "stems": player_team_stats.PLAYER_STEMS},
          "team": {"key": "team_id", "stems": player_team_stats.TEAM_STEMS}}


def stat_columns(scope):
    return [f"{p}{s}" for s in SCOPES[scope]["stems"] for p in ("total_", "average_")]


def raw_identities(season, source=oof_scoring):
    """match_id, event_id, team_id, player_id of the season's source export (for the duel mirror)."""
    cols = ["match_id", "event_id", "team_id", "player_id"]
    return pd.read_parquet(source.raw_events_file(season), columns=cols)


def season_totals(season, source=oof_scoring):
    """(player totals, team totals) for one season, keys as strings.

    source: the module whose action values are used: oof_scoring (our out-of-fold run) or final_values
    (Aarav's final_310 values)."""
    values = source.load_values([season])
    games = source.season_games(season)
    player = player_team_stats.player_match_totals(values, raw_identities(season, source))
    team = player_team_stats.team_match_totals(values, games)
    return player, team


def complete(rows, totals, scope):
    """Every stat row of the valued matches + total_ (0 when missing) and average_ (per 90)."""
    key = ["match_id", SCOPES[scope]["key"]]
    stems = SCOPES[scope]["stems"]
    cols = [f"total_{s}" for s in stems]
    totals = totals.rename(columns={"game_id": "match_id"})
    totals[key] = totals[key].astype("int64")
    out = rows[key].merge(totals[key + cols], on=key, how="left")
    out[cols] = out[cols].fillna(0.0)
    exposure = row_exposure(rows, scope).to_numpy()
    for s in stems:
        out[f"average_{s}"] = out[f"total_{s}"].to_numpy() / exposure
    out["exposure"] = exposure
    without_row = totals[key].merge(rows[key], on=key, how="left", indicator=True)
    missing = without_row[without_row["_merge"] == "left_only"]
    return out[key + ["exposure"] + stat_columns(scope)], missing


def build(con, seasons=None, batch_size=1000, source=oof_scoring):
    """Build and save the player / team match tables for the valued seasons. Returns a summary dict."""
    out = out_dir(source)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"player": [], "team": []}
    summary = {}
    for season in seasons or source.seasons():
        player, team = season_totals(season, source)
        gender, year, term = source.season_parts(season)
        match_ids = sorted({int(m) for m in team["game_id"]})
        info = {"matches": len(match_ids)}
        for scope, totals in (("player", player), ("team", team)):
            rows = pd.concat([stat_rows(con, scope, match_ids[i:i + batch_size])
                              for i in range(0, len(match_ids), batch_size)], ignore_index=True)
            done, missing = complete(rows, totals, scope)
            done.insert(2, "gender", gender)
            done.insert(3, "year", year)
            done.insert(4, "term", term)
            tables[scope].append(done)
            info[f"{scope}_rows"] = len(done)
            info[f"{scope}_credited_without_stat_row"] = len(missing)
            info[f"{scope}_matches_without_stat_rows"] = len(set(match_ids) - set(rows["match_id"]))
        summary[season] = info
        print(season, info, flush=True)
    for scope, parts in tables.items():
        pd.concat(parts, ignore_index=True).to_parquet(out / f"{scope}_match_vaep.parquet", index=False)
    (out / "match_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load(scope, source=oof_scoring):
    return pd.read_parquet(out_dir(source) / f"{scope}_match_vaep.parquet")
