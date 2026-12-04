"""The VAEP values from train.py attached to their converted actions (ids and action columns).

train.py writes outputs/models/<gender>/event_vaep_<gender>.parquet: event_id, vaep_offensive, vaep_defensive and
vaep_value for every source event of the snapshot, with the value on the action's primary source event and NULL
elsewhere. This module does not change any value. It re-runs the same conversion train.py runs
(train.is_complete_match + convert.convert_events on the snapshot in data/raw/snapshot/) to recover, for each
valued event: match, team, player, period / time, action type / result / body part, and the merged source events
of linked duels (for the duel_mirror credit in player_team_stats).

Seasons are the snapshot partitions, named <gender>_<year>_<term> (e.g. female_2025_fall).

    values.run_all()                   # outputs/values/<season>.parquet
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from vaep.convert import convert_events
from vaep.extract import iter_matches
from vaep.train import DEFAULT_OUTPUT, DEFAULT_RAW, filename, is_complete_match, snapshot_partitions
from vaep.value_actions import DUEL_REVIEW, SHOT_TYPES

ROOT = Path(__file__).resolve().parent.parent
RAW = DEFAULT_RAW
DATA = ROOT / "vaep" / "outputs"          # values/ (this module) and stats/ (match_tables, term_tables)
VALUE_FILES = {g: DEFAULT_OUTPUT / g / f"event_vaep_{g}.parquet" for g in ("male", "female")}
MODEL = "final_310"            # label stored in wyscout.vaep_values.model
HAS_PROBABILITIES = False      # the event files carry the values only, not p_scores / p_concedes

ACTION_COLUMNS = ["game_id", "action_id", "source_event_id", "source_event_ids", "period_id", "time_seconds",
                  "team_id", "player_id", "type_name", "result_name", "bodypart_name", "segment_id"]


def partitions():
    """season -> {match_id: game} from the snapshot manifest."""
    manifest = json.loads((RAW / "manifest.json").read_text())
    return {filename(key)[:-len(".parquet")]: games
            for key, games in snapshot_partitions(manifest["matches"]).items()}


def seasons():
    return sorted(partitions())


def model_name(season):
    return MODEL


def season_parts(season):
    gender, year, term = season.split("_")
    return gender, int(year), term.capitalize()


def season_games(season):
    return {str(k): v for k, v in partitions()[season].items()}


def raw_events_file(season):
    return RAW / f"{season}.parquet"


# ---------------------------------------------------------------- conversion

def convert_match(item):
    """Converted actions of one match, exactly as train.prepare_match makes them (or [] if excluded)."""
    game, events = item
    if not is_complete_match(game):
        return []
    conversion = convert_events(events, [game])
    if not conversion["report"]["games"][0]["accepted"]:
        return []
    return [{c: a[c] for c in ACTION_COLUMNS} for a in conversion["actions"]]


def season_values(season):
    """The values for this season's source events: event_id, vaep_offensive, vaep_defensive, vaep_value."""
    gender = season.split("_")[0]
    con = duckdb.connect()
    return con.execute(f"""SELECT v.* FROM '{VALUE_FILES[gender].as_posix()}' v
                           SEMI JOIN '{raw_events_file(season).as_posix()}' r USING (event_id)""").df()


def build_values(season, workers=12):
    """Save vaep/outputs/values/<season>.parquet: one row per converted action with its values."""
    path = DATA / "values" / f"{season}.parquet"
    if path.exists():
        print(f"{season}: values already attached")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    games = partitions()[season]
    games = {str(k): v for k, v in games.items()}
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        items = ((games[gid], events) for gid, events in iter_matches(raw_events_file(season)))
        for actions in pool.map(convert_match, items, chunksize=8):
            rows.extend(actions)
    actions = pd.DataFrame(rows, columns=ACTION_COLUMNS)
    actions["source_event_ids"] = actions["source_event_ids"].map(lambda ids: ",".join(ids))
    actions["event_id"] = actions["source_event_id"].astype("int64")

    values = season_values(season)
    valued = values[values["vaep_value"].notna()]
    out = actions.merge(values, on="event_id", how="left")
    lost = int((~valued["event_id"].isin(actions["event_id"])).sum())
    if lost:
        raise ValueError(f"{season}: {lost:,} valued events are not primary events of converted actions")

    out = out.rename(columns={"vaep_offensive": "offensive_value", "vaep_defensive": "defensive_value"})
    out["status"] = np.where(out["vaep_value"].notna(), "priced", "not_valued")
    out["individual_credit_eligible"] = (~out["player_id"].astype(str).isin(["", "0", "None"])
                                         & ~out["type_name"].isin(DUEL_REVIEW))
    out["is_goal"] = (out["result_name"].isin(["goal", "owngoal"])
                      | (out["type_name"].isin(SHOT_TYPES) & (out["result_name"] == "success")))
    gender, year, term = season_parts(season)
    out["gender"], out["year"], out["term"] = gender, year, term
    out = out.drop(columns="event_id")
    out.to_parquet(path, index=False)
    print(f"{season}: {len(out):,} actions, {int((out.status == 'priced').sum()):,} valued "
          f"({len(valued):,} in the event file), {out.game_id.nunique():,} matches ({time.time() - t0:.0f}s)",
          flush=True)
    return path


def load_values(season_names=None):
    return pd.concat([pd.read_parquet(DATA / "values" / f"{s}.parquet") for s in (season_names or seasons())],
                     ignore_index=True)


def run_all(workers=12):
    for season in seasons():
        build_values(season, workers)
