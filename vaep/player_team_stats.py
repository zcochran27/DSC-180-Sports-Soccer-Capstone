"""Player / team match totals from the priced actions (vaep/outputs/oof/values/<season>.parquet).

Stems (each becomes total_<stem> and average_<stem> = per 90 in match_tables.py / term_tables.py):
  vaep              sum of VAEP (offensive + defensive)
  vaep_offensive    sum of the offensive component (gain in own scoring chance)
  vaep_defensive    sum of the defensive component (drop in own conceding chance)
  vaep_actions      number of valued actions credited
  vaep_passing      VAEP of passes, crosses, throw-ins, goal kicks and set-piece passes
  vaep_shooting     VAEP of shots, penalties and free-kick shots
  vaep_dribbling    VAEP of carries, take-ons and offensive duels
  vaep_defending    VAEP of tackles, interceptions, clearances, defensive duels (+ the duel mirror below)
  vaep_keeper       VAEP of keeper saves, claims, punches, pick-ups and exits
  vaep_non_goal     VAEP of every action except the goal itself (scored shots and own goals)
Team rows only:
  vaep_against      the opponent's vaep in the match
  vaep_difference   vaep - vaep_against

Only actions with status 'priced' count (NULL values: first action after a break, invalid actions).
Other action types (controls, bad touches, fouls, aerial / loose-ball duels) count in vaep but in no group.

Player credit (user's choices, 2026-12-02):
  - Aerial and loose-ball duels are on the team row only (individual_credit_eligible is False).
  - Linked ground duels: the converter keeps ONE action on the attacker's event. The attacker keeps its value
    and the linked defender (the merged counterpart event on the other team) is ALSO credited with its mirror:
    offensive = -defensive_value, defensive = -offensive_value, vaep = -vaep_value, group 'defending'.
    Team rows use the team's own actions only, so players do not add up to the team for these duels.
"""
import numpy as np
import pandas as pd

GROUPS = {
    "passing": ["pass", "cross", "throw_in", "freekick_crossed", "freekick_short", "freekick_pass",
                "corner_crossed", "corner_short", "corner_pass", "goalkick"],
    "shooting": ["shot", "shot_penalty", "shot_freekick"],
    "dribbling": ["dribble", "take_on", "offensive_duel"],
    "defending": ["tackle", "interception", "clearance", "defensive_duel"],
    "keeper": ["keeper_save", "keeper_claim", "keeper_punch", "keeper_pick_up", "keeper_exit",
               "goalkeeper_exit"],
}
GROUP_OF = {t: g for g, types in GROUPS.items() for t in types}
GROUND_DUELS = {"take_on", "offensive_duel", "defensive_duel"}

STEMS = (["vaep", "vaep_offensive", "vaep_defensive", "vaep_actions"]
         + [f"vaep_{g}" for g in GROUPS] + ["vaep_non_goal"])
PLAYER_STEMS = STEMS
TEAM_STEMS = STEMS + ["vaep_against", "vaep_difference"]


def priced(values):
    return values[values["status"] == "priced"]


def duel_counterparts(values, raw_events):
    """Linked ground duels: one row per (action, defender event on the other team).

    values: priced actions. raw_events: match_id, event_id, team_id, player_id of the source export.
    """
    duels = values[values["type_name"].isin(GROUND_DUELS) & values["source_event_ids"].str.contains(",")]
    if duels.empty:
        return duels.assign(counterpart_event_id=[], counterpart_team_id=[], counterpart_player_id=[])
    links = duels.assign(counterpart_event_id=duels["source_event_ids"].str.split(",")).explode(
        "counterpart_event_id")
    links = links[links["counterpart_event_id"] != links["source_event_id"]]
    raw = raw_events.rename(columns={"match_id": "game_id", "event_id": "counterpart_event_id",
                                     "team_id": "counterpart_team_id", "player_id": "counterpart_player_id"})
    raw = raw.astype(str)
    links = links.merge(raw, on=["game_id", "counterpart_event_id"], how="inner")
    good = ((links["counterpart_team_id"] != links["team_id"])
            & ~links["counterpart_player_id"].isin(["0", "", "None", "nan"]))
    return links[good]


def player_credits(values, raw_events):
    """One row per credited action: game_id, player_id, team_id, group, vaep parts, is_goal, is_mirror."""
    v = priced(values)
    own = v[v["individual_credit_eligible"]]
    own = pd.DataFrame({
        "game_id": own["game_id"], "player_id": own["player_id"], "team_id": own["team_id"],
        "group": own["type_name"].map(GROUP_OF), "vaep": own["vaep_value"],
        "vaep_offensive": own["offensive_value"], "vaep_defensive": own["defensive_value"],
        "is_goal": own["is_goal"], "is_mirror": False})
    links = duel_counterparts(v, raw_events)
    mirror = pd.DataFrame({
        "game_id": links["game_id"], "player_id": links["counterpart_player_id"],
        "team_id": links["counterpart_team_id"], "group": "defending", "vaep": -links["vaep_value"],
        "vaep_offensive": -links["defensive_value"], "vaep_defensive": -links["offensive_value"],
        "is_goal": False, "is_mirror": True})
    return pd.concat([own, mirror], ignore_index=True)


def team_credits(values):
    v = priced(values)
    return pd.DataFrame({
        "game_id": v["game_id"], "team_id": v["team_id"], "group": v["type_name"].map(GROUP_OF),
        "vaep": v["vaep_value"], "vaep_offensive": v["offensive_value"],
        "vaep_defensive": v["defensive_value"], "is_goal": v["is_goal"]})


def _sum_stems(credits, key):
    c = credits.copy()
    c["vaep_actions"] = 1.0
    for g in GROUPS:
        c[f"vaep_{g}"] = np.where(c["group"] == g, c["vaep"], 0.0)
    c["vaep_non_goal"] = np.where(c["is_goal"], 0.0, c["vaep"])
    out = c.groupby(key, as_index=False)[STEMS].sum()
    return out.rename(columns={s: f"total_{s}" for s in STEMS})


def player_match_totals(values, raw_events):
    """game_id, player_id, team_id + total_<stem> for every player credited in the matches."""
    return _sum_stems(player_credits(values, raw_events), ["game_id", "player_id", "team_id"])


def team_match_totals(values, games):
    """game_id, team_id + total_<stem>, including vaep_against / vaep_difference.

    games: match_id -> game dict with home_team_id / away_team_id (the extraction manifest).
    """
    out = _sum_stems(team_credits(values), ["game_id", "team_id"])
    opponent = {}
    for gid in out["game_id"].unique():
        g = games[gid]
        opponent[(gid, str(g["home_team_id"]))] = str(g["away_team_id"])
        opponent[(gid, str(g["away_team_id"]))] = str(g["home_team_id"])
    out["opponent_id"] = [opponent[(g, t)] for g, t in zip(out["game_id"], out["team_id"])]
    against = out[["game_id", "team_id", "total_vaep"]].rename(
        columns={"team_id": "opponent_id", "total_vaep": "total_vaep_against"})
    out = out.merge(against, on=["game_id", "opponent_id"], how="left").drop(columns="opponent_id")
    out["total_vaep_against"] = out["total_vaep_against"].fillna(0.0)
    out["total_vaep_difference"] = out["total_vaep"] - out["total_vaep_against"]
    return out
