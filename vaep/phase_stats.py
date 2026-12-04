"""VAEP split by phase of play: wide columns added to the local VAEP match tables (user's choices, 2026-12-03).

Each credited VAEP row of wyscout.vaep_values is joined to wyscout.event_phases on (match_id, event_id) and
labelled from the ACTOR's view: the phase when the actor's team is the team in possession, otherwise its
defending mirror (phases_of_play.config.MIRROR). A duel_mirror row uses the defender's own event, so the
defender's credit lands in the defender's out-of-possession phase (e.g. defending_build_up). Rows whose
event has no team in possession (about 1.4% of actions) go to no phase column.

Phase names (11): set_play, direct, transition, finish, build_up, chaotic, defending_set_play,
defending_direct, defending_transition, low_block, defending_build_up. chaotic is its own mirror, so a team's
chaotic column holds both its in- and out-of-possession chaotic time.

Columns (<p> = phase name):
  total_<stem>_in_<p>     stems vaep, vaep_offensive, vaep_defensive, vaep_actions
                          (teams also vaep_against, vaep_difference)
  average_<stem>_in_<p>   total / the row's exposure (per 90), the same exposure as the other average_ columns
  per10_<stem>_in_<p>     teams only: total * 600 / seconds_in_<p> (per 10 minutes of the team's time in that
                          phase, as in phases_of_play/stats.py); NULL when the team spent no time in it
  seconds_in_<p>          teams only: sum of wyscout.phases.duration_s, in rows for the team in possession,
                          mirror rows for the other team (the phase stats tables' definition)
  vaep_phase_share        phased vaep_actions / vaep_actions (coverage)

Action-group columns (user's choices, 2026-12-03), same prefixes as above (total_, average_, teams per10_):
  <g>_in_<p>, <g>_actions_in_<p>   g = vaep_passing, vaep_dribbling for the 5 OFFENSIVE phases
                                   (set_play, direct, transition, finish, build_up);
                                   g = vaep_defensive_duels for the 5 DEFENSIVE phases (their mirrors).
                                   chaotic is left out of these.
  vaep_passing / vaep_dribbling = the action types of player_team_stats.GROUPS (action rows only, so a
  duel_mirror row typed offensive_duel / take_on is NOT dribbling). vaep_defensive_duels = defensive_duel
  actions plus the duel_mirror credits, for players AND teams (the one place a team row counts mirror credits:
  the defender's side of a linked ground duel only exists as a mirror row).

Credits are the same as the total_ columns: players = priced actions with individual_credit_eligible plus the
duel_mirror rows; teams = the team's own priced actions. Team vaep_against_in_<p> = the opponent's VAEP in the
same phases, seen from this team's view: against_in_defending_build_up is what the opponent generated in its
build_up, so a team's total_vaep_in_build_up = the opponent's total_vaep_against_in_defending_build_up.

    phase_stats.add_match_columns(con, source=final_values)   # rewrites {player,team}_match_vaep.parquet
    term_tables.build(con, source=final_values)               # sums them into the term tables
"""
import numpy as np
import pandas as pd

from phases_of_play.config import MIRROR, PHASES
from vaep import match_tables, oof_scoring
from vaep.player_team_stats import GROUPS

PHASE_NAMES = PHASES + [MIRROR[p] for p in PHASES if MIRROR[p] != p]
PLAYER_STEMS = ["vaep", "vaep_offensive", "vaep_defensive", "vaep_actions"]
TEAM_STEMS = PLAYER_STEMS + ["vaep_against", "vaep_difference"]
STEMS = {"player": PLAYER_STEMS, "team": TEAM_STEMS}
SUMMED = ["vaep", "vaep_offensive", "vaep_defensive", "vaep_actions", "vaep_against"]

OFFENSIVE_PHASES = [p for p in PHASES if p != "chaotic"]
DEFENSIVE_PHASES = [MIRROR[p] for p in OFFENSIVE_PHASES]
# action-group stem -> the phases it has columns for (both scopes)
GROUP_PHASES = {
    "vaep_passing": OFFENSIVE_PHASES, "vaep_passing_actions": OFFENSIVE_PHASES,
    "vaep_dribbling": OFFENSIVE_PHASES, "vaep_dribbling_actions": OFFENSIVE_PHASES,
    "vaep_defensive_duels": DEFENSIVE_PHASES, "vaep_defensive_duels_actions": DEFENSIVE_PHASES,
}


def name(prefix, stem, phase):
    return f"{prefix}{stem}_in_{phase}"


def columns(scope):
    """The phase columns of a scope, in table order."""
    out = []
    for p in PHASE_NAMES:
        if scope == "team":
            out.append(f"seconds_in_{p}")
        prefixes = ("total_", "average_", "per10_") if scope == "team" else ("total_", "average_")
        out += [name(pre, s, p) for s in STEMS[scope] for pre in prefixes]
    prefixes = ("total_", "average_", "per10_") if scope == "team" else ("total_", "average_")
    out += [name(pre, s, p) for s, phases in GROUP_PHASES.items() for p in phases for pre in prefixes]
    return out + ["vaep_phase_share"]


def group_total_columns():
    return [name("total_", s, p) for s, phases in GROUP_PHASES.items() for p in phases]


def total_columns(scope):
    return [name("total_", s, p) for p in PHASE_NAMES for s in STEMS[scope]] + group_total_columns()


def _in(types):
    return "(" + ", ".join(f"'{t}'" for t in types) + ")"


PASSING, DRIBBLING = _in(GROUPS["passing"]), _in(GROUPS["dribbling"])


def _group_sql(v, own=""):
    """sum / count of the action-group stems; `own` restricts to the actor's team (team query)."""
    conds = {
        "vaep_passing": f"{v}.credit_type = 'action' AND {v}.type_name IN {PASSING}",
        "vaep_dribbling": f"{v}.credit_type = 'action' AND {v}.type_name IN {DRIBBLING}",
        "vaep_defensive_duels": (f"(({v}.credit_type = 'action' AND {v}.type_name = 'defensive_duel') "
                                 f"OR {v}.credit_type = 'duel_mirror')"),
    }
    out = []
    for stem, cond in conds.items():
        cond = f"{own}{cond}"
        out.append(f"sum({v}.vaep_value) FILTER ({cond}) AS {stem}")
        out.append(f"count(*) FILTER ({cond})::DOUBLE AS {stem}_actions")
    return ",\n       ".join(out)


def _mirror_sql(col):
    cases = " ".join(f"WHEN '{p}' THEN '{m}'" for p, m in MIRROR.items())
    return f"CASE {col} {cases} END"


def _label_sql(tip, team, phase):
    return (f"CASE WHEN {tip} IS NULL THEN NULL WHEN {tip} = {team} THEN {phase} "
            f"ELSE {_mirror_sql(phase)} END")


PLAYER_SQL = f"""
SELECT v.match_id, v.player_id,
       {_label_sql('ep.team_in_possession_id', 'v.team_id', 'ep.phase')} AS phase_name,
       sum(v.vaep_value) AS vaep, sum(v.offensive_value) AS vaep_offensive,
       sum(v.defensive_value) AS vaep_defensive, count(*)::DOUBLE AS vaep_actions,
       {_group_sql('v')}
FROM wyscout.vaep_values v
LEFT JOIN wyscout.event_phases ep USING (match_id, event_id)
WHERE v.match_id IN (SELECT UNNEST(?)) AND v.status = 'priced'
  AND ((v.credit_type = 'action' AND v.individual_credit_eligible) OR v.credit_type = 'duel_mirror')
GROUP BY ALL"""

TEAM_SQL = f"""
WITH teams AS (
    SELECT match_id, home_team_id AS team_id FROM wyscout.matches WHERE match_id IN (SELECT UNNEST($1))
    UNION ALL
    SELECT match_id, away_team_id FROM wyscout.matches WHERE match_id IN (SELECT UNNEST($1))),
acts AS (
    SELECT v.match_id, v.team_id AS actor_id, v.vaep_value, v.offensive_value, v.defensive_value,
           v.credit_type, v.type_name, ep.team_in_possession_id AS tip, ep.phase
    FROM wyscout.vaep_values v
    LEFT JOIN wyscout.event_phases ep USING (match_id, event_id)
    WHERE v.match_id IN (SELECT UNNEST($1)) AND v.status = 'priced'
      AND v.credit_type IN ('action', 'duel_mirror'))
SELECT t.match_id, t.team_id, {_label_sql('a.tip', 't.team_id', 'a.phase')} AS phase_name,
       sum(a.vaep_value) FILTER (a.actor_id = t.team_id AND a.credit_type = 'action') AS vaep,
       sum(a.offensive_value) FILTER (a.actor_id = t.team_id AND a.credit_type = 'action') AS vaep_offensive,
       sum(a.defensive_value) FILTER (a.actor_id = t.team_id AND a.credit_type = 'action') AS vaep_defensive,
       count(*) FILTER (a.actor_id = t.team_id AND a.credit_type = 'action')::DOUBLE AS vaep_actions,
       sum(a.vaep_value) FILTER (a.actor_id <> t.team_id AND a.credit_type = 'action') AS vaep_against,
       {_group_sql('a', own='a.actor_id = t.team_id AND ')}
FROM teams t JOIN acts a USING (match_id)
GROUP BY ALL"""

SECONDS_SQL = f"""
WITH sides AS (
    SELECT match_id, team_in_possession_id AS team_id, phase AS phase_name, duration_s
    FROM wyscout.phases WHERE match_id IN (SELECT UNNEST($1)) AND team_in_possession_id IS NOT NULL
    UNION ALL
    SELECT match_id, team_out_id, {_mirror_sql('phase')}, duration_s
    FROM wyscout.phases
    WHERE match_id IN (SELECT UNNEST($1)) AND team_in_possession_id IS NOT NULL AND team_out_id IS NOT NULL)
SELECT match_id, team_id, phase_name, sum(duration_s) AS seconds FROM sides GROUP BY ALL"""


# ---------------------------------------------------------------- pure pandas steps (tested)

def wide_totals(long, scope):
    """long: match_id, <key>, phase_name (NULL = no phase), summed stems -> one row per (match_id, key)
    with total_<stem>_in_<p> (0 when absent) and vaep_phase_share."""
    key = ["match_id", match_tables.SCOPES[scope]["key"]]
    stems = [s for s in SUMMED + list(GROUP_PHASES) if s in long.columns]
    long = long.copy()
    long[stems] = long[stems].fillna(0.0)
    all_actions = long.groupby(key)["vaep_actions"].sum()
    phased = long[long["phase_name"].notna()]
    wide = phased.pivot_table(index=key, columns="phase_name", values=stems, aggfunc="sum", fill_value=0.0)
    wide.columns = [name("total_", s, p) for s, p in wide.columns]
    summed = [name("total_", s, p) for p in PHASE_NAMES for s in stems if s in SUMMED] + group_total_columns()
    wide = wide.reindex(index=all_actions.index, columns=summed).fillna(0.0)
    if scope == "team":
        diff = {name("total_", "vaep_difference", p): wide[name("total_", "vaep", p)]
                - wide[name("total_", "vaep_against", p)] for p in PHASE_NAMES}
        wide = pd.concat([wide, pd.DataFrame(diff, index=wide.index)], axis=1)
    wide = wide.copy()
    phased_actions = sum(wide[name("total_", "vaep_actions", p)] for p in PHASE_NAMES)
    wide["vaep_phase_share"] = (phased_actions / all_actions.where(all_actions > 0)).to_numpy()
    return wide[total_columns(scope) + ["vaep_phase_share"]].reset_index()


def wide_seconds(long):
    """match_id, team_id, phase_name, seconds -> one row per (match_id, team_id) with seconds_in_<p>."""
    wide = long.pivot_table(index=["match_id", "team_id"], columns="phase_name", values="seconds",
                            aggfunc="sum", fill_value=0.0)
    wide = wide.reindex(columns=PHASE_NAMES, fill_value=0.0)
    wide.columns = [f"seconds_in_{p}" for p in wide.columns]
    return wide.reset_index()


def finish(table, totals, scope, seconds=None, exposure="exposure"):
    """table (one row per match or term id) + phase totals -> every phase column (0-filled totals,
    average_ per 90 of `exposure`, team per10_ per 10 min of seconds_in_<p>). Old phase columns are dropped."""
    key = [c for c in totals.columns if c not in total_columns(scope) + ["vaep_phase_share"]]
    out = table.drop(columns=[c for c in columns(scope) if c in table.columns])
    out = out.merge(totals, on=key, how="left")
    tot = total_columns(scope)
    out[tot] = out[tot].fillna(0.0)
    if scope == "team":
        if seconds is not None:
            out = out.merge(seconds, on=key, how="left")
        sec = [f"seconds_in_{p}" for p in PHASE_NAMES]
        out[sec] = out[sec].fillna(0.0)
    expo = out[exposure].where(out[exposure] > 0)
    new = {}
    for p in PHASE_NAMES:
        for s in STEMS[scope]:
            total = out[name("total_", s, p)]
            new[name("average_", s, p)] = total / expo
            if scope == "team":
                sec = out[f"seconds_in_{p}"]
                new[name("per10_", s, p)] = total * 600.0 / sec.where(sec > 0)
    for s, phases in GROUP_PHASES.items():
        for p in phases:
            total = out[name("total_", s, p)]
            new[name("average_", s, p)] = total / expo
            if scope == "team":
                sec = out[f"seconds_in_{p}"]
                new[name("per10_", s, p)] = total * 600.0 / sec.where(sec > 0)
    out = pd.concat([out, pd.DataFrame(new, index=out.index)], axis=1)
    base = [c for c in out.columns if c not in columns(scope)]
    return out[base + columns(scope)]


# ---------------------------------------------------------------- MotherDuck reads + local tables

def _query(con, sql, match_ids, batch_size):
    parts = [con.execute(sql, [[int(m) for m in match_ids[i:i + batch_size]]]).df()
             for i in range(0, len(match_ids), batch_size)]
    return pd.concat(parts, ignore_index=True)


def add_match_columns(con, source=oof_scoring, batch_size=2000):
    """Add the phase columns to the local {player,team}_match_vaep.parquet of this source (rewrites them).

    Reads wyscout.vaep_values / event_phases / phases / matches (the published VAEP, so use the source that
    was written to MotherDuck). Returns a summary dict."""
    folder = match_tables.out_dir(source)
    summary = {}
    for scope in ("player", "team"):
        key = match_tables.SCOPES[scope]["key"]
        table = match_tables.load(scope, source)
        match_ids = sorted(table["match_id"].unique())
        long = _query(con, PLAYER_SQL if scope == "player" else TEAM_SQL, match_ids, batch_size)
        long[["match_id", key]] = long[["match_id", key]].astype("int64")
        totals = wide_totals(long, scope)
        seconds = None
        if scope == "team":
            seconds = _query(con, SECONDS_SQL, match_ids, batch_size)
            seconds[["match_id", "team_id"]] = seconds[["match_id", "team_id"]].astype("int64")
            seconds = wide_seconds(seconds)
        out = finish(table, totals, scope, seconds)
        out.to_parquet(folder / f"{scope}_match_vaep.parquet", index=False)
        phase_sum = sum(out[name("total_", "vaep_actions", p)] for p in PHASE_NAMES)
        summary[scope] = {
            "rows": len(out), "rows_with_phase_credits": int(len(totals)),
            "credited_without_table_row": int(len(totals) - len(totals.merge(table[["match_id", key]],
                                                                             on=["match_id", key]))),
            "phase_share_of_actions": float(phase_sum.sum() / out["total_vaep_actions"].sum()),
        }
        print(scope, summary[scope], flush=True)
    return summary


def term_columns(matches, totals, scope, key):
    """Term phase columns from the match tables: totals and seconds summed per (id, year, term), average_
    by the term table's exposure_vaep, per10_ by the summed seconds."""
    group = [key, "year", "term"]
    tot = total_columns(scope)
    sums = tot + ["vaep_actions_all"] + ([f"seconds_in_{p}" for p in PHASE_NAMES] if scope == "team" else [])
    m = matches.assign(vaep_actions_all=matches["total_vaep_actions"])
    summed = m.groupby(group, as_index=False)[sums].sum()
    phased = sum(summed[name("total_", "vaep_actions", p)] for p in PHASE_NAMES)
    summed["vaep_phase_share"] = phased / summed["vaep_actions_all"].where(summed["vaep_actions_all"] > 0)
    summed = summed.drop(columns="vaep_actions_all")
    seconds = None
    if scope == "team":
        sec = [f"seconds_in_{p}" for p in PHASE_NAMES]
        seconds, summed = summed[group + sec], summed.drop(columns=sec)
    return finish(totals, summed, scope, seconds, exposure="exposure_vaep")


def has_phase_columns(table):
    return "vaep_phase_share" in table.columns


def check_identities(con=None, source=oof_scoring):
    """Local checks: phase totals + unphased <= totals, and the team in/against identity. Returns a dict."""
    team = match_tables.load("team", source)
    player = match_tables.load("player", source)
    out = {}
    for scope, t in (("player", player), ("team", team)):
        phased = sum(t[name("total_", "vaep_actions", p)] for p in PHASE_NAMES)
        out[f"{scope}_phased_actions_exceed_total"] = int((phased > t["total_vaep_actions"] + 1e-9).sum())
        out[f"{scope}_phase_share"] = float(phased.sum() / t["total_vaep_actions"].sum())
    opp = team[["match_id", "team_id"]].merge(team[["match_id", "team_id"]], on="match_id",
                                              suffixes=("", "_opp"))
    opp = opp[opp["team_id"] != opp["team_id_opp"]]
    worst = 0.0
    for p in PHASES:
        own = team[["match_id", "team_id", name("total_", "vaep", p)]]
        against = team[["match_id", "team_id", name("total_", "vaep_against", MIRROR[p])]].rename(
            columns={"team_id": "team_id_opp"})
        j = opp.merge(own, on=["match_id", "team_id"]).merge(against, on=["match_id", "team_id_opp"])
        worst = max(worst, float(np.abs(j[name("total_", "vaep", p)]
                                        - j[name("total_", "vaep_against", MIRROR[p])]).max()))
    out["team_own_vs_opponent_against_max_abs_diff"] = worst
    return out
