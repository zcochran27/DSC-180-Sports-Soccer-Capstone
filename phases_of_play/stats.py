"""Per-phase stats from wyscout.phases + wyscout.event_phases (written by store.py). Long tables, one live version
(each build rebuilds its table with CREATE OR REPLACE).

Tables (schema wyscout)
  team_match_phase_stats        match_id, team_id, phase, side             time, actions + rates, outcomes
  team_match_phase_transitions  match_id, team_id, from_phase, to_phase, to_team ('same' / 'other' / 'none'), n
  player_match_phase_stats      match_id, player_id, team_id, phase, side  actions, share of the player's actions,
                                                                           phases acted in that led to a shot / goal
  team_season_phase_stats       season_id, team_id, phase, side            sums + recomputed % / rates / shares
  player_season_phase_stats     season_id, player_id, team_id, phase, side

Conventions (decided by the user, 2026-11-30)
  - phase = the in-possession label; phase_name = what the team itself was doing (side 'out' -> mirror, e.g.
    finish / out -> low_block). side is from the team's (player's) own view: 'in' = had the ball.
  - Rows / phases with no team in possession (contested duels, loose balls Wyscout left outside any possession)
    are left out of every stats table.
  - passes: open-play passes + restarts that are passes (free kick, corner, throw-in, goal kick) with a
    pass_accurate value; accurate from pass_accurate.
  - duels: ground = Wyscout's ground_duel tag (offensive incl. dribbles + defensive; loose-ball duels are not
    ground duels). offensive won = kept possession; defensive won = recovered possession or stopped progress;
    ground won = either; aerial won = first touch.
  - interceptions = type_primary 'interception'; recoveries = rows tagged 'recovery'; fouls = infraction rows.
  - rates = per 10 minutes of the team's time in that phase (team tables only).
  - side 'out' time of a team = the opponent's side 'in' time (same phases, mirror name).
  - shots / goals / xg in a team row = shots by the team in possession inside those phases (side 'out' =
    conceded). share_led_to_* / share_ended_in_loss = share of the phases whose team possession led to a shot /
    goal / ended in a loss.

From a notebook (after store.run_matches has finished):
    con = common.connect()
    stats.build_all(con)
"""
from phases_of_play.config import MIRROR

def _phase_name_sql(prefix=""):
    """What the team itself was doing: the phase on side 'in', its mirror on side 'out'."""
    whens = " ".join(f"WHEN '{k}' THEN '{v}'" for k, v in MIRROR.items())
    return f"CASE WHEN {prefix}side = 'in' THEN {prefix}phase ELSE CASE {prefix}phase {whens} END END"

# one row per labelled event with a team in possession, with its action flags
EVENT_FLAGS_SQL = """
SELECT ep.match_id, ep.event_id, ep.phase_id, ep.phase, ep.side, e.team_id, e.player_id,
    (e.type_primary IN ('pass', 'free_kick', 'corner', 'throw_in', 'goal_kick')
        AND e.pass_accurate IS NOT NULL)::INT AS passes,
    (e.type_primary IN ('pass', 'free_kick', 'corner', 'throw_in', 'goal_kick')
        AND e.pass_accurate)::INT AS accurate_passes,
    list_contains(e.type_secondary, 'ground_duel')::INT AS ground_duels,
    (list_contains(e.type_secondary, 'ground_duel') AND (
        (list_contains(e.type_secondary, 'offensive_duel') AND coalesce(e.ground_duel_kept_possession, FALSE))
        OR (list_contains(e.type_secondary, 'defensive_duel') AND (coalesce(e.ground_duel_recovered_possession, FALSE)
            OR coalesce(e.ground_duel_stopped_progress, FALSE)))))::INT AS ground_duels_won,
    list_contains(e.type_secondary, 'aerial_duel')::INT AS aerial_duels,
    (list_contains(e.type_secondary, 'aerial_duel') AND coalesce(e.aerial_duel_first_touch, FALSE))::INT
        AS aerial_duels_won,
    list_contains(e.type_secondary, 'offensive_duel')::INT AS offensive_duels,
    (list_contains(e.type_secondary, 'offensive_duel') AND coalesce(e.ground_duel_kept_possession, FALSE))::INT
        AS offensive_duels_won,
    list_contains(e.type_secondary, 'defensive_duel')::INT AS defensive_duels,
    (list_contains(e.type_secondary, 'defensive_duel') AND (coalesce(e.ground_duel_recovered_possession, FALSE)
        OR coalesce(e.ground_duel_stopped_progress, FALSE)))::INT AS defensive_duels_won,
    (e.type_primary = 'interception')::INT AS interceptions,
    list_contains(e.type_secondary, 'recovery')::INT AS recoveries,
    (e.type_primary = 'infraction')::INT AS fouls,
    (e.type_primary IN ('shot', 'penalty') OR (e.type_primary = 'free_kick'
        AND list_contains(e.type_secondary, 'free_kick_shot')))::INT AS shots,
    ((e.type_primary IN ('shot', 'penalty') OR (e.type_primary = 'free_kick'
        AND list_contains(e.type_secondary, 'free_kick_shot')))
        AND (coalesce(e.shot_is_goal, FALSE) OR list_contains(e.type_secondary, 'goal')))::INT AS goals,
    CASE WHEN e.type_primary IN ('shot', 'penalty') OR (e.type_primary = 'free_kick'
        AND list_contains(e.type_secondary, 'free_kick_shot')) THEN coalesce(e.shot_xg, 0) ELSE 0 END AS xg
FROM wyscout.event_phases ep
JOIN wyscout.events e ON e.match_id = ep.match_id AND e.event_id = ep.event_id
WHERE ep.team_in_possession_id IS NOT NULL AND e.team_id IS NOT NULL
"""

COUNT_COLS = ["passes", "accurate_passes", "ground_duels", "ground_duels_won", "aerial_duels", "aerial_duels_won",
              "offensive_duels", "offensive_duels_won", "defensive_duels", "defensive_duels_won",
              "interceptions", "recoveries", "fouls"]
PCT = {"pass_pct": ("accurate_passes", "passes"),
       "ground_duel_win_pct": ("ground_duels_won", "ground_duels"),
       "aerial_duel_win_pct": ("aerial_duels_won", "aerial_duels"),
       "offensive_duel_win_pct": ("offensive_duels_won", "offensive_duels"),
       "defensive_duel_win_pct": ("defensive_duels_won", "defensive_duels")}
RATE_COLS = ["passes", "ground_duels", "aerial_duels", "offensive_duels", "defensive_duels",
             "interceptions", "recoveries", "fouls", "shots"]


def _pct_sql(prefix=""):
    return ",\n    ".join(f"round(100.0 * {prefix}{a} / nullif({prefix}{b}, 0), 1) AS {name}"
                          for name, (a, b) in PCT.items())


def _rate_sql():
    return ",\n    ".join(f"round({c} * 600.0 / nullif(seconds, 0), 3) AS {c}_per10" for c in RATE_COLS)


def _sum_sql(cols, prefix=""):
    return ", ".join(f"sum({prefix}{c}) AS {c}" for c in cols)


TEAM_MATCH_SQL = f"""
CREATE OR REPLACE TABLE wyscout.team_match_phase_stats AS
WITH tagged AS (
    -- each phase once per team: side 'in' for the team in possession, 'out' for the other team
    SELECT match_id, phase_id, phase, team_in_possession_id AS team_id, 'in' AS side, duration_s,
           possession_led_to_shot, possession_led_to_goal, possession_ended_in_loss
    FROM wyscout.phases WHERE team_in_possession_id IS NOT NULL
    UNION ALL
    SELECT match_id, phase_id, phase, team_out_id, 'out', duration_s,
           possession_led_to_shot, possession_led_to_goal, possession_ended_in_loss
    FROM wyscout.phases WHERE team_in_possession_id IS NOT NULL AND team_out_id IS NOT NULL
),
in_play AS (SELECT match_id, sum(duration_s) AS match_seconds FROM wyscout.phases GROUP BY ALL),
time AS (
    SELECT match_id, team_id, phase, side, count(*) AS n_phases, sum(duration_s) AS seconds,
           sum(possession_led_to_shot::INT) AS phases_led_to_shot,
           sum(possession_led_to_goal::INT) AS phases_led_to_goal,
           sum(possession_ended_in_loss::INT) AS phases_ended_in_loss
    FROM tagged GROUP BY ALL
),
flags AS ({EVENT_FLAGS_SQL}),
team_actions AS (
    SELECT match_id, team_id, phase, side, count(*) AS n_actions, {_sum_sql(COUNT_COLS)}
    FROM flags GROUP BY ALL
),
poss_shots AS (
    -- shots by the team in possession inside these phases, credited to both teams (side in = for, out = against)
    SELECT f.match_id, p.phase_id, sum(f.shots) AS shots, sum(f.goals) AS goals, sum(f.xg) AS xg
    FROM flags f JOIN wyscout.phases p ON p.match_id = f.match_id AND p.phase_id = f.phase_id
    WHERE f.team_id = p.team_in_possession_id GROUP BY ALL
),
shots AS (
    SELECT t.match_id, t.team_id, t.phase, t.side, coalesce(sum(s.shots), 0) AS shots,
           coalesce(sum(s.goals), 0) AS goals, coalesce(sum(s.xg), 0) AS xg
    FROM tagged t LEFT JOIN poss_shots s USING (match_id, phase_id) GROUP BY ALL
),
joined AS (
    SELECT t.match_id, t.team_id, t.phase, t.side, t.n_phases, t.seconds,
           t.seconds / nullif(ip.match_seconds, 0) AS share_of_time,
           coalesce(a.n_actions, 0) AS n_actions,
           {", ".join(f"coalesce(a.{c}, 0) AS {c}" for c in COUNT_COLS)},
           s.shots, s.goals, s.xg,
           t.phases_led_to_shot, t.phases_led_to_goal, t.phases_ended_in_loss
    FROM time t
    JOIN in_play ip USING (match_id)
    LEFT JOIN team_actions a USING (match_id, team_id, phase, side)
    LEFT JOIN shots s USING (match_id, team_id, phase, side)
)
SELECT match_id, team_id, phase, side, {_phase_name_sql()} AS phase_name, * EXCLUDE (match_id, team_id, phase, side),
    {_pct_sql()},
    {_rate_sql()},
    phases_led_to_shot / n_phases AS share_led_to_shot,
    phases_led_to_goal / n_phases AS share_led_to_goal,
    phases_ended_in_loss / n_phases AS share_ended_in_loss
FROM joined
"""

TRANSITIONS_SQL = """
CREATE OR REPLACE TABLE wyscout.team_match_phase_transitions AS
SELECT match_id, team_in_possession_id AS team_id, phase AS from_phase, next_phase AS to_phase,
       CASE WHEN next_phase_team_id IS NULL THEN 'none'
            WHEN next_phase_team_id = team_in_possession_id THEN 'same' ELSE 'other' END AS to_team,
       count(*) AS n
FROM wyscout.phases
WHERE team_in_possession_id IS NOT NULL AND next_phase IS NOT NULL
GROUP BY ALL
"""

PLAYER_MATCH_SQL = f"""
CREATE OR REPLACE TABLE wyscout.player_match_phase_stats AS
WITH flags AS ({EVENT_FLAGS_SQL}),
acted AS (
    -- the phases each player acted in, with the team-possession outcome of each phase
    SELECT DISTINCT f.match_id, f.player_id, f.team_id, f.phase, f.side, f.phase_id,
           p.possession_led_to_shot, p.possession_led_to_goal, p.possession_xg
    FROM flags f JOIN wyscout.phases p ON p.match_id = f.match_id AND p.phase_id = f.phase_id
    WHERE f.player_id IS NOT NULL AND f.player_id <> 0
),
phase_counts AS (
    SELECT match_id, player_id, team_id, phase, side, count(*) AS phases_acted,
           sum(possession_led_to_shot::INT) AS phases_led_to_shot,
           sum(possession_led_to_goal::INT) AS phases_led_to_goal,
           sum(possession_xg) AS phases_xg
    FROM acted GROUP BY ALL
),
actions AS (
    SELECT match_id, player_id, team_id, phase, side, count(*) AS n_actions,
           {_sum_sql(COUNT_COLS + ["shots", "goals", "xg"])}
    FROM flags WHERE player_id IS NOT NULL AND player_id <> 0 GROUP BY ALL
)
SELECT a.match_id, a.player_id, a.team_id, a.phase, a.side, {_phase_name_sql("a.")} AS phase_name,
    a.n_actions, a.n_actions / sum(a.n_actions) OVER (PARTITION BY a.match_id, a.player_id) AS share_of_actions,
    {", ".join(f"a.{c}" for c in COUNT_COLS + ["shots", "goals", "xg"])},
    {_pct_sql("a.")},
    c.phases_acted, c.phases_led_to_shot, c.phases_led_to_goal, c.phases_xg
FROM actions a JOIN phase_counts c USING (match_id, player_id, team_id, phase, side)
"""

TEAM_SEASON_SQL = f"""
CREATE OR REPLACE TABLE wyscout.team_season_phase_stats AS
WITH s AS (
    SELECT m.season_id, t.team_id, t.phase, t.side, any_value(t.phase_name) AS phase_name,
           count(DISTINCT t.match_id) AS matches,
           {_sum_sql(["n_phases", "seconds", "n_actions"] + COUNT_COLS + ["shots", "goals", "xg",
                     "phases_led_to_shot", "phases_led_to_goal", "phases_ended_in_loss"], "t.")}
    FROM wyscout.team_match_phase_stats t JOIN wyscout.matches m USING (match_id)
    GROUP BY m.season_id, t.team_id, t.phase, t.side
),
season_time AS (
    -- the team's in-play time over the season (sum of its matches' in-play time)
    SELECT m.season_id, x.team_id, sum(ip.match_seconds) AS season_seconds
    FROM (SELECT DISTINCT match_id, team_id FROM wyscout.team_match_phase_stats) x
    JOIN wyscout.matches m USING (match_id)
    JOIN (SELECT match_id, sum(duration_s) AS match_seconds FROM wyscout.phases GROUP BY ALL) ip USING (match_id)
    GROUP BY ALL
)
SELECT s.*, s.seconds / nullif(st.season_seconds, 0) AS share_of_time,
    {_pct_sql("s.")},
    {", ".join(f"round(s.{c} * 600.0 / nullif(s.seconds, 0), 3) AS {c}_per10" for c in RATE_COLS)},
    s.phases_led_to_shot / s.n_phases AS share_led_to_shot,
    s.phases_led_to_goal / s.n_phases AS share_led_to_goal,
    s.phases_ended_in_loss / s.n_phases AS share_ended_in_loss
FROM s JOIN season_time st USING (season_id, team_id)
"""

PLAYER_SEASON_SQL = f"""
CREATE OR REPLACE TABLE wyscout.player_season_phase_stats AS
WITH s AS (
    SELECT m.season_id, p.player_id, p.team_id, p.phase, p.side, any_value(p.phase_name) AS phase_name,
           count(DISTINCT p.match_id) AS matches,
           {_sum_sql(["n_actions"] + COUNT_COLS + ["shots", "goals", "xg", "phases_acted", "phases_led_to_shot",
                     "phases_led_to_goal", "phases_xg"], "p.")}
    FROM wyscout.player_match_phase_stats p JOIN wyscout.matches m USING (match_id)
    GROUP BY m.season_id, p.player_id, p.team_id, p.phase, p.side
)
SELECT s.*, s.n_actions / sum(s.n_actions) OVER (PARTITION BY s.season_id, s.player_id, s.team_id)
           AS share_of_actions,
    {_pct_sql("s.")}
FROM s
"""

TABLES = {
    "team_match_phase_stats": TEAM_MATCH_SQL,
    "team_match_phase_transitions": TRANSITIONS_SQL,
    "player_match_phase_stats": PLAYER_MATCH_SQL,
    "team_season_phase_stats": TEAM_SEASON_SQL,
    "player_season_phase_stats": PLAYER_SEASON_SQL,
}


def build_all(con):
    """Rebuild every stats table (match tables first; the season tables read them)."""
    for name, sql in TABLES.items():
        con.execute(sql)
        n = con.execute(f"SELECT count(*) FROM wyscout.{name}").fetchone()[0]
        print(f"{name}: {n:,} rows", flush=True)


CHECKS_SQL = {
    # in and out time of a match's two teams per phase are the same phases -> equal seconds
    "in_out_time_mismatch": """
        SELECT count(*) FROM wyscout.team_match_phase_stats a JOIN wyscout.team_match_phase_stats b
          ON a.match_id = b.match_id AND a.phase = b.phase AND a.team_id <> b.team_id
         AND a.side = 'in' AND b.side = 'out'
        WHERE abs(a.seconds - b.seconds) > 1e-6 OR a.n_phases <> b.n_phases""",
    # passes / duels summed over phases equal the totals over labelled events with a team in possession
    "pass_total_mismatch": """
        SELECT count(*) FROM (
            SELECT match_id, team_id, sum(passes) AS n FROM wyscout.team_match_phase_stats GROUP BY ALL) s
        JOIN (SELECT ep.match_id, e.team_id, count(*) AS n FROM wyscout.event_phases ep
              JOIN wyscout.events e ON e.match_id = ep.match_id AND e.event_id = ep.event_id
              WHERE ep.team_in_possession_id IS NOT NULL AND e.pass_accurate IS NOT NULL
                AND e.type_primary IN ('pass', 'free_kick', 'corner', 'throw_in', 'goal_kick') GROUP BY ALL) t
          USING (match_id, team_id)
        WHERE s.n <> t.n""",
    # player shares of actions add up to 1 per player-match
    "player_share_not_one": """
        SELECT count(*) FROM (SELECT match_id, player_id, sum(share_of_actions) AS s
                              FROM wyscout.player_match_phase_stats GROUP BY ALL) WHERE abs(s - 1) > 1e-9""",
}


def run_checks(con):
    """Each check returns a count that should be 0."""
    return {name: con.execute(sql).fetchone()[0] for name, sql in CHECKS_SQL.items()}
