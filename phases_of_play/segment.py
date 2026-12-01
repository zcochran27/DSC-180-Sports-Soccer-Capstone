"""Phases of play from Wyscout events (simplified SkillCorner taxonomy, rules decided with the user).

Six in-possession phases, each with a fixed out-of-possession mirror (config.MIRROR):
    set_play, direct, transition, finish, build_up, chaotic (the leftover).
Precedence: set_play > direct > transition > finish > build_up > chaotic.

Per match:
1.  Order (period, ts, event_id). Ball-in-play spells end at a game_interruption, an offside, a goal, a gap over
    30 s or the end of a period; every restart opens a new spell.
2.  Blocks = consecutive rows of one Wyscout possession_id. Rows Wyscout left outside any possession are contested
    moments: chaotic, with no team in possession (shot_against rows instead copy the shot they belong to).
3.  Blocks are labelled in order. A block of the same team as the previous one in the spell continues its
    "chain" (our team possession); a block of the other team that does not start with a restart is a regain.
    - disruption: a short opponent block (<= 2 controlling actions, <= 3 s) between two blocks of the attacking
      team, while the attack is in direct / finish / set_play, keeps the attack's phase (is_disruption).
    - a clearance that starts a block takes the attacking team's phase (a defending action, mirror label).
    - set_play: every restart. Dangerous ones (corners, penalties, free-kick shots / crosses, wide or box-bound
      free kicks past halfway, throw-ins into the box) last until 20 s, the ball is played back past halfway by
      the attack, or possession is lost. Other restarts end at the first reception (the restart row only).
    - direct: a non-cross pass from the team's own half, >= 32 m forward, not a switch. If the chain already had
      >= 3 completed passes (<= 1 header) before it, it stays build_up (the look-back ignores the 5 s clause). Otherwise direct starts at the block start (the unsettled lead-up joins
      it) and runs until a final-third visit qualifies as finish (finish takes over), possession is lost,
      or the team is settled again after the long ball.
    - transition: after a regain, from the first controlled action: >= 25 m forward within 8 s, or a shot / box
      entry in that window. It ends at a shot (inclusive), a 3 s stall in forward progress, possession loss or 12 s.
    - settled test (whole chain): >= 3 completed passes (<= 1 header) or >= 5 s on the ball. Settled rows are
      finish or build_up; unsettled rows are chaotic. Finish is judged per final-third visit (consecutive own
      actions in the final third): the whole visit is finish if it reaches the box / has a shot, or has >= 2 own
      actions and lasts >= 3 s. Brief in-and-out visits stay build_up.
    - the other team's rows inside the block take the phase around them.
4.  Fouls (infraction rows) take the phase of the play they stopped.

label_events returns every event with its labels; build_phases collapses them into one row per phase.
smooth_labels merges very short build_up / finish phases into their neighbour. final_labels = label_events plus
smoothing when config["smoothing"] is on (the default chosen at sign-off); it is what gets stored.
"""
import math

import numpy as np
import pandas as pd

from phases_of_play.config import BOX_HALF_WIDTH_Y, BOX_X, DEFAULT_CONFIG, M_PER_X, M_PER_Y, MIRROR

# Not ball actions. game_interruption and offside also end the spell.
NON_BALL_TYPES = {"game_interruption", "infraction", "offside", "fairplay"}
SPELL_END_TYPES = {"game_interruption", "offside"}
RESTART_TYPES = {"corner", "free_kick", "throw_in", "goal_kick", "penalty"}
# A row of one of these types means its player had the ball.
CONTROL_TYPES = {"pass", "touch", "acceleration", "shot", "clearance"} | RESTART_TYPES
# Interceptions, duels and keeper exits are controlling only when the row shows the ball was kept or won.
WON_BALL_TAGS = {"recovery", "counterpressing_recovery", "pass", "carry", "acceleration"}
PASS_TYPES = {"pass", "free_kick", "corner", "throw_in", "goal_kick"}

PHASE_COLUMNS = [
    "match_id", "phase_id", "period", "team_in_possession_id", "team_out_id", "phase", "phase_out",
    "regain_half", "time_start", "time_end", "duration_s", "start_x", "start_y", "end_x", "end_y",
    "n_events", "first_event_id", "last_event_id", "possession_ids", "chain_index",
    "possession_led_to_shot", "possession_led_to_goal", "possession_xg", "possession_ended_in_loss",
    "next_phase", "next_phase_team_id",
]


# --- small helpers -----------------------------------------------------------------

def _nan(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def _in_box(x, y):
    """Inside the penalty box of the team being attacked (attacking frame, 0-100)."""
    return not _nan(x) and x >= BOX_X and abs(y - 50.0) <= BOX_HALF_WIDTH_Y


def _wide(y):
    return abs(y - 50.0) > BOX_HALF_WIDTH_Y


def _is_shot(tp, tags):
    return tp in ("shot", "penalty") or (tp == "free_kick" and "free_kick_shot" in tags)


def _is_goal(tp, tags, shot_is_goal):
    return bool(shot_is_goal) or (_is_shot(tp, tags) and "goal" in tags)


# --- labelling ---------------------------------------------------------------------

def label_events(events, config=None):
    """Every event of one or many matches, in order, with its phase of play. Adds:
      spell_index          ball-in-play spell (NULL for non-ball rows)
      chain_index          our team possession (Wyscout possessions joined across disruptions), per match
      team_in_possession_id, phase, phase_out, side ('in' = the row's team has the ball, 'out' = defending)
      is_disruption, rule (which rule gave the label), regain_half (transition rows: 'own' / 'opponent')
      phase_index          1, 2, ... per match (one phase = consecutive rows with the same chain, team and label)
      ball_x, ball_y, ball_end_x, ball_end_y   in the team-in-possession frame
    Non-ball rows other than fouls (game_interruption, offside) keep NULL labels.
    """
    cfg = dict(DEFAULT_CONFIG, **(config or {}))
    if events is None or len(events) == 0:
        return pd.DataFrame()
    out = [_label_match(m, cfg) for _, m in events.groupby("match_id", sort=False)]
    return pd.concat(out, ignore_index=True)


def _match_arrays(m):
    """The columns the rules read, as plain Python lists (fast to index in loops)."""
    def floats(col):
        return [float(v) if not pd.isna(v) else math.nan for v in m[col]]

    def opt(col):
        """Nullable column as Python values (numpy bools become True / False so `is True` works)."""
        return [None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in m[col]]

    a = {
        "n": len(m),
        "tp": [str(v).lower() for v in m["type_primary"]],
        "tags": [set(v) if v is not None else set() for v in m["tags"]],
        "team": [int(v) if not pd.isna(v) else 0 for v in m["team_id"]],
        "t": floats("ts"),
        "period": [int(v) for v in m["period_order"]],
        "x": floats("loc_x"), "y": floats("loc_y"), "ex": floats("end_x"), "ey": floats("end_y"),
        "pid": [None if pd.isna(v) else int(v) for v in m["possession_id"]],
        "pteam": [None if pd.isna(v) else int(v) for v in m["possession_team_id"]],
        "accurate": opt("pass_accurate"),
        "kept": opt("ground_duel_kept_possession"),
        "recovered": opt("ground_duel_recovered_possession"),
        "xg": floats("shot_xg"),
        "shot_is_goal": opt("shot_is_goal"),
    }
    n = a["n"]
    # end (0, 0) is a null sentinel, not the corner flag
    for i in range(n):
        if a["ex"][i] == 0 and a["ey"][i] == 0:
            a["ex"][i] = a["ey"][i] = math.nan
    a["ball"] = [a["tp"][i] not in NON_BALL_TYPES for i in range(n)]
    a["shot"] = [_is_shot(a["tp"][i], a["tags"][i]) for i in range(n)]
    a["goal"] = [_is_goal(a["tp"][i], a["tags"][i], a["shot_is_goal"][i]) for i in range(n)]
    a["control"] = [
        a["ball"][i] and (
            a["tp"][i] in CONTROL_TYPES
            or (a["tp"][i] in ("interception", "duel", "goalkeeper_exit")
                and (bool(a["tags"][i] & WON_BALL_TAGS) or a["kept"][i] is True or a["recovered"][i] is True)))
        for i in range(n)
    ]
    a["completed_pass"] = [a["tp"][i] in PASS_TYPES and a["accurate"][i] is True for i in range(n)]
    a["header"] = [a["completed_pass"][i] and "head_pass" in a["tags"][i] for i in range(n)]
    return a


def _spells(a, cfg):
    """Ball-in-play spell of every ball row (-1 for non-ball rows)."""
    tp, t, period = a["tp"], a["t"], a["period"]
    spell = [-1] * a["n"]
    cur, prev, ended = -1, None, True
    for i in range(a["n"]):
        if not a["ball"][i]:
            if tp[i] in SPELL_END_TYPES:
                ended = True
            continue
        if tp[i] == "shot_against":
            # the keeper's copy of a shot belongs with the shot, even when that shot was a goal
            if prev is not None and period[i] == period[prev]:
                spell[i] = spell[prev]
                continue
        new = (ended or tp[i] in RESTART_TYPES or prev is None or period[i] != period[prev]
               or (t[i] - t[prev] > cfg["out_of_play_gap_s"]))
        if new:
            cur += 1
        spell[i] = cur
        ended = a["goal"][i] or tp[i] == "own_goal"
        prev = i
    return spell


def _blocks(a, spell):
    """Consecutive ball rows of one Wyscout possession (rows without a possession form their own blocks)."""
    blocks = []
    for i in range(a["n"]):
        if spell[i] < 0 or a["tp"][i] == "shot_against":
            continue
        key = (spell[i], a["pid"][i])
        if blocks and blocks[-1]["key"] == key:
            blocks[-1]["rows"].append(i)
        else:
            owner = a["pteam"][i] if a["pid"][i] is not None else None
            blocks.append({"key": key, "spell": spell[i], "owner": owner, "rows": [i]})
    return blocks


def _label_match(m, cfg):
    m = m.sort_values(["period_order", "ts", "event_id"]).reset_index(drop=True)
    a = _match_arrays(m)
    n = a["n"]
    spell = _spells(a, cfg)
    blocks = _blocks(a, spell)

    # per-row results
    r = {
        "label": [None] * n, "owner": [None] * n, "chain": [None] * n, "disrupt": [False] * n,
        "rule": [None] * n, "regain_half": [None] * n,
        "bx": [math.nan] * n, "by": [math.nan] * n, "bex": [math.nan] * n, "bey": [math.nan] * n,
    }

    def set_frame(i, owner):
        """Ball position of row i in the frame of `owner` (the team in possession)."""
        own = owner is None or a["team"][i] == owner
        r["bx"][i] = a["x"][i] if own else 100.0 - a["x"][i]
        r["by"][i] = a["y"][i] if own else 100.0 - a["y"][i]
        r["bex"][i] = a["ex"][i] if own else 100.0 - a["ex"][i]
        r["bey"][i] = a["ey"][i] if own else 100.0 - a["ey"][i]

    def next_ball_time(i):
        """Time of the next ball row in the same spell (or the stop row that ended it), else row i's own time."""
        j = i + 1
        while j < n and a["period"][j] == a["period"][i]:
            if a["t"][j] - a["t"][i] > cfg["out_of_play_gap_s"]:
                break
            if spell[j] == spell[i] or a["tp"][j] in SPELL_END_TYPES:
                return a["t"][j]
            if spell[j] >= 0:
                break
            j += 1
        return a["t"][i]

    chain_index = -1
    chain = None          # state of the current team possession
    carry = None          # phase state carried into a continuation block (direct / finish / set_play)
    last_owner = None     # team in possession of the last labelled block in this spell
    last_label = None
    cur_spell = None

    for b, blk in enumerate(blocks):
        rows, owner, s = blk["rows"], blk["owner"], blk["spell"]
        if s != cur_spell:
            cur_spell, last_owner, last_label, carry = s, None, None, None

        # contested rows outside any Wyscout possession
        if owner is None:
            k = 0
            kicker = a["team"][rows[0]]
            if a["tp"][rows[0]] in RESTART_TYPES and kicker != 0:
                # a restart Wyscout left outside any possession (mostly goal kicks straight into a header): the
                # kicking team's set play = the restart plus the contested rows up to the next controlled action
                # (user rule 2026-11-30). It opens the kicker's team possession, so winning the header is a regain.
                chain_index += 1
                chain = {"owner": kicker, "t0": a["t"][rows[0]], "passes": a["completed_pass"][rows[0]],
                         "headers": 0, "entry_t": None}
                while k < len(rows) and (k == 0 or not a["control"][rows[k]]):
                    i = rows[k]
                    set_frame(i, kicker)
                    r["label"][i], r["owner"][i], r["chain"][i] = "set_play", kicker, chain_index
                    r["rule"][i] = "set_play_no_possession"
                    k += 1
                last_owner, last_label, carry = kicker, "set_play", None
            for i in rows[k:]:
                set_frame(i, None)
                r["label"][i], r["rule"][i] = "chaotic", "no_possession"
            continue

        for i in rows:
            set_frame(i, owner)

        # 1. disruption: a short opponent block inside the attack's direct / finish / set_play
        nxt = next((bb for bb in blocks[b + 1:] if bb["spell"] == s and bb["owner"] is not None), None)
        if (carry is not None and last_owner is not None and last_owner != owner
                and nxt is not None and nxt["owner"] == last_owner
                and sum(1 for i in rows if a["control"][i] and a["team"][i] == owner) <= cfg["disrupt_max_controls"]
                and a["t"][nxt["rows"][0]] - a["t"][rows[0]] <= cfg["disrupt_max_s"]):
            for i in rows:
                set_frame(i, last_owner)
                r["label"][i], r["owner"][i], r["chain"][i] = carry["phase"], last_owner, chain_index
                r["disrupt"][i], r["rule"][i] = True, "disruption"
            continue

        restart_start = a["tp"][rows[0]] in RESTART_TYPES
        continuation = (not restart_start) and last_owner == owner
        regain = (not restart_start) and last_owner is not None and last_owner != owner

        # 2. a clearance that starts the block is the defending action of the attacking team's phase
        k0 = 0
        if regain and last_label is not None:
            attacker = last_owner
            while k0 < len(rows) and a["team"][rows[k0]] == owner and a["tp"][rows[k0]] == "clearance":
                i = rows[k0]
                set_frame(i, attacker)
                r["label"][i], r["owner"][i], r["chain"][i], r["rule"][i] = last_label, attacker, chain_index, "clearance"
                k0 += 1
            if k0 == len(rows):
                continue  # the block was only the clearance

        if not continuation:
            chain_index += 1
            chain = {"owner": owner, "t0": a["t"][rows[k0]], "passes": 0, "headers": 0, "entry_t": None}
            carry_in = None
        else:
            carry_in = carry
        body = rows[k0:]
        for i in body:
            r["owner"][i], r["chain"][i] = owner, chain_index

        fin = _finish_rows(a, r, body, owner, chain, next_ball_time, cfg)
        sp_cut = _set_play(a, r, body, owner, restart_start, carry_in, cfg)
        direct_state, direct_used = _direct(a, r, body, owner, chain, fin, carry_in, next_ball_time, cfg)
        if regain and not direct_used:
            _transition(a, r, body, owner, cfg)
        settled = _settled(a, body, owner, chain, next_ball_time(body[-1]), cfg)
        for i in body:
            if r["label"][i] is None and a["team"][i] == owner:
                if settled:
                    r["label"][i] = "finish" if fin[i] else "build_up"
                    r["rule"][i] = r["rule"][i] or r["label"][i]
                else:
                    r["label"][i], r["rule"][i] = "chaotic", "unsettled"
        _fill_contest_rows(r, body, sp_cut)

        # carry the phase into a possible continuation block of the same team
        own_rows = [i for i in body if a["team"][i] == owner]
        end_label = r["label"][own_rows[-1]] if own_rows else r["label"][body[-1]]
        carry = None
        if end_label in ("direct", "finish", "set_play"):
            carry = {"phase": end_label, "direct": direct_state if end_label == "direct" else None,
                     "set_play": r.get("_sp") if end_label == "set_play" else None}
        last_owner, last_label = owner, r["label"][body[-1]]

    _label_attached_rows(a, r, spell)
    return _assemble(m, a, r, spell, cfg)


def _finish_rows(a, r, rows, owner, chain, next_ball_time, cfg):
    """fin[i]: own row i is part of a final-third visit that counts as finish.

    A visit = consecutive own actions with the ball in the final third (the other team's rows do not break it; the
    team's first action back outside ends it). The whole visit is finish when it reaches the box (an action in the
    box, a pass / carry ending in the box, or a shot) or has >= finish_min_actions own actions and lasts
    >= finish_min_s (from its first action to the team's next action outside, or to the end of the block).
    A visit still open at the block end is carried in the chain to a continuation block (after a disruption).
    config finish_rule = "held" switches back to the earlier rule (ball held in the final third >= 1 s)."""
    if cfg["finish_rule"] == "held":
        return _final_third_held(a, r, rows, owner, chain, cfg)
    ft = cfg["final_third_x"]
    fin = {i: False for i in rows}

    def close(v, t_end):
        ok = v["box"] or (len(v["rows"]) >= cfg["finish_min_actions"] and t_end - v["t0"] >= cfg["finish_min_s"])
        if ok:
            for j in v["rows"]:
                if j in fin:
                    fin[j] = True
        return ok

    visit = chain.get("visit")
    for i in rows:
        if a["team"][i] != owner:
            continue
        if r["bx"][i] >= ft:
            if visit is None:
                visit = {"t0": a["t"][i], "rows": [], "box": False}
            visit["rows"].append(i)
            if a["shot"][i] or _in_box(r["bx"][i], r["by"][i]) or _in_box(r["bex"][i], r["bey"][i]):
                visit["box"] = True
        elif visit is not None:
            close(visit, a["t"][i])
            visit = None
    if visit is not None:
        close(visit, next_ball_time(rows[-1]))
    chain["visit"] = visit
    return fin


def _final_third_held(a, r, rows, owner, chain, cfg):
    """held[i]: the team has had the ball in the final third for >= finish_settle_s at its own row i.
    The entry time carries across the chain (a pass or carry into the final third starts the clock)."""
    held = {}
    ft = cfg["final_third_x"]
    for i in rows:
        held[i] = False
        if a["team"][i] != owner:
            continue
        if r["bx"][i] >= ft:
            if chain["entry_t"] is None:
                chain["entry_t"] = a["t"][i]
        else:
            chain["entry_t"] = None
        held[i] = chain["entry_t"] is not None and a["t"][i] - chain["entry_t"] >= cfg["finish_settle_s"]
        if r["bx"][i] < ft and not _nan(r["bex"][i]) and r["bex"][i] >= ft:
            chain["entry_t"] = a["t"][i]
    return held


def _dangerous_restart(a, r, rows, owner, cfg):
    """The old 'qualifying' rule: which restarts are dangerous set plays (the rest end at first reception)."""
    i0 = rows[0]
    tp, tags = a["tp"][i0], a["tags"][i0]
    if tp in ("corner", "penalty"):
        return True
    if tp == "throw_in":
        return _in_box(r["bex"][i0], r["bey"][i0])
    if tp != "free_kick":
        return False  # goal kicks
    if "free_kick_shot" in tags or "free_kick_cross" in tags:
        return True
    if r["bx"][i0] < cfg["halfway_x"]:
        return False
    if _wide(r["by"][i0]):
        return True
    for i in rows:
        if a["t"][i] - a["t"][i0] > cfg["fk_cross_window_s"]:
            break
        if a["team"][i] == owner and ("cross" in a["tags"][i] or "pass_to_penalty_area" in a["tags"][i] or a["shot"][i]):
            return True
    return _in_box(r["bex"][i0], r["bey"][i0])


def _set_play(a, r, rows, owner, restart_start, carry_in, cfg):
    """Label set_play rows. Returns the position in `rows` where the set play ended (None if it never started or
    ran to the block end). Stores the set-play state in r['_sp'] so a disruption can carry it on."""
    r["_sp"] = None
    if restart_start:
        sp = {"t0": a["t"][rows[0]], "dangerous": _dangerous_restart(a, r, rows, owner, cfg)}
    elif carry_in is not None and carry_in["phase"] == "set_play" and carry_in["set_play"]             and carry_in["set_play"]["dangerous"]:
        sp = carry_in["set_play"]
    else:
        return None
    if sp is None:
        return None
    r["_sp"] = sp
    if not sp["dangerous"]:
        # the restart itself, plus any contested rows before the next controlled action by either team
        r["label"][rows[0]], r["rule"][rows[0]] = "set_play", "set_play_restart"
        for k in range(1, len(rows)):
            if a["control"][rows[k]]:
                return k
            r["label"][rows[k]], r["rule"][rows[k]] = "set_play", "set_play_restart"
        return None
    for k, i in enumerate(rows):
        first = restart_start and k == 0
        if a["t"][i] - sp["t0"] > cfg["set_play_max_s"] or (
                not first and a["team"][i] == owner and r["bx"][i] < cfg["halfway_x"]):
            return k  # timed out, or the attack played it back past halfway
        r["label"][i], r["rule"][i] = "set_play", "set_play_dangerous"
    return None


def _long_ball(a, r, i, owner, cfg):
    if a["team"][i] != owner or a["tp"][i] != "pass" or "cross" in a["tags"][i]:
        return False
    if r["bx"][i] >= cfg["halfway_x"] or _nan(r["bex"][i]):
        return False
    dx = (r["bex"][i] - r["bx"][i]) * M_PER_X
    dy = abs(r["bey"][i] - r["by"][i]) * M_PER_Y
    return dx >= cfg["direct_min_dx_m"] and dy <= cfg["switch_dy_ratio"] * dx


def _settled_counts(passes, headers, seconds, cfg):
    return (passes >= cfg["settled_min_passes"] and headers <= cfg["settled_max_headers"]) \
        or seconds >= cfg["settled_min_s"]


def _direct(a, r, rows, owner, chain, fin, carry_in, next_ball_time, cfg):
    """Label direct rows. Returns (state at the block end or None, whether direct was used in this block).
    `chain` passes / headers are updated here as the rows are walked (they feed the look-back test)."""
    state = carry_in["direct"] if carry_in is not None and carry_in["phase"] == "direct" else None
    used = state is not None
    first_free = next((k for k, i in enumerate(rows) if r["label"][i] is None), len(rows))
    for k, i in enumerate(rows):
        own = a["team"][i] == owner
        if r["label"][i] is not None:
            if own:
                chain["passes"] += a["completed_pass"][i]
                chain["headers"] += a["header"][i]
            continue
        if state is None:
            if own and _long_ball(a, r, i, owner, cfg):
                # look-back: was the possession settled before the long ball? (passes only by default, user rule
                # 2026-11-30: the 5 s clause made almost every long ball after a slow restart build_up)
                seconds = a["t"][i] - chain["t0"] if cfg["direct_lookback_uses_time"] else 0.0
                if _settled_counts(chain["passes"], chain["headers"], seconds, cfg):
                    r["rule"][i] = "long_ball_after_settled"
                else:
                    state = {"t_long": a["t"][i], "passes": 0, "headers": 0}
                    used = True
                    for j in rows[first_free:k]:
                        if r["label"][j] is None:
                            r["label"][j], r["rule"][j] = "direct", "direct_leadup"
                    r["label"][i], r["rule"][i] = "direct", "direct_long_ball"
            if own:
                chain["passes"] += a["completed_pass"][i]
                chain["headers"] += a["header"][i]
            continue
        # inside a direct phase
        if own:
            if _long_ball(a, r, i, owner, cfg):
                state = {"t_long": a["t"][i], "passes": 0, "headers": 0}  # another long ball: restart the clock
                r["label"][i], r["rule"][i] = "direct", "direct_long_ball"
                chain["passes"] += a["completed_pass"][i]
                chain["headers"] += a["header"][i]
                continue
            if fin[i]:
                state = None  # finish takes over: a qualifying final-third visit (same test as settled finish)
                chain["force_settled"] = True
                r["label"][i], r["rule"][i] = "finish", "finish_after_direct"
                chain["passes"] += a["completed_pass"][i]
                chain["headers"] += a["header"][i]
                continue
            if _settled_counts(state["passes"], state["headers"], a["t"][i] - state["t_long"], cfg):
                state = None  # settled again: build_up / finish
                chain["force_settled"] = True
                chain["passes"] += a["completed_pass"][i]
                chain["headers"] += a["header"][i]
                continue
            state["passes"] += a["completed_pass"][i]
            state["headers"] += a["header"][i]
            chain["passes"] += a["completed_pass"][i]
            chain["headers"] += a["header"][i]
        r["label"][i], r["rule"][i] = "direct", "direct"
    return state, used


def _transition(a, r, rows, owner, cfg):
    """After a regain: label the fast forward move from the first controlled action, if it qualifies."""
    start = next((k for k, i in enumerate(rows)
                  if a["team"][i] == owner and a["control"][i] and a["tp"][i] != "clearance"), None)
    if start is None or r["label"][rows[start]] is not None:
        return
    r0 = rows[start]
    x0, t0 = r["bx"][r0], a["t"][r0]
    best, t_best, qualified, end = x0, t0, False, None
    for k in range(start, len(rows)):
        i = rows[k]
        if a["t"][i] - t0 > cfg["transition_max_s"] or r["label"][i] is not None:
            break
        if a["team"][i] == owner:
            far = r["bx"][i] if _nan(r["bex"][i]) else max(r["bx"][i], r["bex"][i])
            if far > best:
                best, t_best = far, a["t"][i]
            shot = a["shot"][i]
            if a["t"][i] - t_best > cfg["transition_stall_s"] and not shot:
                break
            if a["t"][i] - t0 <= cfg["transition_window_s"] and (
                    (best - x0) * M_PER_X >= cfg["transition_min_dx_m"] or shot
                    or _in_box(r["bx"][i], r["by"][i]) or _in_box(r["bex"][i], r["bey"][i])):
                qualified = True
            if shot:
                end = k
                break
        end = k
    if not qualified or end is None:
        return
    half = "own" if x0 < cfg["halfway_x"] else "opponent"
    for k in range(start, end + 1):
        i = rows[k]
        r["label"][i], r["rule"][i], r["regain_half"][i] = "transition", "transition", half


def _settled(a, rows, owner, chain, t_end, cfg):
    """Whole-possession settled test over the chain so far plus this whole block."""
    return chain.get("force_settled", False) or         _settled_counts(chain["passes"], chain["headers"], t_end - chain["t0"], cfg)


def _fill_contest_rows(r, rows, sp_cut):
    """Rows still unlabelled (the other team's rows) take the phase before them, then after them.
    Rows from the set-play cut onwards do not look back into the ended set play."""
    last = None
    for k, i in enumerate(rows):
        if sp_cut is not None and k == sp_cut:
            last = None
        if r["label"][i] is None:
            if last is not None:
                r["label"][i], r["rule"][i] = last, "contest"
        else:
            last = r["label"][i]
    nxt = None
    for i in reversed(rows):
        if r["label"][i] is None:
            if nxt is not None:
                r["label"][i], r["rule"][i] = nxt, "contest"
        else:
            nxt = r["label"][i]
    for i in rows:
        if r["label"][i] is None:
            r["label"][i], r["rule"][i] = "chaotic", "contest"


def _label_attached_rows(a, r, spell):
    """shot_against rows copy the shot before them; fouls copy the play they stopped (else the play after)."""
    n = a["n"]
    for i in range(n):
        if a["tp"][i] not in ("shot_against", "infraction"):
            continue
        src = None
        for j in range(i - 1, -1, -1):
            if a["period"][j] != a["period"][i]:
                break
            if r["label"][j] is not None and a["tp"][j] not in ("shot_against", "infraction"):
                src = j
                break
        if src is None and a["tp"][i] == "infraction":
            for j in range(i + 1, n):
                if a["period"][j] != a["period"][i]:
                    break
                if r["label"][j] is not None:
                    src = j
                    break
        if src is None:
            continue
        r["label"][i], r["owner"][i], r["chain"][i] = r["label"][src], r["owner"][src], r["chain"][src]
        r["disrupt"][i] = r["disrupt"][src]
        r["rule"][i] = a["tp"][i]
        r["_spell_of"] = r.get("_spell_of", {})
        r["_spell_of"][i] = spell[src]
        owner = r["owner"][i]
        own = owner is None or a["team"][i] == owner
        r["bx"][i] = a["x"][i] if own else 100.0 - a["x"][i]
        r["by"][i] = a["y"][i] if own else 100.0 - a["y"][i]


def _assemble(m, a, r, spell, cfg):
    n = a["n"]
    spell_of = r.get("_spell_of", {})
    seg_spell = [spell_of.get(i, spell[i]) for i in range(n)]
    phase_index = [None] * n
    cur, key = 0, None
    for i in range(n):
        if r["label"][i] is None:
            continue
        k = (seg_spell[i], r["chain"][i] if r["owner"][i] is not None else None, r["owner"][i], r["label"][i])
        if k != key:
            cur += 1
            key = k
        phase_index[i] = cur

    out = m.copy()
    out["spell_index"] = pd.array([s if s >= 0 else None for s in spell], dtype="Int64")
    out["chain_index"] = pd.array([c if r["owner"][i] is not None else None for i, c in enumerate(r["chain"])],
                                  dtype="Int64")
    out["team_in_possession_id"] = pd.array(r["owner"], dtype="Int64")
    out["phase"] = pd.array(r["label"], dtype="string")
    out["phase_out"] = pd.array([MIRROR[x] if x else None for x in r["label"]], dtype="string")
    out["side"] = pd.array([
        None if r["label"][i] is None or r["owner"][i] is None
        else ("in" if a["team"][i] == r["owner"][i] else "out") for i in range(n)], dtype="string")
    out["is_disruption"] = r["disrupt"]
    out["rule"] = pd.array(r["rule"], dtype="string")
    out["regain_half"] = pd.array(r["regain_half"], dtype="string")
    out["phase_index"] = pd.array(phase_index, dtype="Int64")
    out["ball_x"], out["ball_y"], out["ball_end_x"], out["ball_end_y"] = r["bx"], r["by"], r["bex"], r["bey"]
    return out


# --- smoothing variant ---------------------------------------------------------------

def final_labels(events, config=None):
    """The labels that get stored: label_events, then smooth_labels when config["smoothing"] is True."""
    cfg = dict(DEFAULT_CONFIG, **(config or {}))
    labelled = label_events(events, cfg)
    if cfg["smoothing"] and len(labelled):
        labelled = smooth_labels(labelled, cfg)
    return labelled


def smooth_labels(labelled, config=None):
    """Smoothing: a build_up / finish phase with fewer than smooth_min_events own rows and shorter than
    smooth_min_s takes the label of the build_up / finish phase before it in the same chain (else the one after).
    Adds `smoothed` (True where the label changed) and renumbers phase_index."""
    cfg = dict(DEFAULT_CONFIG, **(config or {}))
    out = []
    for _, m in labelled.groupby("match_id", sort=False):
        m = m.reset_index(drop=True).copy()
        new_label = m["phase"].copy()
        side = m["side"].fillna("").tolist()
        ts = m["ts"].tolist()
        segs = _segments(m)
        by_chain = {}
        for sg in segs:
            by_chain.setdefault(sg["chain"], []).append(sg)
        for chain, lst in by_chain.items():
            if chain is None:
                continue
            for k, sg in enumerate(lst):
                if sg["label"] not in ("build_up", "finish"):
                    continue
                own = [i for i in sg["rows"] if side[i] == "in"]
                dur = (ts[own[-1]] - ts[own[0]]) if own else 0.0
                if len(own) >= cfg["smooth_min_events"] or dur >= cfg["smooth_min_s"]:
                    continue
                prev_ok = k > 0 and lst[k - 1]["label"] in ("build_up", "finish") and lst[k - 1]["adjacent_next"]
                next_ok = k + 1 < len(lst) and lst[k + 1]["label"] in ("build_up", "finish") and sg["adjacent_next"]
                target = lst[k - 1]["label"] if prev_ok else (lst[k + 1]["label"] if next_ok else None)
                if target and target != sg["label"]:
                    for i in sg["rows"]:
                        new_label[i] = target
                    sg["label"] = target
        m["smoothed"] = (new_label != m["phase"]).fillna(False).to_numpy()
        m["phase"] = new_label
        m["phase_out"] = pd.array([MIRROR[x] if not pd.isna(x) else None for x in new_label], dtype="string")
        m["phase_index"] = _renumber(m)
        out.append(m)
    return pd.concat(out, ignore_index=True)


def _segments_v1(m):
    """Phases of one labelled match as lists of row positions, with their chain and whether the next phase
    follows directly (no other labelled row in between)."""
    segs = []
    for ph, g in m[m["phase_index"].notna()].groupby("phase_index", sort=True):
        rows = list(g.index)
        segs.append({"phase_index": ph, "rows": rows, "label": g["phase"].iloc[0],
                     "chain": None if pd.isna(g["chain_index"].iloc[0]) else int(g["chain_index"].iloc[0])})
    for k, sg in enumerate(segs):
        sg["adjacent_next"] = k + 1 < len(segs) and segs[k + 1]["chain"] == sg["chain"]
    return segs


def _renumber_v1(m):
    idx, cur, key = [], 0, None
    for i in range(len(m)):
        if pd.isna(m.at[i, "phase"]):
            idx.append(None)
            continue
        owner = m.at[i, "team_in_possession_id"]
        chain = m.at[i, "chain_index"]
        k = (m.at[i, "spell_index"] if not pd.isna(m.at[i, "spell_index"]) else None,
             None if pd.isna(chain) else int(chain), None if pd.isna(owner) else int(owner), m.at[i, "phase"])
        # fouls / shot_against rows have no spell of their own: keep them in the phase before
        if pd.isna(m.at[i, "spell_index"]) and key is not None and key[1:] == k[1:]:
            k = key
        if k != key:
            cur += 1
            key = k
        idx.append(cur)
    return pd.array(idx, dtype="Int64")


# --- one row per phase ---------------------------------------------------------------

def build_phases_v1(labelled, config=None):
    """Reference version of build_phases (pandas per row; slow). Same output; kept for the equality check.

    A phase lasts from its first event to the next ball event in the same spell, or to the ball-out / whistle row
    that ended the spell (dead time is excluded). Outcome columns are at team-possession (chain) scope. Positions
    are in the team-in-possession frame (0-100, attacking left to right).
    """
    cfg = dict(DEFAULT_CONFIG, **(config or {}))
    rows_out = []
    for mid, m in labelled.groupby("match_id", sort=False):
        m = m.reset_index(drop=True)
        t = m["ts"].to_numpy(float)
        tp = m["type_primary"].astype(str).to_numpy()
        team = m["team_id"].to_numpy()
        per = m["period_order"].to_numpy()
        spell = m["spell_index"]
        shot = np.array([_is_shot(tp[i], set(m.at[i, "tags"])) for i in range(len(m))])
        goal = np.array([_is_goal(tp[i], set(m.at[i, "tags"]),
                                  (not pd.isna(m.at[i, "shot_is_goal"])) and bool(m.at[i, "shot_is_goal"]))
                         for i in range(len(m))])
        xg = pd.to_numeric(m["shot_xg"], errors="coerce").fillna(0.0).to_numpy()

        # team-possession (chain) outcomes
        chains = m[m["chain_index"].notna()].groupby("chain_index", sort=True)
        c_owner, c_shot, c_goal, c_xg, c_period, c_pids = {}, {}, {}, {}, {}, {}
        for c, g in chains:
            owner = int(g["team_in_possession_id"].iloc[0])
            own = (g["team_id"].to_numpy() == owner)
            idx = g.index.to_numpy()
            c_owner[c], c_period[c] = owner, int(per[idx[0]])
            c_shot[c] = bool(np.any(own & shot[idx]))
            c_goal[c] = bool(np.any(own & goal[idx]))
            c_xg[c] = float(np.sum(xg[idx][own & shot[idx]]))
            c_pids[c] = sorted({int(p) for p in g["possession_id"].dropna()})
        order = sorted(c_owner)
        c_loss = {}
        for c, nxt in zip(order, order[1:] + [None]):
            c_loss[c] = (nxt is not None and c_period[nxt] == c_period[c] and c_owner[nxt] != c_owner[c]
                         and not c_goal[c])

        groups = list(m[m["phase_index"].notna()].groupby("phase_index", sort=True))
        for k, (ph, g) in enumerate(groups):
            idx = g.index.to_numpy()
            first, last = idx[0], idx[-1]
            owner = g["team_in_possession_id"].iloc[0]
            owner = None if pd.isna(owner) else int(owner)
            chain = g["chain_index"].iloc[0]
            chain = None if pd.isna(chain) else int(chain)
            label = g["phase"].iloc[0]
            t_end = _phase_end_time(m, t, tp, spell, per, last, cfg)
            teams = set(int(v) for v in g["team_id"].unique())
            out_team = next(iter(teams - {owner}), None) if owner is not None else None
            if owner is not None and out_team is None:
                other = m.loc[m["team_id"] != owner, "team_id"]
                out_team = int(other.iloc[0]) if len(other) else None
            ex, ey = m.at[last, "ball_end_x"], m.at[last, "ball_end_y"]
            if pd.isna(ex):
                ex, ey = m.at[last, "ball_x"], m.at[last, "ball_y"]
            nxt = groups[k + 1][1] if k + 1 < len(groups) else None
            rg = g["regain_half"].dropna()
            rows_out.append({
                "match_id": int(mid), "phase_id": int(ph), "period": m.at[first, "period"],
                "team_in_possession_id": owner, "team_out_id": out_team,
                "phase": label, "phase_out": MIRROR[label],
                "regain_half": rg.iloc[0] if len(rg) else None,
                "time_start": float(t[first]), "time_end": float(t_end), "duration_s": float(t_end - t[first]),
                "start_x": m.at[first, "ball_x"], "start_y": m.at[first, "ball_y"], "end_x": ex, "end_y": ey,
                "n_events": len(idx),
                "first_event_id": int(m.at[first, "event_id"]), "last_event_id": int(m.at[last, "event_id"]),
                "possession_ids": sorted({int(p) for p in g["possession_id"].dropna()}),
                "chain_index": chain,
                "possession_led_to_shot": c_shot.get(chain) if chain is not None else None,
                "possession_led_to_goal": c_goal.get(chain) if chain is not None else None,
                "possession_xg": c_xg.get(chain) if chain is not None else None,
                "possession_ended_in_loss": c_loss.get(chain) if chain is not None else None,
                "next_phase": nxt["phase"].iloc[0] if nxt is not None else None,
                "next_phase_team_id": (None if nxt is None or pd.isna(nxt["team_in_possession_id"].iloc[0])
                                       else int(nxt["team_in_possession_id"].iloc[0])),
            })
    return pd.DataFrame(rows_out, columns=PHASE_COLUMNS)



# --- fast versions (plain lists; same output as the _v1 functions, checked in tests) -------------------------

def _na_list(series):
    """Column as a plain list with NA -> None."""
    return [None if pd.isna(v) else v for v in series.tolist()]


def _groups_by_phase(pidx):
    """{phase_index: [row positions]} in phase order."""
    groups = {}
    for i, ph in enumerate(pidx):
        if ph is not None:
            groups.setdefault(ph, []).append(i)
    return dict(sorted(groups.items()))


def _segments(m):
    """Phases of one labelled match as lists of row positions, with their chain and whether the next phase
    follows directly (no other labelled row in between)."""
    pidx, phase, chain = _na_list(m["phase_index"]), _na_list(m["phase"]), _na_list(m["chain_index"])
    segs = [{"phase_index": ph, "rows": rows, "label": phase[rows[0]],
             "chain": None if chain[rows[0]] is None else int(chain[rows[0]])}
            for ph, rows in _groups_by_phase(pidx).items()]
    for k, sg in enumerate(segs):
        sg["adjacent_next"] = k + 1 < len(segs) and segs[k + 1]["chain"] == sg["chain"]
    return segs


def _renumber(m):
    phase, owner_l = _na_list(m["phase"]), _na_list(m["team_in_possession_id"])
    chain_l, spell_l = _na_list(m["chain_index"]), _na_list(m["spell_index"])
    idx, cur, key = [], 0, None
    for i in range(len(phase)):
        if phase[i] is None:
            idx.append(None)
            continue
        owner, chain = owner_l[i], chain_l[i]
        k = (spell_l[i], None if chain is None else int(chain), None if owner is None else int(owner), phase[i])
        # fouls / shot_against rows have no spell of their own: keep them in the phase before
        if spell_l[i] is None and key is not None and key[1:] == k[1:]:
            k = key
        if k != key:
            cur += 1
            key = k
        idx.append(cur)
    return pd.array(idx, dtype="Int64")


def build_phases(labelled, config=None):
    """One row per phase from label_events (or smooth_labels) output.

    A phase lasts from its first event to the next ball event in the same spell, or to the ball-out / whistle row
    that ended the spell (dead time is excluded). Outcome columns are at team-possession (chain) scope. Positions
    are in the team-in-possession frame (0-100, attacking left to right).
    """
    cfg = dict(DEFAULT_CONFIG, **(config or {}))
    rows_out = []
    for mid, m in labelled.groupby("match_id", sort=False):
        m = m.reset_index(drop=True)
        n = len(m)
        t = m["ts"].to_numpy(float)
        tp = m["type_primary"].astype(str).to_numpy()
        per = m["period_order"].to_numpy()
        team = _na_list(m["team_id"])
        spell = _na_list(m["spell_index"])
        tags = m["tags"].tolist()
        sig = _na_list(m["shot_is_goal"])
        shot = [_is_shot(tp[i], set(tags[i])) for i in range(n)]
        goal = [_is_goal(tp[i], set(tags[i]), sig[i] is not None and bool(sig[i])) for i in range(n)]
        xg = pd.to_numeric(m["shot_xg"], errors="coerce").fillna(0.0).to_numpy()
        pidx, phase = _na_list(m["phase_index"]), _na_list(m["phase"])
        chain_l, owner_l = _na_list(m["chain_index"]), _na_list(m["team_in_possession_id"])
        regain, poss = _na_list(m["regain_half"]), _na_list(m["possession_id"])
        period, event_id = m["period"].tolist(), m["event_id"].tolist()
        bx, by = _na_list(m["ball_x"]), _na_list(m["ball_y"])
        bex, bey = _na_list(m["ball_end_x"]), _na_list(m["ball_end_y"])

        # team-possession (chain) outcomes
        chain_rows = {}
        for i, c in enumerate(chain_l):
            if c is not None:
                chain_rows.setdefault(c, []).append(i)
        c_owner, c_shot, c_goal, c_xg, c_period = {}, {}, {}, {}, {}
        for c in sorted(chain_rows):
            idx = chain_rows[c]
            owner = int(owner_l[idx[0]])
            own = [i for i in idx if team[i] == owner]
            c_owner[c], c_period[c] = owner, int(per[idx[0]])
            c_shot[c] = any(shot[i] for i in own)
            c_goal[c] = any(goal[i] for i in own)
            c_xg[c] = float(sum(xg[i] for i in own if shot[i]))
        order = sorted(c_owner)
        c_loss = {}
        for c, nxt in zip(order, order[1:] + [None]):
            c_loss[c] = (nxt is not None and c_period[nxt] == c_period[c] and c_owner[nxt] != c_owner[c]
                         and not c_goal[c])

        groups = list(_groups_by_phase(pidx).items())
        for k, (ph, idx) in enumerate(groups):
            first, last = idx[0], idx[-1]
            owner = None if owner_l[first] is None else int(owner_l[first])
            chain = None if chain_l[first] is None else int(chain_l[first])
            label = phase[first]
            t_end = _phase_end_time(m, t, tp, spell, per, last, cfg)
            out_team = None
            if owner is not None:
                out_team = next((int(team[i]) for i in idx if team[i] is not None and int(team[i]) != owner), None)
                if out_team is None:
                    out_team = next((int(v) for v in team if v is not None and v != owner), None)
            ex, ey = bex[last], bey[last]
            if ex is None:
                ex, ey = bx[last], by[last]
            nxt = groups[k + 1][1][0] if k + 1 < len(groups) else None
            rg = next((regain[i] for i in idx if regain[i] is not None), None)
            ckey = chain_l[first]
            rows_out.append({
                "match_id": int(mid), "phase_id": int(ph), "period": period[first],
                "team_in_possession_id": owner, "team_out_id": out_team,
                "phase": label, "phase_out": MIRROR[label], "regain_half": rg,
                "time_start": float(t[first]), "time_end": float(t_end), "duration_s": float(t_end - t[first]),
                "start_x": bx[first], "start_y": by[first], "end_x": ex, "end_y": ey,
                "n_events": len(idx),
                "first_event_id": int(event_id[first]), "last_event_id": int(event_id[last]),
                "possession_ids": sorted({int(poss[i]) for i in idx if poss[i] is not None}),
                "chain_index": chain,
                "possession_led_to_shot": c_shot.get(ckey) if chain is not None else None,
                "possession_led_to_goal": c_goal.get(ckey) if chain is not None else None,
                "possession_xg": c_xg.get(ckey) if chain is not None else None,
                "possession_ended_in_loss": c_loss.get(ckey) if chain is not None else None,
                "next_phase": phase[nxt] if nxt is not None else None,
                "next_phase_team_id": (None if nxt is None or owner_l[nxt] is None else int(owner_l[nxt])),
            })
    return pd.DataFrame(rows_out, columns=PHASE_COLUMNS)


def _phase_end_time(m, t, tp, spell, per, last, cfg):
    """The next ball row in the same spell, or the stop row that closed the spell; else the phase's own last
    event (a restart after a stoppage does not extend the previous phase over the dead time)."""
    nxt = last + 1
    while nxt < len(m) and per[nxt] == per[last]:
        if t[nxt] - t[last] > cfg["out_of_play_gap_s"]:
            break
        if tp[nxt] in SPELL_END_TYPES:
            return t[nxt]
        if pd.isna(spell[nxt]):
            nxt += 1  # a foul or other non-ball row: look past it
            continue
        if pd.isna(spell[last]) or spell[nxt] == spell[last]:
            return t[nxt]
        break
    return t[last]
