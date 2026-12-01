"""Chance-origin detection: for every shot and own goal, find the event that started the attack.

Port of the old possession-centric chance_origins.py (OriginFinder) to plain functions on our
wyscout.events columns (see event_data.py). Same rules, windows and seven categories:

    corner, free_kick, throw_in       attacking-team restarts
    goalkeeper_distribution           goal kick or the attacking team's keeper playing it out
    intercepted_pass, tackle          ball won from the opponent
    recovery_other                    loose-ball recovery, deflection or anything unclear

Steps for one match (detect_match):
  1. Drop penalties: a shot with a 'penalty' event in the PENALTY_WINDOW event numbers before it.
  2. Link rebounds: a shot is a rebound of the same team's previous shot within REBOUND_WINDOW event
     numbers if no restart and no completed opponent pass sits between them. Chains collapse to the first shot.
  3. Classify the first shot of each chain (find_origin): the Wyscout set-piece flag first (walk back up to
     RESTART_WALK events to the restart), then the possession rules (possession_origin).
  4. A possession that is only the shot itself is a rebound remnant: step back to the team's previous
     possession and classify again, up to MAX_REBOUND_STEPS times.
  5. The best shot of the chain (a goal first, else the highest xG) is the chance's shot and quality.
  6. Own goals are credited to the team that benefits, using its latest possession.

Fixes compared with the old code (each has a test in tests/test_chance_origins.py):
  - own goals go through the full find_origin (incl. the rebound walk), not only possession_origin;
  - when a possession opens with a duel (two rows share one event_num), the attacking team's row is used;
    a tick counts as a real event if ANY of its rows is one (not only the first row);
  - the best-shot key works with numpy / pandas booleans (the old `is True` test missed them);
  - an interception's related_event_id is only used if it points to an OPPONENT pass (Wyscout sometimes links
    the intercepting team's next pass, which made our own pass the origin and charged nobody);
  - lookups use per-match dicts and sorted lists instead of filtering the whole table each time.

A chance is a dict; detect_events() turns all matches into one DataFrame per output table.
"""
from bisect import bisect_left, bisect_right
from collections import defaultdict

import numpy as np
import pandas as pd

CORNER = "corner"
FREE_KICK = "free_kick"
THROW_IN = "throw_in"
INTERCEPTED_PASS = "intercepted_pass"
TACKLE = "tackle"
GK_DISTRIBUTION = "goalkeeper_distribution"
RECOVERY_OTHER = "recovery_other"
CATEGORIES = [CORNER, FREE_KICK, THROW_IN, GK_DISTRIBUTION, INTERCEPTED_PASS, TACKLE, RECOVERY_OTHER]
SET_PIECES = [CORNER, FREE_KICK]          # what the set-piece stats count
TURNOVERS = [INTERCEPTED_PASS, TACKLE]    # chances that start with the opponent losing the ball

PENALTY_WINDOW = 6       # event numbers before a shot searched for a penalty
REBOUND_WINDOW = 6       # event numbers before a shot searched for the same team's earlier shot
RESTART_WALK = 60        # event numbers walked back from a flagged shot to find its restart
MAX_REBOUND_STEPS = 4    # how many earlier possessions a lone-shot possession may step back

RESTART_TYPES = {"corner", "free_kick", "throw_in", "goal_kick"}
FILLER_TYPES = {"game_interruption", "offside", "fairplay"}
GK_OPEN_TYPES = {"pass", "goalkeeper_exit", "clearance"}
SET_PIECE_FLAGS = [("is_shot_after_corner", "corner", CORNER),
                   ("is_shot_after_free_kick", "free_kick", FREE_KICK),
                   ("is_shot_after_throw_in", "throw_in", THROW_IN)]


# --- small NA-safe helpers ---

def known(value):
    """True if value is not None / NaN / pd.NA."""
    return value is not None and not (isinstance(value, float) and np.isnan(value)) and value is not pd.NA


def same(a, b):
    return known(a) and known(b) and a == b


def is_true(value):
    """True for True / 1 / numpy bool True; False for False, None, NaN."""
    return known(value) and bool(value)


def is_gk(row):
    return row.get("player_position") == "GK"


# --- per-match context ---

def to_records(events):
    """DataFrame -> list of row dicts (much faster than DataFrame.to_dict for wide frames)."""
    names = list(events.columns)
    columns = [events[c].tolist() for c in names]
    return [dict(zip(names, values)) for values in zip(*columns)]


def build_context(match_events):
    """Lookups for one match. match_events: one match's events (DataFrame or list of row dicts), sorted like
    event_data.load_events."""
    rows = to_records(match_events) if isinstance(match_events, pd.DataFrame) else match_events
    ctx = {"rows": rows, "by_id": {}, "by_num": defaultdict(list), "poss_rows": defaultdict(list),
           "poss_team": {}, "period_rows": defaultdict(list), "period_nums": defaultdict(list)}
    for pos, row in enumerate(rows):
        row["_pos"] = pos
        ctx["by_id"].setdefault(row["event_id"], row)
        ctx["by_num"][(row["period"], row["event_num"])].append(row)
        ctx["period_rows"][row["period"]].append(row)
        ctx["period_nums"][row["period"]].append(row["event_num"])
        pid = row.get("possession_id")
        if known(pid):
            ctx["poss_rows"][pid].append(row)
            if pid not in ctx["poss_team"] and known(row.get("possession_team_id")):
                ctx["poss_team"][pid] = row["possession_team_id"]
    return ctx


def rows_between(ctx, period, low, high):
    """Rows of a period with low <= event_num < high (rows are in time order)."""
    nums = ctx["period_nums"][period]
    return ctx["period_rows"][period][bisect_left(nums, low):bisect_left(nums, high)]


def rows_up_to(ctx, period, high):
    """Rows of a period with event_num <= high."""
    nums = ctx["period_nums"][period]
    return ctx["period_rows"][period][:bisect_right(nums, high)]


def event_at(ctx, period, event_num, prefer_team=None):
    """The row at (period, event_num). Duels share an event_num: prefer_team picks that team's row."""
    cand = ctx["by_num"].get((period, event_num))
    if not cand:
        return None
    if prefer_team is not None:
        for row in cand:
            if same(row.get("team_id"), prefer_team):
                return row
    return cand[0]


def prev_meaningful_event(ctx, period, min_event_num):
    """Walk back from min_event_num to the first tick with a real event (not an interruption / offside /
    fair-play row). A tick counts if any of its rows is real (fix: the old code only looked at the first row)."""
    num = min_event_num - 1
    while num >= 1:
        for row in ctx["by_num"].get((period, num), []):
            if row["type_primary"] not in FILLER_TYPES:
                return row
        num -= 1
    return None


def possession_rows(ctx, possession_id):
    return ctx["poss_rows"].get(possession_id, []) if known(possession_id) else []


# --- classification ---

def restart_origin(ctx, shot):
    """If the shot has a Wyscout set-piece flag, walk back to that restart. Returns (row, category) or None."""
    for flag, target_type, category in SET_PIECE_FLAGS:
        if is_true(shot.get(flag)):
            num = int(shot["event_num"])
            for _ in range(RESTART_WALK):
                num -= 1
                row = event_at(ctx, shot["period"], num, prefer_team=shot["team_id"])
                if row is None:
                    break
                if row["type_primary"] == target_type:
                    return row, category
            return None  # flag set but restart not found: fall through to the possession rules
    return None


def first_of_possession(rows, team):
    """First row of a possession; if a duel pair opens it, the given team's row (fix)."""
    first = rows[0]
    for row in rows:
        if row["period"] != first["period"] or row["event_num"] != first["event_num"]:
            break
        if same(row.get("team_id"), team):
            return row
    return first


def intercepted_pass_event(ctx, interception, def_team):
    """The opponent pass our interception cut out: via related_event_id if that is an opponent pass, else the
    nearest opponent pass in the 4 event numbers before. None if not found."""
    related = interception.get("related_event_id")
    if known(related) and related != 0:
        row = ctx["by_id"].get(related)
        # fix: the related event must be the OPPONENT's pass (Wyscout sometimes links our next pass)
        if row is not None and row["type_primary"] == "pass" and same(row.get("team_id"), def_team):
            return row
    num = int(interception["event_num"])
    for k in range(1, 5):
        row = event_at(ctx, interception["period"], num - k, prefer_team=def_team)
        if row is not None and same(row.get("team_id"), def_team) and row["type_primary"] == "pass":
            return row
    return None


def possession_origin(ctx, shot):
    """Classify from the shot's possession and how the ball changed hands. Returns (row, category)."""
    poss_team = shot["team_id"]
    def_team = shot.get("opponent_team_id")
    rows = possession_rows(ctx, shot.get("possession_id"))
    if not rows:
        return shot, RECOVERY_OTHER
    first = first_of_possession(rows, poss_team)
    ftype = first["type_primary"]

    # 1. The possession opens on a restart.
    if ftype == "corner":
        return first, CORNER
    if ftype == "free_kick":
        return first, FREE_KICK
    if ftype == "throw_in":
        return first, THROW_IN
    if ftype == "goal_kick":
        return first, GK_DISTRIBUTION
    # 2. The attacking team's keeper plays it out.
    if is_gk(first) and same(first.get("team_id"), poss_team) and ftype in GK_OPEN_TYPES:
        return first, GK_DISTRIBUTION
    # 3. Ball won at the start of the possession.
    if ftype == "interception" and same(first.get("team_id"), poss_team):
        lost_pass = intercepted_pass_event(ctx, first, def_team)
        return (lost_pass if lost_pass is not None else first), INTERCEPTED_PASS
    if ftype == "duel" and same(first.get("team_id"), poss_team):
        return first, TACKLE
    # 4. The tick just before the possession: our keeper distributing, or how the opponent lost it.
    min_num = min(r["event_num"] for r in rows if r["period"] == first["period"])
    prev = prev_meaningful_event(ctx, first["period"], min_num)
    if prev is not None:
        boundary = ctx["by_num"][(first["period"], prev["event_num"])]
        for row in boundary:
            if (same(row.get("team_id"), poss_team) and is_gk(row)
                    and row["type_primary"] in GK_OPEN_TYPES | {"goal_kick"}):
                return row, GK_DISTRIBUTION
        opp = [row for row in boundary if same(row.get("team_id"), def_team)]
        if opp:
            if opp[0]["type_primary"] == "pass":
                return opp[0], INTERCEPTED_PASS
            if opp[0]["type_primary"] == "duel":
                return opp[0], TACKLE
    # 5. Anything else.
    return first, RECOVERY_OTHER


def prior_same_team_possession(ctx, shot):
    """A copy of the shot moved onto the shooting team's possession just before the shot's possession
    (used when that possession is only the shot itself). None if there is none."""
    period = shot["period"]
    rows = [r for r in possession_rows(ctx, shot.get("possession_id")) if r["period"] == period]
    min_num = min(r["event_num"] for r in rows) if rows else int(shot["event_num"])
    for row in reversed(rows_between(ctx, period, 1, min_num)):
        pid = row.get("possession_id")
        if known(pid) and same(ctx["poss_team"].get(pid), shot["team_id"]):
            return {**shot, "possession_id": pid}
    return None


def find_origin(ctx, shot, depth=0):
    """Origin of one shot. Returns (origin_row, category)."""
    restart = restart_origin(ctx, shot)
    if restart is not None:
        return restart
    origin, category = possession_origin(ctx, shot)
    if origin["type_primary"] == "shot" and depth < MAX_REBOUND_STEPS:
        prior = prior_same_team_possession(ctx, shot)
        if prior is not None:
            return find_origin(ctx, prior, depth + 1)
    return origin, category


# --- penalties, rebounds, own goals ---

def is_penalty_context(ctx, shot):
    num = int(shot["event_num"])
    return any(r["type_primary"] == "penalty" for r in rows_between(ctx, shot["period"], num - PENALTY_WINDOW, num))


def rebound_parent(ctx, shot):
    """The same team's earlier shot this one follows up, or None."""
    num, team, period = int(shot["event_num"]), shot["team_id"], shot["period"]
    prior = [r for r in rows_between(ctx, period, num - REBOUND_WINDOW, num)
             if r["type_primary"] == "shot" and same(r.get("team_id"), team)]
    if not prior:
        return None
    parent = prior[-1]
    between = rows_between(ctx, period, parent["event_num"] + 1, num)
    if any(r["type_primary"] in RESTART_TYPES for r in between):
        return None
    if any(r["type_primary"] == "pass" and not same(r.get("team_id"), team) and is_true(r.get("pass_accurate"))
           for r in between):
        return None
    return parent


def beneficiary_shot(ctx, own_goal):
    """A stand-in shot for an own goal: the benefiting team, on its latest possession up to the own goal."""
    beneficiary, scorer = own_goal.get("opponent_team_id"), own_goal.get("team_id")
    synth = {**own_goal, "team_id": beneficiary, "opponent_team_id": scorer,
             "is_shot_after_corner": False, "is_shot_after_free_kick": False, "is_shot_after_throw_in": False}
    for row in reversed(rows_up_to(ctx, own_goal["period"], int(own_goal["event_num"]))):
        pid = row.get("possession_id")
        if known(pid) and same(ctx["poss_team"].get(pid), beneficiary):
            synth["possession_id"] = pid
            break
    return synth


def shot_quality(shot):
    """Sort key for the best shot of a chain: goals first, then xG (fix: works with numpy booleans)."""
    xg = shot.get("shot_xg")
    return (1 if is_true(shot.get("shot_is_goal")) else 0, float(xg) if known(xg) else 0.0)


# --- one match ---

def detect_match(match_events):
    """All chances of one match. Returns (ctx, list of chance dicts).

    Each chance dict has: shot (best shot row), root (first shot of the chain), last (last shot or the own
    goal), chain (shot rows), origin (row), category, is_own_goal.
    """
    ctx = build_context(match_events)
    shots = [r for r in ctx["rows"] if r["type_primary"] == "shot" and not is_penalty_context(ctx, r)]
    shot_ids = {r["event_id"] for r in shots}
    parent_of = {}
    for shot in shots:
        parent = rebound_parent(ctx, shot)
        if parent is not None and parent["event_id"] in shot_ids:
            parent_of[shot["event_id"]] = parent["event_id"]

    def root(sid):
        seen = set()
        while sid in parent_of and sid not in seen:
            seen.add(sid)
            sid = parent_of[sid]
        return sid

    chains = defaultdict(list)
    for shot in shots:
        chains[root(shot["event_id"])].append(shot)

    chances = []
    for root_id, chain in chains.items():
        root_shot = ctx["by_id"][root_id]
        origin, category = find_origin(ctx, root_shot)
        chances.append({"shot": max(chain, key=shot_quality), "root": root_shot,
                        "last": max(chain, key=lambda r: r["_pos"]), "chain": chain,
                        "origin": origin, "category": category, "is_own_goal": False})

    for own_goal in (r for r in ctx["rows"] if r["type_primary"] == "own_goal"):
        if not (known(own_goal.get("team_id")) and known(own_goal.get("opponent_team_id"))):
            continue
        synth = beneficiary_shot(ctx, own_goal)
        origin, category = find_origin(ctx, synth)   # fix: full find, incl. the rebound walk
        chances.append({"shot": synth, "root": synth, "last": own_goal, "chain": [own_goal],
                        "origin": origin, "category": category, "is_own_goal": True})
    return ctx, chances
