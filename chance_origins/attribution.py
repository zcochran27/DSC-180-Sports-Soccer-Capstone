"""Who the chance is charged to and credited to, read straight from the origin event.

turnover          the chance starts with the opponent losing the ball: category intercepted_pass or tackle
turnover_player   the defending-team player who LOST the ball
turnover_starter  the attacking-team player who WON the ball
origin_player     the player who made the origin event, if it is the attacking team's (chances started,
                  set-piece taker for corners and free kicks)

This replaces the earlier event pipeline's step that relabelled interceptions as duels and clearances as failed
passes before deciding the turnover columns; origin_category itself is never changed.
"""
from chance_origins.detect import TACKLE, TURNOVERS, known, same


def player(value):
    """A real player id, or None (Wyscout uses 0 for 'no player')."""
    return int(value) if known(value) and value != 0 else None


def duel_opponent(row):
    return player(row.get("ground_duel_opponent_id")) or player(row.get("aerial_duel_opponent_id"))


def first_attacking_player(window, origin, attacking_team):
    """Player of the first attacking-team event after the origin inside the chance window."""
    for row in window:
        if row["_pos"] > origin["_pos"] and same(row.get("team_id"), attacking_team) and player(row.get("player_id")):
            return player(row["player_id"])
    return None


def duel_partner(origin, same_tick):
    """Player on the other row of a duel pair (both rows share one event_num)."""
    for row in same_tick:
        if row["type_primary"] == "duel" and not same(row.get("team_id"), origin.get("team_id")):
            if player(row.get("player_id")):
                return player(row["player_id"])
    return None


def turnover_fields(origin, category, attacking_team, window, same_tick=()):
    """(turnover, turnover_player, turnover_starter) for one chance. same_tick: every row at the origin's
    (period, event_num), used to find the other player of a duel when the origin row does not name them.
    When the event that won the ball has no player, the starter is the first attacking player after it."""
    if category not in TURNOVERS:
        return False, None, None
    next_attacker = first_attacking_player(window, origin, attacking_team)
    other = (duel_opponent(origin) or duel_partner(origin, same_tick)) if category == TACKLE else None
    if same(origin.get("team_id"), attacking_team):
        # our interception (the lost pass was not found) or our won duel
        return True, other, player(origin.get("player_id")) or next_attacker
    # the opponent's lost pass or lost duel
    return True, player(origin.get("player_id")), other or next_attacker


def origin_player(origin, attacking_team):
    """The origin event's player when the origin belongs to the attacking team, else None."""
    return player(origin.get("player_id")) if same(origin.get("team_id"), attacking_team) else None
