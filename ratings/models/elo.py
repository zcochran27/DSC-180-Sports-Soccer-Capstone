"""Elo rating model.

Every team starts at 1500. Before a match the expected score of the home team is

    expected = 1 / (1 + 10 ** (-gap / 400))        where gap = home rating - away rating + hfa

After the match the home team gains (and the away team loses) k * G(margin) * (actual - expected),
where actual is 1 for a win, 0.5 for a draw and 0 for a loss.

Settings of a model (new_model arguments):
    k      size of each rating update
    hfa    home advantage, in rating points
    mov    goal-margin multiplier G: "sqrt" (max(1, sqrt(margin))) or "none" (always 1)
    carry  share of a team's rating above/below 1500 kept when a new season starts
"""
import math

START_RATING = 1500.0


def new_model(k=20.0, hfa=60.0, mov="none", carry=0.75, name=None):
    return {"kind": "elo", "name": name or f"elo_{mov}", "k": k, "hfa": hfa, "mov": mov, "carry": carry,
            "ratings": {}}   # team id -> rating (a team not in here has START_RATING)


def get_rating(model, team):
    return model["ratings"].get(team, START_RATING)


def margin_multiplier(kind, goal_margin):
    """How much to scale the rating change for a win by `goal_margin` goals."""
    if kind == "none" or goal_margin <= 1:
        return 1.0
    if kind == "sqrt":
        return math.sqrt(goal_margin)
    raise ValueError(f"unknown margin-of-victory kind: {kind}")


def start_season(model, year):
    """Pull every rating part of the way back towards 1500."""
    ratings = model["ratings"]
    for team in ratings:
        ratings[team] = START_RATING + model["carry"] * (ratings[team] - START_RATING)


def gap(model, match):
    return get_rating(model, match.home) - get_rating(model, match.away) + model["hfa"]


def update(model, match):
    rating_gap = gap(model, match)
    expected = 1.0 / (1.0 + 10 ** (-rating_gap / 400.0))
    goal_diff = match.hg - match.ag
    actual = 1.0 if goal_diff > 0 else 0.5 if goal_diff == 0 else 0.0
    change = model["k"] * margin_multiplier(model["mov"], abs(goal_diff)) * (actual - expected)
    model["ratings"][match.home] = get_rating(model, match.home) + change
    model["ratings"][match.away] = get_rating(model, match.away) - change
