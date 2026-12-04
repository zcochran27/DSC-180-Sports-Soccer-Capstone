"""The stats the Poisson rate model adjusts, and how each one is treated.

STATS: every outfield per-match volume stat in wyscout.player_match_stats (the "total_" columns,
without the prefix), minus match/minute counters, goalkeeper stats and combined stats.
COMBINED: stats built from other stats. They are never fitted; their adjusted value is rebuilt from
the adjusted parts (formulas from wyscout/derived.py).

exposure: whose possession share creates the opportunity for the stat ("own" for on-ball stats,
"opponent" for defensive stats). It only decides whether the exponent form of possession is offered
as a candidate; every stat can always use the flexible spline form, picked on validation.
"""
import numpy as np
import pandas as pd

STATS = [
    # shooting and scoring
    "goals", "shots", "shots_on_target", "head_shots", "xg_shot", "penalties", "successful_penalties",
    "touch_in_box",
    # chance creation
    "assists", "second_assists", "third_assists", "xg_assist", "shot_assists", "shot_on_target_assists",
    "key_passes", "successful_key_passes", "smart_passes", "successful_smart_passes",
    "through_passes", "successful_through_passes", "crosses", "successful_crosses",
    "linkup_plays", "successful_linkup_plays",
    # passing
    "passes", "successful_passes", "forward_passes", "successful_forward_passes",
    "back_passes", "successful_back_passes", "lateral_passes", "successful_lateral_passes",
    "vertical_passes", "successful_vertical_passes", "long_passes", "successful_long_passes",
    "progressive_passes", "successful_progressive_passes",
    "passes_to_final_third", "successful_passes_to_final_third", "received_pass",
    # carrying and attacking actions
    "dribbles", "successful_dribbles", "new_successful_dribbles", "progressive_run", "accelerations",
    "attacking_actions", "successful_attacking_actions",
    # duels
    "duels", "duels_won", "new_duels_won", "offensive_duels", "offensive_duels_won", "new_offensive_duels_won",
    "defensive_duels", "defensive_duels_won", "new_defensive_duels_won", "aerial_duels", "aerial_duels_won",
    "field_aerial_duels", "field_aerial_duels_won", "loose_ball_duels", "loose_ball_duels_won",
    "pressing_duels", "pressing_duels_won", "dribbles_against", "dribbles_against_won",
    # defending
    "interceptions", "clearances", "shots_blocked", "sliding_tackles", "successful_sliding_tackles",
    "defensive_actions", "successful_defensive_action", "recoveries", "opponent_half_recoveries",
    "dangerous_opponent_half_recoveries", "counterpressing_recoveries",
    # ball security
    "losses", "own_half_losses", "dangerous_own_half_losses", "missed_balls",
    # set pieces
    "free_kicks", "free_kicks_on_target", "direct_free_kicks", "direct_free_kicks_on_target", "corners",
    # discipline and fouls
    "fouls", "fouls_suffered", "yellow_cards", "red_cards", "direct_red_cards", "offsides",
]

# Chance stats built from event data by chance_origins/ (columns total_<stem> in player_match_stats).
# Not part of STATS, so existing results stay reproducible: pass STATS + CHANCE_STATS to include them
# (INCLUDE_CHANCE_STATS flag in notebooks 00 and 01).
CHANCE_STATS = [
    "chances_involved", "chance_touches", "chance_xg_involved",
    "opp_chances_involved", "opp_chance_touches", "opp_chance_xg_involved", "opp_chance_missed_def_duels",
    "chances_started", "chances_started_xg", "turnover_chances_lost", "turnover_chances_lost_xg",
    "turnover_chances_won", "turnover_chances_won_xg", "set_piece_chances_taken", "set_piece_chances_taken_xg",
]

# The 23 stats of the first pilot (kept for quick runs).
PILOT_STATS = [
    "interceptions", "defensive_duels", "defensive_duels_won", "clearances", "recoveries",
    "opponent_half_recoveries", "shots_blocked", "sliding_tackles", "fouls",
    "passes", "forward_passes", "progressive_passes", "passes_to_final_third",
    "long_passes", "received_pass", "touch_in_box",
    "shots", "shots_on_target", "xg_shot", "key_passes", "dribbles", "offensive_duels", "losses",
]

PENALTY_XG = 0.76      # xg_shot includes penalties; a lone penalty is worth exactly 0.76 xG
COMBINED = {           # name: [(coefficient, base stat), ...]
    "np_goals": [(1, "goals"), (-1, "successful_penalties")],
    "np_xg": [(1, "xg_shot"), (-PENALTY_XG, "penalties")],
    "goals_minus_xg": [(1, "goals"), (-1, "xg_shot")],
    "xa_minus_assists": [(1, "xg_assist"), (-1, "assists")],
    "failed_passes": [(1, "passes"), (-1, "successful_passes")],
    "failed_dribbles": [(1, "dribbles"), (-1, "successful_dribbles")],
    "failed_offensive_duels": [(1, "offensive_duels"), (-1, "offensive_duels_won")],
    "card_weight": [(1, "yellow_cards"), (2, "red_cards")],
}
SIGNED = {"goals_minus_xg", "xa_minus_assists"}     # can be negative: no Poisson-based evaluation

# Parts that can never exceed their whole: weight * part <= whole. Each stat is adjusted on its own,
# so after adjusting, a part is capped at its adjusted whole (in games where raw respects the rule).
# Applied in this order, so a capped whole (goals, penalties) is used for the parts below it.
PART_OF = [
    ("goals", "shots", 1), ("shots_on_target", "shots", 1), ("head_shots", "shots", 1),
    ("penalties", "xg_shot", PENALTY_XG), ("successful_penalties", "penalties", 1),
    ("successful_penalties", "goals", 1),
    ("successful_passes", "passes", 1), ("successful_smart_passes", "smart_passes", 1),
    ("successful_passes_to_final_third", "passes_to_final_third", 1), ("successful_crosses", "crosses", 1),
    ("successful_forward_passes", "forward_passes", 1), ("successful_back_passes", "back_passes", 1),
    ("successful_through_passes", "through_passes", 1), ("successful_key_passes", "key_passes", 1),
    ("successful_vertical_passes", "vertical_passes", 1), ("successful_long_passes", "long_passes", 1),
    ("successful_progressive_passes", "progressive_passes", 1),
    ("successful_lateral_passes", "lateral_passes", 1),
    ("successful_dribbles", "dribbles", 1), ("new_successful_dribbles", "dribbles", 1),
    ("successful_defensive_action", "defensive_actions", 1),
    ("successful_attacking_actions", "attacking_actions", 1),
    ("successful_linkup_plays", "linkup_plays", 1), ("successful_sliding_tackles", "sliding_tackles", 1),
    ("duels_won", "duels", 1), ("new_duels_won", "duels", 1),
    ("defensive_duels_won", "defensive_duels", 1), ("new_defensive_duels_won", "defensive_duels", 1),
    ("offensive_duels_won", "offensive_duels", 1), ("new_offensive_duels_won", "offensive_duels", 1),
    ("aerial_duels_won", "aerial_duels", 1), ("field_aerial_duels_won", "field_aerial_duels", 1),
    ("loose_ball_duels_won", "loose_ball_duels", 1), ("pressing_duels_won", "pressing_duels", 1),
    ("dribbles_against_won", "dribbles_against", 1),
    ("free_kicks_on_target", "free_kicks", 1), ("direct_free_kicks_on_target", "direct_free_kicks", 1),
]

# v4 (accuracy_model.py): these parts are NOT fitted as counts. Their whole keeps its Poisson rate
# model, the accuracy part / whole gets a logistic model, and part_adj = whole_adj x accuracy_adj, so a
# part can never exceed its whole. Chain order: shots_on_target is built before goals (goals per shot on
# target). head_shots, penalties and successful_penalties stay as in v3 (independent fit + PART_OF cap).
ACCURACY_PAIRS = [
    ("shots_on_target", "shots"), ("goals", "shots_on_target"),
    ("successful_passes", "passes"), ("successful_smart_passes", "smart_passes"),
    ("successful_passes_to_final_third", "passes_to_final_third"), ("successful_crosses", "crosses"),
    ("successful_forward_passes", "forward_passes"), ("successful_back_passes", "back_passes"),
    ("successful_through_passes", "through_passes"), ("successful_key_passes", "key_passes"),
    ("successful_vertical_passes", "vertical_passes"), ("successful_long_passes", "long_passes"),
    ("successful_progressive_passes", "progressive_passes"),
    ("successful_lateral_passes", "lateral_passes"),
    ("successful_dribbles", "dribbles"), ("new_successful_dribbles", "dribbles"),
    ("successful_defensive_action", "defensive_actions"),
    ("successful_attacking_actions", "attacking_actions"),
    ("successful_linkup_plays", "linkup_plays"), ("successful_sliding_tackles", "sliding_tackles"),
    ("duels_won", "duels"), ("new_duels_won", "duels"),
    ("defensive_duels_won", "defensive_duels"), ("new_defensive_duels_won", "defensive_duels"),
    ("offensive_duels_won", "offensive_duels"), ("new_offensive_duels_won", "offensive_duels"),
    ("aerial_duels_won", "aerial_duels"), ("field_aerial_duels_won", "field_aerial_duels"),
    ("loose_ball_duels_won", "loose_ball_duels"), ("pressing_duels_won", "pressing_duels"),
    ("dribbles_against_won", "dribbles_against"),
    ("free_kicks_on_target", "free_kicks"), ("direct_free_kicks_on_target", "direct_free_kicks"),
]
ACCURACY_PARTS = {part for part, _ in ACCURACY_PAIRS}

OWN_EXPOSURE = {"passes", "forward_passes", "progressive_passes", "passes_to_final_third",
                "long_passes", "received_pass", "touch_in_box", "shots", "shots_on_target",
                "key_passes", "dribbles", "offensive_duels",
                # chance stats: the team's own chances / the player losing the ball on their own ball
                "chances_involved", "chance_touches", "chance_xg_involved", "chances_started",
                "chances_started_xg", "set_piece_chances_taken", "set_piece_chances_taken_xg",
                "turnover_chances_lost", "turnover_chances_lost_xg"}
OPPONENT_EXPOSURE = {"interceptions", "defensive_duels", "defensive_duels_won", "clearances",
                     "shots_blocked", "sliding_tackles",
                     # chance stats: the opponent's chances / winning the opponent's ball
                     "opp_chances_involved", "opp_chance_touches", "opp_chance_xg_involved",
                     "opp_chance_missed_def_duels", "turnover_chances_won", "turnover_chances_won_xg"}
CONTINUOUS = {"xg_shot", "xg_assist", "np_xg",      # not whole numbers; everything else is a count
              "chance_xg_involved", "opp_chance_xg_involved", "chances_started_xg", "turnover_chances_lost_xg",
              "turnover_chances_won_xg", "set_piece_chances_taken_xg"}


def exposure(stat):
    return "own" if stat in OWN_EXPOSURE else "opponent" if stat in OPPONENT_EXPOSURE else None


def combine(frame, name):
    """Combined stat from its parts (raw or adjusted columns named like the base stats)."""
    return sum(coefficient * frame[stat] for coefficient, stat in COMBINED[name])


def valid_observations(df, stat):
    """Rows with a recorded, finite, nonnegative value and positive minutes (NULL is not zero).
    Integer-count stats must also be whole numbers."""
    values = pd.to_numeric(df[stat], errors="coerce")
    minutes = pd.to_numeric(df["minutes"], errors="coerce")
    valid = np.isfinite(values) & values.ge(0) & np.isfinite(minutes) & minutes.gt(0)
    if stat not in CONTINUOUS:
        valid &= np.isclose(values.fillna(0), values.fillna(0).round(), atol=1e-8, rtol=0)
    return valid
