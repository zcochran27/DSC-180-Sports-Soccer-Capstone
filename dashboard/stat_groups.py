"""Which stats the dashboard shows: five coach categories (Buildup, Chance creation, Finishing, Defending, Dribbling;
keepers: Buildup and Goalkeeping), with the stats of each category per position group, as chosen by the coaching
staff.

Most stats are `final_<name>` columns of wyscout.player_term_gold_stats (see gold_stats/stat_list.py): the
context-adjusted value, with the low-minute ridge estimate for 150-750 minute seasons. DERIVED stats are ratios of
those columns, computed in players.add_derived.

    STATS            name -> label, unit, direction, plain-words tooltip
    DERIVED          name -> numerator / denominator columns, scale and the minimum denominator count
    CATEGORIES       the categories in display order
    CATEGORY_STATS   position group -> category -> its stats

A category score (the "index") is a weighted mean of the percentiles of the category's stats (weights: TIERS
below), leaving out "style" stats (pass / dribble / duel risk scores, risky-pass share, the phase shares), which
describe how a player plays rather than how well (players.add_category_scores). The finder sorts on the scores;
the profile shows every stat of a category.

direction: "higher" (more is better), "lower" (less is better; percentiles are flipped so a high percentile is
always good) or "style" (neither; shown in grey, not flipped, not in the score).
Coaches' feedback should change this file, not the app.
"""

CATEGORIES = ["Buildup", "Chance creation", "Finishing", "Defending", "Dribbling", "Goalkeeping"]
OUTFIELD_CATEGORIES = CATEGORIES[:5]
GK_CATEGORIES = ["Buildup", "Goalkeeping"]

# What each index means, in coaches' words (definitions tab): intro, three points, how to read the score
CATEGORY_TEXT = {
    "Buildup": {
        "intro": "How well the player helps move the ball up the pitch from the back.",
        "points": ["Passes that move the ball forward, and long passes for defenders and holding midfielders.",
                   "Completing passes more often than their difficulty would suggest.",
                   "Keeping the ball: a low turnover rate counts in the player's favour."],
        "read": "A high Buildup score means the player reliably moves the ball forward without giving it away.",
    },
    "Chance creation": {
        "intro": "How much the player sets up shots for teammates.",
        "points": ["Expected assists (xA) and passes that lead straight to a shot.",
                   "Being involved in the moves that end in a chance.",
                   "Getting the ball into the final third, and crosses for wide players."],
        "read": "A high Chance creation score means the player regularly creates shooting chances for others.",
    },
    "Finishing": {
        "intro": "How much the player threatens goal with their own shots.",
        "points": ["Non-penalty expected goals (xG): the quality of chances they get on the end of.",
                   "How often they shoot and get touches in the box.",
                   "Shot quality for attackers, and headed shots for centre-backs and strikers."],
        "read": "A high Finishing score means the player gets into scoring positions and shoots often from them.",
    },
    "Defending": {
        "intro": "How much and how well the player wins the ball back and stops attacks.",
        "points": ["Duels and aerial battles won, interceptions and recoveries.",
                   "Winning duels more often than their difficulty would suggest.",
                   "For back-line players: blocked shots, and few lost duels that lead to a chance against."],
        "read": "A high Defending score means the player wins the ball back often and is rarely beaten in a way "
                "that hurts the team.",
    },
    "Dribbling": {
        "intro": "How much and how well the player carries the ball past opponents.",
        "points": ["Successful dribbles and carries that move the ball forward.",
                   "Success rate, including against harder-than-average dribbles.",
                   "The value their dribbles add, in build-up or near goal."],
        "read": "A high Dribbling score means the player regularly beats opponents and gains ground with the ball.",
    },
    "Goalkeeping": {
        "intro": "How well the keeper stops shots and deals with balls into the box.",
        "points": ["Goals prevented: goals conceded compared with the quality of shots faced.",
                   "Save percentage.",
                   "Coming off the line to claim or clear, and the value of the keeper's actions."],
        "read": "A high Goalkeeping score means the keeper saves more than expected and commands the area.",
    },
}


def _s(label, unit="p90", direction="higher", tip=""):
    return {"label": label, "unit": unit, "direction": direction, "tip": tip}


PASS_PHASES = {"build_up": "build-up", "transition": "transition", "finish": "final third"}
DUEL_PHASES = {"defending_build_up": "opponent build-up", "defending_transition": "defending transition",
               "low_block": "low block"}


def _ratio(num, den, scale, min_den, invert=False):
    """num / den x scale; invert gives scale - that (e.g. 100 - expected success % = risk)."""
    return {"num": num, "den": den, "scale": scale, "min_den": min_den, "invert": invert}


def _shares(group, phases, min_den):
    cols = [f"vaep_{group}_actions_in_{p}_p90" for p in phases]
    return {f"percent_{group}_share_{p}": _ratio([c], cols, 100, min_den) for p, c in zip(phases, cols)}


# Ratios of gold columns. Null when the player-season has fewer than min_den events in the denominator.
DERIVED = {
    "percent_shots_on_target": _ratio(["shots_on_target_p90"], ["shots_p90"], 100, 5),
    "percent_successful_dribbles": _ratio(["successful_dribbles_p90"], ["dribbles_p90"], 100, 10),
    "percent_xpass_risky_share": _ratio(["xpass_risky_passes_p90"], ["xpass_passes_p90"], 100, 50),
    # average difficulty, like the pass risk score: 100 - the duel model's mean chance of success
    "percent_xduel_dribble_risk": _ratio(["xduel_dribble_expected_beat_p90"], ["xduel_dribbles_p90"], 100, 10,
                                         invert=True),
    "percent_xduel_def_risk": _ratio(["xduel_def_expected_won_p90"], ["xduel_def_duels_p90"], 100, 10, invert=True),
    **_shares("passing", PASS_PHASES, 30),
    **_shares("dribbling", PASS_PHASES, 10),
    **_shares("defensive_duels", DUEL_PHASES, 10),
}

STATS = {
    # buildup
    "percent_xpass_completion_above_expected": _s("Pass completion vs exp.", "pct",
                                                  tip="Completion % above what the pass model expected for "
                                                      "the difficulty of the player's passes"),
    "successful_progressive_passes_p90": _s("Accurate progressive passes",
                                            tip="Completed passes that move the ball well toward the opponent's goal (Wyscout progressive pass)"),
    "successful_long_passes_p90": _s("Accurate long passes", tip="Completed long passes (Wyscout's long-pass tag)"),
    "percent_loss_rate_per_touch": _s("Turnover % (loss rate per touch)", "pct", "lower",
                                      tip="Share of touches that end in losing the ball"),
    "vaep_passing_in_build_up_p90": _s("Pass value in build-up", tip="VAEP of the player's build-up passes per 90"),
    "percent_xpass_mean_risk": _s("Pass risk score", "pct", "style",
                                  tip="How hard the player's passes are on average (100 - expected completion %)"),
    "percent_xpass_risky_share": _s("Risky-pass share", "pct", "style",
                                    tip="Share of passes the pass model rated risky"),
    **{f"percent_passing_share_{p}": _s(f"Passes in {w}", "pct", "style",
                                        tip=f"Share of the player's passes made in the {w} phase")
       for p, w in PASS_PHASES.items()},
    # chance creation
    "xg_assist_p90": _s("xA", tip="Expected assists per 90"),
    "shot_assists_p90": _s("Shot assists", tip="Passes directly followed by a teammate's shot"),
    "chances_involved_p90": _s("Chances involved", tip="Chances where the player had at least one attacking touch"),
    "successful_passes_to_final_third_p90": _s("Accurate passes to final third",
                                               tip="Completed passes that end in the final third"),
    "successful_crosses_p90": _s("Accurate crosses", tip="Completed crosses"),
    "vaep_passing_in_finish_p90": _s("Pass value in final third",
                                     tip="VAEP of the player's passes in the finishing phase per 90"),
    "vaep_passing_in_transition_p90": _s("Pass value in transition",
                                         tip="VAEP of the player's passes in transition per 90"),
    # finishing
    "np_xg_p90": _s("np xG", tip="Non-penalty expected goals per 90"),
    "shots_p90": _s("Shots", tip="All shots, including blocked ones"),
    "touch_in_box_p90": _s("Box touches", tip="Touches in the opponent's penalty area"),
    "percent_shots_on_target": _s("Shots on target %", "pct",
                                  tip="Shots on target / shots (at least 5 shots in the season)"),
    "xg_per_shot": _s("xG per shot", "rate", tip="Average chance quality of the player's shots"),
    "head_shots_p90": _s("Headed shots", tip="Shots with the head"),
    # defending
    "defensive_duels_won_p90": _s("Defensive duels won",
                                  tip="Defensive duels (1v1 against the ball carrier) the player won"),
    "interceptions_p90": _s("Interceptions", tip="Opponent passes the player cut out"),
    "aerial_duels_won_p90": _s("Aerials won", tip="Aerial duels the player won"),
    "recoveries_p90": _s("Recoveries", tip="Times the player won back possession for the team"),
    "percent_aerial_duels_won": _s("Aerial win %", "pct", tip="Aerial duels won / aerial duels"),
    "shots_blocked_p90": _s("Shots blocked", tip="Opponent shots the player blocked"),
    "vaep_defensive_duels_in_low_block_p90": _s("Duel value in low block",
                                                tip="VAEP of the player's defensive duels in a low block per 90"),
    "vaep_defensive_duels_in_defending_transition_p90": _s("Duel value in transition",
                                                           tip="VAEP of the player's defensive duels in "
                                                               "defending transition per 90"),
    "opp_chance_missed_def_duels_p90": _s("Lost duels → opp. chance", direction="lower",
                                          tip="Defensive duels the player lost that led to an opponent chance"),
    "percent_xduel_def_won_above_expected": _s("Duels won vs exp.", "pct",
                                               tip="Defensive duels won, above what the duel model expected"),
    "percent_xduel_def_risk": _s("Duel risk score", "pct", "style",
                                 tip="How hard the player's defensive duels are on average: 100 - the duel model's "
                                     "mean chance of winning them"),
    **{f"percent_defensive_duels_share_{p}": _s(f"Duels in {w}", "pct", "style",
                                                tip=f"Share of the player's defensive duels in the {w} phase")
       for p, w in DUEL_PHASES.items()},
    # dribbling
    "successful_dribbles_p90": _s("Successful dribbles", tip="Dribbles that got past the opponent"),
    "progressive_run_p90": _s("Progressive carries",
                              tip="Carries that move the ball well toward the opponent's goal (Wyscout progressive run)"),
    "percent_successful_dribbles": _s("Dribble success %", "pct",
                                      tip="Successful dribbles / dribbles (at least 10 dribbles in the season)"),
    "percent_xduel_dribble_beat_above_expected": _s("Dribbles beat vs exp.", "pct",
                                                    tip="Dribbles that beat the defender, above what the duel "
                                                        "model expected"),
    "vaep_dribbling_in_build_up_p90": _s("Dribble value in build-up",
                                         tip="VAEP of the player's dribbles and carries in the build-up phase per 90"),
    "vaep_dribbling_in_finish_p90": _s("Dribble value in final third",
                                       tip="VAEP of the player's dribbles and carries in the finishing phase per 90"),
    "percent_xduel_dribble_risk": _s("Dribble risk score", "pct", "style",
                                     tip="How hard the player's dribbles are on average: 100 - the duel model's mean "
                                         "chance of beating the defender"),
    **{f"percent_dribbling_share_{p}": _s(f"Dribbles in {w}", "pct", "style",
                                          tip=f"Share of the player's dribbles in the {w} phase")
       for p, w in PASS_PHASES.items()},
    # goalkeeping
    "goals_prevented_p90": _s("Goals prevented", tip="xG faced on target minus goals conceded"),
    "percent_save": _s("Save %", "pct", tip="Saves / shots on target faced"),
    "gk_exits_per_shot_against": _s("Exits per shot against", "rate",
                                    tip="Times the keeper came off the line to claim or clear, per shot faced"),
    "vaep_keeper_p90": _s("Keeper VAEP", tip="VAEP of the keeper's own actions (saves, claims, distribution) per 90"),
    # overall value (season trend on the profile, default sort elsewhere)
    "vaep_p90": _s("VAEP", tip="Total action value per 90"),
}

_STYLE_BUILDUP = ["percent_xpass_mean_risk", "percent_xpass_risky_share"] + [
    f"percent_passing_share_{p}" for p in PASS_PHASES]
_STYLE_DEFENDING = ["percent_xduel_def_risk"] + [f"percent_defensive_duels_share_{p}" for p in DUEL_PHASES]
_STYLE_DRIBBLING = ["percent_xduel_dribble_risk"] + [f"percent_dribbling_share_{p}" for p in PASS_PHASES]

_BUILDUP = ["percent_xpass_completion_above_expected", "successful_progressive_passes_p90",
            "percent_loss_rate_per_touch", "vaep_passing_in_build_up_p90"]
_LONG = ["successful_long_passes_p90"]
_CHANCE = ["xg_assist_p90", "shot_assists_p90", "chances_involved_p90", "successful_passes_to_final_third_p90",
           "vaep_passing_in_finish_p90", "vaep_passing_in_transition_p90"]
_CROSSES = ["successful_crosses_p90"]
_FINISH = ["np_xg_p90", "shots_p90", "touch_in_box_p90", "percent_shots_on_target"]
_DEF_BACK = ["defensive_duels_won_p90", "interceptions_p90", "aerial_duels_won_p90", "recoveries_p90",
             "percent_aerial_duels_won", "shots_blocked_p90", "vaep_defensive_duels_in_low_block_p90",
             "vaep_defensive_duels_in_defending_transition_p90", "opp_chance_missed_def_duels_p90",
             "percent_xduel_def_won_above_expected"]
_DEF_FRONT = ["defensive_duels_won_p90", "percent_xduel_def_won_above_expected", "interceptions_p90",
              "recoveries_p90", "percent_aerial_duels_won"]
_DRIBBLE = ["successful_dribbles_p90", "progressive_run_p90", "percent_successful_dribbles",
            "percent_xduel_dribble_beat_above_expected", "vaep_dribbling_in_build_up_p90",
            "vaep_dribbling_in_finish_p90"]


def _outfield(long_passes=False, crosses=False, xg_per_shot=False, headers=False, back_defending=True):
    return {
        "Buildup": _BUILDUP + (_LONG if long_passes else []) + _STYLE_BUILDUP,
        "Chance creation": _CHANCE + (_CROSSES if crosses else []),
        "Finishing": _FINISH + (["xg_per_shot"] if xg_per_shot else []) + (["head_shots_p90"] if headers else []),
        "Defending": (_DEF_BACK if back_defending else _DEF_FRONT) + _STYLE_DEFENDING,
        "Dribbling": _DRIBBLE + _STYLE_DRIBBLING,
    }


CATEGORY_STATS = {
    "GK": {
        "Buildup": _BUILDUP + _STYLE_BUILDUP,
        "Goalkeeping": ["goals_prevented_p90", "percent_save", "gk_exits_per_shot_against", "vaep_keeper_p90"],
    },
    "Center Backs": _outfield(long_passes=True, headers=True),
    "Outside Backs": _outfield(long_passes=True, crosses=True),
    "Central Midfielders": _outfield(long_passes=True),
    "Attacking Midfielders": _outfield(xg_per_shot=True, back_defending=False),
    "Wingers": _outfield(crosses=True, xg_per_shot=True, back_defending=False),
    "Center Forwards": _outfield(crosses=True, xg_per_shot=True, headers=True, back_defending=False),
}

# Index weights. A category score is a weighted mean of its stat percentiles. Each stat's weight is
#   tier x stability factor / (1 + TWIN_SPLIT x number of near-duplicates in the index),
# normalised to sum to 1 within the position's category (players.index_weights computes them from the data):
#   tier: coach importance, 3 core, 2 supporting, 1 minor, 0 not in the index (still shown on the profile);
#   stability: rank correlation of a player's value in consecutive seasons (reference pool, same gender x group,
#     averaged over genders): factor 1 at 0.45+, 0.6 at 0.25+, 0.3 below (noisy stats cannot swing the score);
#   near-duplicates: other stats of the index with |rank correlation| > TWIN_R in the reference pool.
# Tiers confirmed by the coaching staff in the index-weight review (December 2026). Style stats have no tier.
STABILITY_STEPS = [(0.45, 1.0), (0.25, 0.6), (-1.0, 0.3)]
TWIN_R = 0.6
TWIN_SPLIT = 0.5

TIERS = {
    'Center Backs': {
        'Buildup': {
            'percent_xpass_completion_above_expected': 3,
            'successful_progressive_passes_p90': 3,
            'percent_loss_rate_per_touch': 3,
            'vaep_passing_in_build_up_p90': 2,
            'successful_long_passes_p90': 2,
        },
        'Chance creation': {
            'xg_assist_p90': 2,
            'shot_assists_p90': 2,
            'chances_involved_p90': 3,
            'successful_passes_to_final_third_p90': 3,
            'vaep_passing_in_finish_p90': 1,
            'vaep_passing_in_transition_p90': 2,
        },
        'Finishing': {
            'np_xg_p90': 3,
            'shots_p90': 2,
            'touch_in_box_p90': 1,
            'percent_shots_on_target': 0,
            'head_shots_p90': 3,
        },
        'Defending': {
            'defensive_duels_won_p90': 3,
            'interceptions_p90': 3,
            'aerial_duels_won_p90': 3,
            'recoveries_p90': 2,
            'percent_aerial_duels_won': 2,
            'shots_blocked_p90': 2,
            'vaep_defensive_duels_in_low_block_p90': 2,
            'vaep_defensive_duels_in_defending_transition_p90': 1,
            'opp_chance_missed_def_duels_p90': 3,
            'percent_xduel_def_won_above_expected': 3,
        },
        'Dribbling': {
            'successful_dribbles_p90': 1,
            'progressive_run_p90': 3,
            'percent_successful_dribbles': 1,
            'percent_xduel_dribble_beat_above_expected': 1,
            'vaep_dribbling_in_build_up_p90': 3,
            'vaep_dribbling_in_finish_p90': 1,
        },
    },
    'Outside Backs': {
        'Buildup': {
            'percent_xpass_completion_above_expected': 2,
            'successful_progressive_passes_p90': 3,
            'percent_loss_rate_per_touch': 2,
            'vaep_passing_in_build_up_p90': 3,
            'successful_long_passes_p90': 1,
        },
        'Chance creation': {
            'xg_assist_p90': 3,
            'shot_assists_p90': 2,
            'chances_involved_p90': 3,
            'successful_passes_to_final_third_p90': 2,
            'vaep_passing_in_finish_p90': 2,
            'vaep_passing_in_transition_p90': 2,
            'successful_crosses_p90': 3,
        },
        'Finishing': {
            'np_xg_p90': 3,
            'shots_p90': 2,
            'touch_in_box_p90': 1,
            'percent_shots_on_target': 1,
        },
        'Defending': {
            'defensive_duels_won_p90': 3,
            'interceptions_p90': 3,
            'aerial_duels_won_p90': 2,
            'recoveries_p90': 2,
            'percent_aerial_duels_won': 1,
            'shots_blocked_p90': 1,
            'vaep_defensive_duels_in_low_block_p90': 1,
            'vaep_defensive_duels_in_defending_transition_p90': 2,
            'opp_chance_missed_def_duels_p90': 3,
            'percent_xduel_def_won_above_expected': 2,
        },
        'Dribbling': {
            'successful_dribbles_p90': 3,
            'progressive_run_p90': 2,
            'percent_successful_dribbles': 2,
            'percent_xduel_dribble_beat_above_expected': 2,
            'vaep_dribbling_in_build_up_p90': 2,
            'vaep_dribbling_in_finish_p90': 3,
        },
    },
    'Central Midfielders': {
        'Buildup': {
            'percent_xpass_completion_above_expected': 3,
            'successful_progressive_passes_p90': 3,
            'percent_loss_rate_per_touch': 3,
            'vaep_passing_in_build_up_p90': 3,
            'successful_long_passes_p90': 2,
        },
        'Chance creation': {
            'xg_assist_p90': 3,
            'shot_assists_p90': 2,
            'chances_involved_p90': 3,
            'successful_passes_to_final_third_p90': 2,
            'vaep_passing_in_finish_p90': 3,
            'vaep_passing_in_transition_p90': 2,
        },
        'Finishing': {
            'np_xg_p90': 3,
            'shots_p90': 2,
            'touch_in_box_p90': 2,
            'percent_shots_on_target': 1,
        },
        'Defending': {
            'defensive_duels_won_p90': 3,
            'interceptions_p90': 3,
            'aerial_duels_won_p90': 2,
            'recoveries_p90': 3,
            'percent_aerial_duels_won': 1,
            'shots_blocked_p90': 1,
            'vaep_defensive_duels_in_low_block_p90': 1,
            'vaep_defensive_duels_in_defending_transition_p90': 1,
            'opp_chance_missed_def_duels_p90': 2,
            'percent_xduel_def_won_above_expected': 2,
        },
        'Dribbling': {
            'successful_dribbles_p90': 3,
            'progressive_run_p90': 3,
            'percent_successful_dribbles': 2,
            'percent_xduel_dribble_beat_above_expected': 2,
            'vaep_dribbling_in_build_up_p90': 3,
            'vaep_dribbling_in_finish_p90': 2,
        },
    },
    'Attacking Midfielders': {
        'Buildup': {
            'percent_xpass_completion_above_expected': 3,
            'successful_progressive_passes_p90': 2,
            'percent_loss_rate_per_touch': 2,
            'vaep_passing_in_build_up_p90': 3,
        },
        'Chance creation': {
            'xg_assist_p90': 3,
            'shot_assists_p90': 3,
            'chances_involved_p90': 2,
            'successful_passes_to_final_third_p90': 1,
            'vaep_passing_in_finish_p90': 3,
            'vaep_passing_in_transition_p90': 2,
        },
        'Finishing': {
            'np_xg_p90': 3,
            'shots_p90': 2,
            'touch_in_box_p90': 2,
            'percent_shots_on_target': 1,
            'xg_per_shot': 2,
        },
        'Defending': {
            'percent_xduel_def_won_above_expected': 2,
            'interceptions_p90': 2,
            'recoveries_p90': 3,
            'percent_aerial_duels_won': 1,
            'defensive_duels_won_p90': 2,
        },
        'Dribbling': {
            'successful_dribbles_p90': 3,
            'progressive_run_p90': 3,
            'percent_successful_dribbles': 2,
            'percent_xduel_dribble_beat_above_expected': 3,
            'vaep_dribbling_in_build_up_p90': 1,
            'vaep_dribbling_in_finish_p90': 3,
        },
    },
    'Wingers': {
        'Buildup': {
            'percent_xpass_completion_above_expected': 3,
            'successful_progressive_passes_p90': 2,
            'percent_loss_rate_per_touch': 2,
            'vaep_passing_in_build_up_p90': 1,
        },
        'Chance creation': {
            'xg_assist_p90': 3,
            'shot_assists_p90': 2,
            'chances_involved_p90': 3,
            'successful_passes_to_final_third_p90': 1,
            'vaep_passing_in_finish_p90': 3,
            'vaep_passing_in_transition_p90': 2,
            'successful_crosses_p90': 3,
        },
        'Finishing': {
            'np_xg_p90': 3,
            'shots_p90': 2,
            'touch_in_box_p90': 2,
            'percent_shots_on_target': 1,
            'xg_per_shot': 2,
        },
        'Defending': {
            'percent_xduel_def_won_above_expected': 2,
            'interceptions_p90': 2,
            'recoveries_p90': 3,
            'percent_aerial_duels_won': 1,
            'defensive_duels_won_p90': 2,
        },
        'Dribbling': {
            'successful_dribbles_p90': 3,
            'progressive_run_p90': 2,
            'percent_successful_dribbles': 2,
            'percent_xduel_dribble_beat_above_expected': 3,
            'vaep_dribbling_in_build_up_p90': 1,
            'vaep_dribbling_in_finish_p90': 3,
        },
    },
    'Center Forwards': {
        'Buildup': {
            'percent_xpass_completion_above_expected': 3,
            'successful_progressive_passes_p90': 1,
            'percent_loss_rate_per_touch': 3,
            'vaep_passing_in_build_up_p90': 1,
        },
        'Chance creation': {
            'xg_assist_p90': 3,
            'shot_assists_p90': 2,
            'chances_involved_p90': 3,
            'successful_passes_to_final_third_p90': 1,
            'vaep_passing_in_finish_p90': 3,
            'vaep_passing_in_transition_p90': 2,
            'successful_crosses_p90': 1,
        },
        'Finishing': {
            'np_xg_p90': 3,
            'shots_p90': 2,
            'touch_in_box_p90': 3,
            'percent_shots_on_target': 1,
            'xg_per_shot': 3,
            'head_shots_p90': 2,
        },
        'Defending': {
            'percent_xduel_def_won_above_expected': 1,
            'interceptions_p90': 1,
            'recoveries_p90': 3,
            'percent_aerial_duels_won': 3,
            'defensive_duels_won_p90': 2,
        },
        'Dribbling': {
            'successful_dribbles_p90': 3,
            'progressive_run_p90': 2,
            'percent_successful_dribbles': 3,
            'percent_xduel_dribble_beat_above_expected': 2,
            'vaep_dribbling_in_build_up_p90': 1,
            'vaep_dribbling_in_finish_p90': 3,
        },
    },
    'GK': {
        'Buildup': {
            'percent_xpass_completion_above_expected': 3,
            'successful_progressive_passes_p90': 2,
            'percent_loss_rate_per_touch': 3,
            'vaep_passing_in_build_up_p90': 2,
        },
        'Goalkeeping': {
            'goals_prevented_p90': 3,
            'percent_save': 2,
            'gk_exits_per_shot_against': 1,
            'vaep_keeper_p90': 2,
        },
    },
}

TREND_STAT = "vaep_p90"          # the season-by-season line on the profile (keepers: vaep_keeper_p90)
TREND_STAT_GK = "vaep_keeper_p90"


VERSIONS = {"final": "Adjusted", "raw": "Raw"}   # gold column prefixes the dashboard can show; final = adjusted


def column(name, version="final"):
    """Gold-table column of a stat: final_ (context-adjusted, ridge estimate for 150-750 minute seasons) or raw_
    (as recorded)."""
    return f"{version}_{name}"


def score_column(category):
    return f"score_{category}"


def scored(stats):
    """The non-style stats of a list (style stats describe, they don't rank)."""
    return [s for s in stats if STATS[s]["direction"] != "style"]


def in_index(position, category):
    """The stats that count in a position's category score: non-style with a tier above 0."""
    tiers = TIERS[position][category]
    return [s for s in scored(CATEGORY_STATS[position][category]) if tiers[s] > 0]


def gold_inputs():
    """Gold stems to load: the plain stats plus every column a derived stat needs."""
    plain = [s for s in STATS if s not in DERIVED]
    extra = sorted({c for d in DERIVED.values() for c in d["num"] + d["den"]} - set(plain))
    return plain + extra


def check():
    """The category config is complete and consistent (raises AssertionError)."""
    for name, spec in STATS.items():
        assert spec["direction"] in ("higher", "lower", "style"), name
    for name in DERIVED:
        assert name in STATS, name
    used = set()
    for pos, cats in CATEGORY_STATS.items():
        expected = GK_CATEGORIES if pos == "GK" else OUTFIELD_CATEGORIES
        assert list(cats) == expected, (pos, list(cats))
        names = [s for stats in cats.values() for s in stats]
        assert len(names) == len(set(names)), (pos, "a stat is in two categories")
        for cat, stats in cats.items():
            missing = [s for s in stats if s not in STATS]
            assert not missing, (pos, cat, missing)
            assert len(scored(stats)) >= 3, (pos, cat, "fewer than 3 scored stats")
            assert set(TIERS[pos][cat]) == set(scored(stats)), (pos, cat, "tiers must cover the scored stats")
            assert all(t in (0, 1, 2, 3) for t in TIERS[pos][cat].values()), (pos, cat)
            assert in_index(pos, cat), (pos, cat, "no stat in the index")
        used |= set(names)
    unused = set(STATS) - used - {TREND_STAT, TREND_STAT_GK}
    assert not unused, ("stats no category uses", sorted(unused))
