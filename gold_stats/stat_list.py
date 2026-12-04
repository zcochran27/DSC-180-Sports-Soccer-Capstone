"""Every stat in the gold table and how it is treated (user decisions 2026-12-03, see README.md).

Stems are the player_match_stats / player_match_vaep_stats names without the total_ prefix.

  POISSON_EXISTING  context-adjusted by the existing Poisson rate model fits (v4, 45-minute cohort)
  POISSON_NEW       context-adjusted by new Poisson rate model fits (chance stats, VAEP phase action counts)
  VAEP_LINEAR       context-adjusted by the additive linear model (vaep_linear.py), VAEP can be negative
  UNADJUSTED        kept raw (xPass / xDuel already control for difficulty; discipline is a red flag)
  GK                goalkeeper stats, raw (minutes-only, the user chose no context adjustment for keepers)
  COMBINED          rebuilt from the other stems in every layer (raw, adjusted, final)
  RATES             rebuilt from per-90 volumes in every layer
"""

POISSON_EXISTING = [
    # shooting
    "xg_shot", "penalties", "goals", "successful_penalties", "shots", "shots_on_target", "head_shots",
    "touch_in_box",
    # creation
    "xg_assist", "assists", "shot_assists", "crosses", "successful_crosses",
    # passing / progression
    "passes", "received_pass", "progressive_passes", "successful_progressive_passes",
    "passes_to_final_third", "successful_passes_to_final_third", "long_passes", "successful_long_passes",
    # carrying / 1v1
    "progressive_run", "dribbles", "successful_dribbles", "offensive_duels", "fouls_suffered",
    # defending
    "interceptions", "defensive_duels", "defensive_duels_won", "aerial_duels", "aerial_duels_won",
    "clearances", "shots_blocked",
    # winning the ball back / ball security
    "recoveries", "opponent_half_recoveries", "dangerous_opponent_half_recoveries", "counterpressing_recoveries",
    "losses", "dangerous_own_half_losses",
]

CHANCE = [
    "chances_involved", "chance_xg_involved", "chances_started", "chances_started_xg",
    "turnover_chances_won", "turnover_chances_won_xg", "turnover_chances_lost", "turnover_chances_lost_xg",
    "opp_chance_missed_def_duels",
]

# The 9 phase stats the user kept (2026-12-03)
ATTACK_PHASES = ["transition", "finish", "build_up"]
DEFENCE_PHASES = ["defending_transition", "low_block", "defending_build_up"]
PHASE_PAIRS = ([("passing", p) for p in ATTACK_PHASES] + [("dribbling", p) for p in ATTACK_PHASES]
               + [("defensive_duels", p) for p in DEFENCE_PHASES])
VAEP_PHASE_VALUES = [f"vaep_{g}_in_{p}" for g, p in PHASE_PAIRS]
VAEP_PHASE_ACTIONS = [f"vaep_{g}_actions_in_{p}" for g, p in PHASE_PAIRS]

POISSON_NEW = CHANCE + VAEP_PHASE_ACTIONS
VAEP_LINEAR = ["vaep", "vaep_non_goal", "vaep_offensive", "vaep_defensive"] + VAEP_PHASE_VALUES
VAEP_COLUMNS = VAEP_LINEAR + VAEP_PHASE_ACTIONS + ["vaep_keeper"]     # read from player_match_vaep_stats

UNADJUSTED = [
    "xpass_passes", "xpass_completed", "xpass_expected_completed", "xpass_risk_sum",
    "xpass_risky_passes", "xpass_risky_completed", "xpass_risky_expected_completed",
    "xduel_def_duels", "xduel_def_won", "xduel_def_expected_won", "xduel_def_recovered",
    "xduel_def_expected_recovered", "xduel_def_stopped", "xduel_def_expected_stopped",
    "xduel_def_beaten", "xduel_def_expected_beaten",
    "xduel_dribbles", "xduel_dribble_beat", "xduel_dribble_expected_beat",
    "xduel_att_duels", "xduel_att_dispossessed", "xduel_att_expected_dispossessed",
    "fouls", "yellow_cards", "red_cards",
]

GK = ["gk_saves", "gk_shots_against", "gk_conceded_goals", "xg_save", "gk_exits", "gk_aerial_duels",
      "gk_aerial_duels_won", "goal_kicks", "goal_kicks_long", "vaep_keeper"]

ADJUSTED = POISSON_EXISTING + POISSON_NEW + VAEP_LINEAR      # stems that get a <stem>_adj column
ALL_STEMS = POISSON_EXISTING + CHANCE + VAEP_LINEAR + VAEP_PHASE_ACTIONS + UNADJUSTED + GK
SIGNED = set(VAEP_LINEAR) | {"vaep_keeper"}                     # can be negative (not clipped at 0)

# stems that come from event data (NULL when a match has no events / no VAEP): per 90 uses only the minutes
# of matches where the stem has a value
EVENT_STEMS = set(CHANCE + VAEP_COLUMNS + [s for s in UNADJUSTED if s.startswith(("xpass_", "xduel_"))])

# name: [(coefficient, stem), ...]
COMBINED = {
    "np_xg": [(1, "xg_shot"), (-0.76, "penalties")],
    "np_goals": [(1, "goals"), (-1, "successful_penalties")],
    "card_weight": [(1, "yellow_cards"), (2, "red_cards")],
    "goals_prevented": [(1, "xg_save"), (-1, "gk_conceded_goals")],
    "xpass_completed_above_expected": [(1, "xpass_completed"), (-1, "xpass_expected_completed")],
    "xpass_risky_completed_above_expected": [(1, "xpass_risky_completed"), (-1, "xpass_risky_expected_completed")],
    "xduel_def_won_above_expected": [(1, "xduel_def_won"), (-1, "xduel_def_expected_won")],
    "xduel_def_recovered_above_expected": [(1, "xduel_def_recovered"), (-1, "xduel_def_expected_recovered")],
    "xduel_def_stopped_above_expected": [(1, "xduel_def_stopped"), (-1, "xduel_def_expected_stopped")],
    "xduel_def_beaten_above_expected": [(1, "xduel_def_beaten"), (-1, "xduel_def_expected_beaten")],
    "xduel_dribble_beat_above_expected": [(1, "xduel_dribble_beat"), (-1, "xduel_dribble_expected_beat")],
}


def _rate(name, num, den, scale, min_den):
    """A rate spec in the format low_minute_player_analysis.rate_rebuild.rebuild_rates expects.
    min_den: smallest season total of the denominator for the rate to be shown (else NaN)."""
    return {"name": name, "num": num, "den": den, "scale": scale, "min_den": min_den, "source": "gold"}


RATES = [
    _rate("xg_per_shot", [(1, "xg_shot")], [(1, "shots")], 1, 5),
    _rate("shots_per_box_touch", [(1, "shots")], [(1, "touch_in_box")], 1, 5),
    _rate("percent_aerial_duels_won", [(1, "aerial_duels_won")], [(1, "aerial_duels")], 100, 10),
    _rate("percent_long_pass_share", [(1, "long_passes")], [(1, "passes")], 100, 50),
    _rate("percent_loss_rate_per_touch", [(1, "losses")],
          [(1, "passes"), (1, "received_pass"), (1, "offensive_duels")], 100, 50),
    _rate("fouls_per_defensive_duel", [(1, "fouls")], [(1, "defensive_duels")], 1, 10),
    _rate("percent_xpass_completion_above_expected",
          [(1, "xpass_completed"), (-1, "xpass_expected_completed")], [(1, "xpass_passes")], 100, 50),
    _rate("percent_xpass_risky_completion_above_expected",
          [(1, "xpass_risky_completed"), (-1, "xpass_risky_expected_completed")], [(1, "xpass_risky_passes")], 100, 10),
    _rate("percent_xpass_mean_risk", [(1, "xpass_risk_sum")], [(1, "xpass_passes")], 100, 50),
    _rate("percent_xduel_def_won_above_expected",
          [(1, "xduel_def_won"), (-1, "xduel_def_expected_won")], [(1, "xduel_def_duels")], 100, 10),
    _rate("percent_xduel_def_recovered_above_expected",
          [(1, "xduel_def_recovered"), (-1, "xduel_def_expected_recovered")], [(1, "xduel_def_duels")], 100, 10),
    _rate("percent_xduel_def_stopped_above_expected",
          [(1, "xduel_def_stopped"), (-1, "xduel_def_expected_stopped")], [(1, "xduel_def_duels")], 100, 10),
    _rate("percent_xduel_dribble_beat_above_expected",
          [(1, "xduel_dribble_beat"), (-1, "xduel_dribble_expected_beat")], [(1, "xduel_dribbles")], 100, 10),
    _rate("percent_xduel_att_dispossessed", [(1, "xduel_att_dispossessed")], [(1, "xduel_att_duels")], 100, 10),
    _rate("percent_save", [(1, "gk_saves")], [(1, "gk_shots_against")], 100, 10),
    _rate("percent_long_goal_kick_share", [(1, "goal_kicks_long")], [(1, "goal_kicks")], 100, 10),
    _rate("gk_exits_per_shot_against", [(1, "gk_exits")], [(1, "gk_shots_against")], 1, 10),
] + [_rate(f"vaep_per_action_{g}_in_{p}", [(1, f"vaep_{g}_in_{p}")], [(1, f"vaep_{g}_actions_in_{p}")], 1, 10)
     for g, p in PHASE_PAIRS]
