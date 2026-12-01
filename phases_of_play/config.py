"""Phase names, the defending mirror, and every threshold the rules use.

The thresholds live in one plain dict so a notebook can try a variant without touching rule code:
    cfg = dict(DEFAULT_CONFIG, transition_min_dx_m=20)
    labelled = segment.label_events(events, cfg)

Coordinates are Wyscout's 0-100 scale, flipped into the frame of the team in possession (x' = 100 - x for the
other team's rows). Distances in metres use a 105 x 68 pitch. Times are seconds of match_timestamp (ms resolution).
"""

# In-possession phases in precedence order (earlier rules claim rows first). chaotic is the leftover.
PHASES = ["set_play", "direct", "transition", "finish", "build_up", "chaotic"]

# The out-of-possession phase is a fixed function of the in-possession phase.
MIRROR = {
    "set_play": "defending_set_play",
    "direct": "defending_direct",
    "transition": "defending_transition",
    "finish": "low_block",
    "build_up": "defending_build_up",
    "chaotic": "chaotic",
}

# Phase colours (Okabe-Ito order, checked for colour-blind separation). Same as the replay page.
PHASE_COLORS = {
    "set_play": "#e69f00",
    "direct": "#cc79a7",
    "transition": "#d55e00",
    "finish": "#0072b2",
    "build_up": "#009e73",
    "chaotic": "#56b4e9",
}

# Pitch size used to turn 0-100 units into metres.
M_PER_X = 105.0 / 100.0
M_PER_Y = 68.0 / 100.0

# Penalty box of the team being attacked, in 0-100 units (16.5 m deep, 40.32 m wide).
BOX_X = 100.0 - 16.5 / M_PER_X           # 84.3
BOX_HALF_WIDTH_Y = 20.16 / M_PER_Y        # 29.6 either side of y = 50

DEFAULT_CONFIG = {
    # ball-in-play spells
    "out_of_play_gap_s": 30.0,            # a gap this long between events ends the spell

    # pitch zones (x in the team-in-possession frame, 0-100)
    "halfway_x": 50.0,
    "final_third_x": 66.7,

    # disruption: a short opponent possession that does not end a direct / finish / set_play phase
    "disrupt_max_controls": 2,
    "disrupt_max_s": 3.0,

    # set play (every restart opens one)
    "set_play_max_s": 20.0,               # dangerous restarts only
    "fk_cross_window_s": 10.0,            # a free kick past halfway that leads to a cross / shot in this window is dangerous

    # settled test (shared by build_up / finish vs chaotic, and by the direct look-back and look-forward)
    "settled_min_passes": 3,              # completed passes by the team in possession
    "settled_max_headers": 1,             # ... of which at most this many headed
    "settled_min_s": 5.0,                 # or this long on the ball

    # direct
    "direct_min_dx_m": 32.0,              # forward distance of the long ball
    "switch_dy_ratio": 1.0,               # |dy| > ratio * dx -> a switch, not a long ball forward
    "direct_lookback_uses_time": False,   # look-back settled test: passes only (True = also >= settled_min_s)

    # transition. Trigger chosen by the user (2026-11-30) to match Wyscout's count of transition possessions on the
    # dev set (results/transition_grid.csv); Wyscout's tags mark regains by zone, not fast breaks, so agreement
    # alone kept rising as the trigger loosened.
    "transition_min_dx_m": 15.0,
    "transition_window_s": 12.0,
    "transition_max_s": 12.0,
    "transition_stall_s": 3.0,

    # finish: judged per final-third visit (user rule 2026-11-30). A visit is finish if it reaches the box / has a
    # shot, or has >= finish_min_actions own actions and lasts >= finish_min_s. Also used for direct -> finish.
    "finish_rule": "visit",               # "held" = the earlier rule: ball held in the final third >= finish_settle_s
    "finish_min_actions": 2,
    "finish_min_s": 3.0,
    "finish_settle_s": 1.0,               # only used by finish_rule = "held"

    # smoothing: chosen by the user at sign-off (2026-11-30) for the stored labels. segment.final_labels applies it
    # when this is True; False = the unsmoothed labels.
    "smoothing": True,
    "smooth_min_events": 2,
    "smooth_min_s": 2.0,
}
