"""Settings for the pass completion (pass risk) model. User choices marked (user); the rest are my defaults."""
from pathlib import Path

from duel_outcome_prediction import config as duel_config

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"

YEARS = duel_config.YEARS            # 2021-2025 Fall regular, tournaments removed (same cohort as the duel model)
GENDERS = duel_config.GENDERS

# Passes (user): open-play passes only = type_primary 'pass' with a pass_accurate value. Restarts are left out.
# Goalkeepers' open-play passes are kept (my default; the user did not ask for outfield only).

# Pass type tags (user: "pass type / tags"). Only tags that describe the pass itself; tags set BY the outcome
# (loss, recovery, counterpressing_recovery, assist / second / third assist, key_pass, shot_assist,
# deep_completion, deep_completed_cross, cross_blocked) are left out.
#
# Direction / distance tags are left out too (user, 2026-12-02). Wyscout tags the INTENDED pass but records the
# end where the ball stopped, so on failed passes the two disagree and give the result away (e.g. 30+ units
# forward but not tagged progressive_pass: 2% complete; with these tags AUC went 0.83 -> 0.96). Dropped:
# progressive_pass, forward_pass, back_pass, lateral_pass, long_pass, short_or_medium_pass, pass_to_final_third,
# pass_to_penalty_area.
TAGS = ["cross", "through_pass", "smart_pass", "head_pass", "hand_pass", "under_pressure"]
LEAKY_TAGS = ["progressive_pass", "forward_pass", "back_pass", "lateral_pass", "long_pass", "short_or_medium_pass",
              "pass_to_final_third", "pass_to_penalty_area"]

# Pass height: NULL = ground. 'blocked' is the outcome itself (0% accurate), so it is folded into 'high' (as in
# event_clustering). Kept as a category.
HEIGHTS = ["ground", "low", "high"]

# Geometry (user: start, end, length, angle as they are). Wyscout 0-100, in the passer's own attacking frame.
GEOMETRY = ["x", "y", "end_x", "end_y", "pass_length", "pass_angle", "height"]

# Phase before the pass (user): the duel model's helper with the passer's team as reference.
PHASE_SIDES = ("own", "opp")
PHASE_BEFORE_LEVELS = [f"{p}_{s}" for p in duel_config.PHASES for s in PHASE_SIDES] + ["chaotic_none", "none"]

# Speed of play (user): the same 3 features, delta_x from the PASSER's team view (positive = toward the
# opponent's goal).
SOP_ALL = duel_config.SOP_ALL
SOP_CHOSEN = duel_config.SOP_CHOSEN

FEATURES = GEOMETRY + TAGS + ["phase_before"] + SOP_CHOSEN
CATEGORICAL = {"height": HEIGHTS, "phase_before": PHASE_BEFORE_LEVELS}

FEATURE_SETS = {
    "geometry": GEOMETRY,
    "geometry_tags": GEOMETRY + TAGS,
    "geometry_phase": GEOMETRY + ["phase_before"],
    "geometry_sop": GEOMETRY + SOP_CHOSEN,
    "all": FEATURES,
}

# LightGBM: the duel model's settings, but binary and with learning rate 0.1 (about 5x more rows than duels).
LGBM_PARAMS = dict(objective="binary", n_estimators=2000, learning_rate=0.1, num_leaves=63, min_child_samples=500,
                   n_jobs=-1, verbose=-1)
EARLY_STOPPING_ROUNDS = 30
EARLY_STOP_SHARE = 0.10
N_FOLDS = 5
TEST_SHARE = 0.20
ABLATION_MATCH_SHARE = 0.30          # ablation fits on a random 30% of the matches (speed); cross-fit uses all
SEED = 42
