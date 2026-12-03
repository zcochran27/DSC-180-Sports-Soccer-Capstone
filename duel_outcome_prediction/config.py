"""Settings for the duel outcome model. Every choice the user made is marked (user); the rest are my defaults."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"

YEARS = (2021, 2025)                 # same cohort as event_clustering (Fall regular, tournaments removed)
GENDERS = ["female", "male"]

# Outcome classes (defender's row, recovered > stopped > beat), same order as duel_zones.CLASS_NAMES.
CLASSES = ["beat", "recovered", "stopped"]

# Speed of play (user): 30 s / 60 s look-back windows, events strictly before the duel time.
SOP_WINDOWS = (30, 60)
SOP_ALL = ["n_events_30s", "delta_x_30s", "dist_30s", "n_events_60s", "delta_x_60s", "dist_60s",
           "n_events_ratio_30v60", "dist_ratio_30v60", "delta_x_diff_30v60"]
SOP_CHOSEN = ["dist_30s", "dist_ratio_30v60", "delta_x_30s"]     # one per PCA component (user)
METRES_X, METRES_Y = 1.05, 0.68      # Wyscout 0-100 -> metres on a 105 x 68 pitch

# Phase before the duel (user): phase label of the last event before the duel, plus which team had the ball
# from the attacker's side ('att' = the attacker's team was in possession, 'def', 'none').
PHASES = ["set_play", "direct", "transition", "finish", "build_up", "chaotic"]
PHASE_BEFORE_LEVELS = [f"{p}_{s}" for p in PHASES for s in ("att", "def")] + ["chaotic_none", "none"]

# Attacker's duel type (user, 2026-12-02, after dribbles came out badly mis-predicted without it).
DUEL_TYPES = ["offensive_duel", "dribble", "none"]     # 'none' = no attacker row in the pair

# Features (user): x, y + phase before + 3 SOP features + duel type.
LOCATION = ["x", "y"]                # defender's frame, 120 x 80 (own goal at x = 0), like duel_zones
FEATURES = LOCATION + ["phase_before"] + SOP_CHOSEN + ["att_duel_type"]
CATEGORICAL = {"phase_before": PHASE_BEFORE_LEVELS, "att_duel_type": DUEL_TYPES}

# Ablation: feature sets compared on the held-out test matches.
FEATURE_SETS = {
    "xy": LOCATION,
    "xy_phase": LOCATION + ["phase_before"],
    "xy_sop": LOCATION + SOP_CHOSEN,
    "all_no_type": LOCATION + ["phase_before"] + SOP_CHOSEN,     # the first full run's model
    "all": FEATURES,
}

# LightGBM: same settings as duel_zones.DuelZoneModel; early stopping on a match-grouped slice.
LGBM_PARAMS = dict(objective="multiclass", num_class=3, n_estimators=2000, learning_rate=0.05,
                   num_leaves=63, min_child_samples=500, n_jobs=-1, verbose=-1)
EARLY_STOPPING_ROUNDS = 30
EARLY_STOP_SHARE = 0.10              # share of training matches used for early stopping
N_FOLDS = 5                          # match-grouped cross-fit -> out-of-fold probabilities for every duel
TEST_SHARE = 0.20                    # ablation test matches
SEED = 42
