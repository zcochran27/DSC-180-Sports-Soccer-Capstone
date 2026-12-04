"""The rating model: Elo with a square-root goal-margin multiplier, plus the values tried when tuning."""
from ratings.models import elo

ELO_SPACE = {"k": [10, 20, 30, 40, 60, 80], "hfa": [30, 50, 70, 90], "carry": [0.5, 0.65, 0.8, 0.9, 1.0]}

# kind of model -> the function that creates it
NEW_MODEL = {"elo": elo.new_model}

# name -> (kind of model, settings that never change, parameter values to search when tuning)
SPECS = {
    "elo_sqrt": ("elo", {"mov": "sqrt"}, ELO_SPACE),
}


def build(name, params=None):
    """Create a model by name. `params` are tuned values, e.g. {"k": 60, "hfa": 70}."""
    kind, fixed_settings, _ = SPECS[name]
    model = NEW_MODEL[kind](**fixed_settings, **(params or {}))
    model["name"] = name
    return model
