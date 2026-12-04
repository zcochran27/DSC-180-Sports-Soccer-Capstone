"""Score the Elo model against a constant baseline on held-out matches.

Each model goes through the matches in date order, predicting each match before it learns the
result. The gap -> outcome mapping is fit on the training seasons (the first season is skipped
as burn-in) and both are scored on the last `test_seasons` seasons. The baseline gives every
match the same gap, so it only predicts the overall home/draw/away rates.

From a notebook:
    matches = load_matches("male")
    models = default_models("male")
    table = evaluate(matches, models)
"""
import pandas as pd

from ratings import base
from ratings.models import constant
from ratings.specs import SPECS, build
from ratings.tune import load_best

BASELINE = "baseline_home_rate"


def default_models(gender=None, tuned=True):
    """The baseline plus the model(s) in SPECS, using the tuned parameters when available."""
    best = load_best(gender) if (tuned and gender) else {}
    models = [constant.new_model(BASELINE)]
    for name in SPECS:
        models.append(build(name, best.get(name, {}).get("params")))
    return models


def split_years(matches, test_seasons):
    """Returns (training years, test years). The first season is dropped as burn-in."""
    years = sorted(matches["year"].unique())
    if len(years) < 3:
        raise ValueError(f"Need at least 3 seasons, found {years}")
    test_years = years[-test_seasons:]
    train_years = [y for y in years[1:] if y not in test_years]
    return train_years, test_years



def evaluate(matches, models=None, test_seasons=1, return_preds=False):
    """Score each model on the test seasons.

    Returns a table (one row per model, best log loss first). With return_preds=True it also
    returns the predictions, the fitted outcome mappers and the test years.
    """
    models = models or default_models()
    train_years, test_years = split_years(matches, test_seasons)

    predictions = {model["name"]: base.walk_forward(model, matches) for model in models}

    rows = []
    mappers = {}
    for name, df in predictions.items():
        train = df[df["year"].isin(train_years)]
        test = df[df["year"].isin(test_years)]
        mappers[name] = base.fit_outcome_mapper(train["gap"], train["hg"], train["ag"])
        rows.append({"model": name, **base.score(test, mappers[name])})
    table = pd.DataFrame(rows).set_index("model").sort_values("log_loss")

    if return_preds:
        return table, predictions, mappers, test_years
    return table
