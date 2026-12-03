"""Score events with the saved fold models (results/<gender>/models/fold_<k>.txt).

Cohort duels already have out-of-fold probabilities (duel_expected.parquet). Every other duel in wyscout.events
(other terms and years, tournaments; user: "cohort + score the rest") gets the AVERAGE of the 5 fold models'
probabilities, with the same features, built the same way.

    models = scoring.load_fold_models("female")
    rest = scoring.score_rest("female", con)               # one row per defensive duel outside the cohort
    scoring.check_against_oof("female")                    # loaded boosters reproduce the stored out-of-fold values
"""
import json

import duckdb
import numpy as np
import pandas as pd

from duel_outcome_prediction import config, duel_data, pipeline
from duel_outcome_prediction.model import PROB_COLUMNS, DuelOutcomeModel

BATCH_MATCHES = 500


class _Booster:
    """predict_proba on a booster loaded from file (same output as LGBMClassifier.predict_proba)."""

    def __init__(self, path):
        import lightgbm as lgb
        self.booster = lgb.Booster(model_file=str(path))

    def predict_proba(self, X):
        p = self.booster.predict(X)
        return p if p.ndim == 2 else np.c_[1 - p, p]


def load_fold_models(gender, model_cls=DuelOutcomeModel, model_dir=None):
    model_dir = model_dir or pipeline.output_dir(gender) / "models"
    models = []
    for path in sorted(model_dir.glob("fold_*.txt")):
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        model = model_cls(meta["features"])
        model.model_ = _Booster(path)
        models.append(model)
    if not models:
        raise FileNotFoundError(f"No fold models in {model_dir}")
    return models


def predict_average(models, rows):
    return np.mean([m.predict_proba(rows) for m in models], axis=0)


def check_against_oof(gender, n=20000, seed=config.SEED):
    """Largest |difference| between a loaded fold model's prediction and the stored out-of-fold value on a sample
    of that fold's own held-out duels (should be ~0)."""
    duels = duel_data.load_duels(gender)
    table = pd.read_parquet(pipeline.output_dir(gender) / "duel_expected.parquet")
    models = load_fold_models(gender)
    sample = np.random.default_rng(seed).choice(len(duels), size=min(n, len(duels)), replace=False)
    worst = 0.0
    for k, model in enumerate(models):
        rows = sample[table["fold"].to_numpy()[sample] == k]
        p = model.predict_proba(duels.iloc[rows])
        worst = max(worst, float(np.abs(p - table.loc[rows, PROB_COLUMNS].to_numpy()).max()))
    return worst


def _connect():
    from low_minute_player_analysis import common
    return common.connect()


def build_with_retry(build, con, *args, attempts=3):
    """build(con, *args), reconnecting on a dropped MotherDuck connection. Returns (result, con)."""
    for attempt in range(attempts):
        try:
            return build(con, *args), con
        except duckdb.Error as error:
            if attempt == attempts - 1:
                raise
            print(f"  connection error ({error}); reconnecting")
            con = _connect()


def score_rest(gender, con=None, batch_matches=BATCH_MATCHES):
    """Defensive duels of matches outside the cohort, with their features and fold-average probabilities."""
    con = con or _connect()
    match_ids = con.execute(duel_data.rest_matches_sql(gender)).df()["match_id"].to_numpy()
    models = load_fold_models(gender)
    parts = []
    for start in range(0, len(match_ids), batch_matches):
        batch = match_ids[start:start + batch_matches]
        (duels, _), con = build_with_retry(lambda c, ids: duel_data.build_year(c, gender, None, ids), con, batch)
        if not len(duels):
            continue
        duels["phase_before"] = pd.Categorical(duels["phase_before"], categories=config.PHASE_BEFORE_LEVELS)
        probs = predict_average(models, duels)
        part = duels[["match_id", "def_event_id", "att_event_id", "outcome"]].copy()
        part[PROB_COLUMNS] = probs
        parts.append(part)
        print(f"{gender} rest: matches {start + len(batch):,}/{len(match_ids):,}, {len(duels):,} duels")
    return pd.concat(parts, ignore_index=True)
