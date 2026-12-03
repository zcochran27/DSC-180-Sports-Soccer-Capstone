"""Pass completion model: binary LightGBM, same setup as the duel outcome model (match-grouped early stopping,
match-grouped cross-fit with out-of-fold predictions), without the y-mirror (a pass's y, end_y and angle would
all have to flip together; the data has enough passes on both sides).

    p_complete = LGBM(geometry, type tags, phase_before, dist_30s, dist_ratio_30v60, delta_x_30s)
    pass_risk  = 1 - p_complete
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from duel_outcome_prediction.model import match_folds, split_matches
from pass_completion_prediction import config


class PassCompletionModel:
    def __init__(self, features=config.FEATURES, lgbm_params=None, seed=config.SEED):
        self.features = list(features)
        self.seed = seed
        self.lgbm_params = dict(config.LGBM_PARAMS, random_state=seed)
        self.lgbm_params.update(lgbm_params or {})

    def _matrix(self, df):
        X = df[self.features].copy()
        for col in X.columns:
            if col in config.CATEGORICAL:
                X[col] = pd.Categorical(X[col].astype(object), categories=config.CATEGORICAL[col])
            else:
                X[col] = X[col].astype(np.float32)
        return X.reset_index(drop=True)

    def fit(self, train):
        import lightgbm as lgb

        stop = split_matches(train, config.EARLY_STOP_SHARE, seed=self.seed + 1)
        y = train["complete"].to_numpy()
        self.model_ = lgb.LGBMClassifier(**self.lgbm_params)
        self.model_.fit(self._matrix(train.loc[~stop]), y[~stop],
                        eval_set=[(self._matrix(train.loc[stop]), y[stop])],
                        callbacks=[lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False)])
        self.best_iteration_ = int(self.model_.best_iteration_ or self.model_.n_estimators)
        self.n_train_ = int((~stop).sum())
        return self

    def predict_proba(self, df):
        """P(complete) per row."""
        if not len(df):
            return np.empty(0)
        return self.model_.predict_proba(self._matrix(df))[:, 1]

    def feature_importance(self):
        booster = self.model_.booster_
        return pd.DataFrame({"feature": booster.feature_name(),
                             "gain": booster.feature_importance("gain"),
                             "splits": booster.feature_importance("split")})

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model_.booster_.save_model(str(path))
        meta = {"features": self.features, "best_iteration": self.best_iteration_, "n_train": self.n_train_,
                "lgbm_params": self.lgbm_params, "categorical": config.CATEGORICAL}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def cross_fit(passes, features=config.FEATURES, n_folds=config.N_FOLDS, seed=config.SEED, lgbm_params=None,
              model_dir=None):
    """Out-of-fold p_complete for every pass. Returns (DataFrame p_complete / fold with passes' index, models)."""
    folds = match_folds(passes["match_id"], n_folds, seed)
    probs = np.full(len(passes), np.nan)
    models = []
    for k in range(n_folds):
        held = folds == k
        model = PassCompletionModel(features, lgbm_params, seed=seed + k).fit(passes.loc[~held])
        probs[held] = model.predict_proba(passes.loc[held])
        models.append(model)
        if model_dir is not None:
            model.save(Path(model_dir) / f"fold_{k}.txt")
        print(f"  fold {k}: {held.sum():,} passes predicted, {model.best_iteration_} trees")
    return pd.DataFrame({"p_complete": probs, "fold": folds}, index=passes.index), models
