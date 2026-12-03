"""Duel outcome model: the 3-class LightGBM of event_clustering/duel_clustering/duel_zones.py (same classes,
label rule, LGBM settings, y-mirror augmentation and symmetric predictions), extended with the phase before the
duel and the speed-of-play features.

    P(beat), P(recovered), P(stopped) = LGBM(x, y, phase_before, dist_30s, dist_ratio_30v60, delta_x_30s,
                                                att_duel_type)

- y-mirror: every training row is duplicated with y -> 80 - y (phase and SOP do not change under that flip) and
  predictions are averaged over (y, 80 - y), so a duel and its mirror image get exactly the same probabilities.
- Early stopping on a match-grouped slice of the training matches (no match on both sides).
- cross_fit: K folds grouped by match. Each duel's probabilities come from the model that did not see its match.

    model = DuelOutcomeModel(config.FEATURES).fit(train)
    probs = model.predict_proba(test)                 # (n, 3) in config.CLASSES order
    oof, models = cross_fit(duels)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from duel_outcome_prediction import config
from event_clustering.duel_clustering import duel_zones

assert config.CLASSES == duel_zones.CLASS_NAMES

PROB_COLUMNS = [f"p_{c}" for c in config.CLASSES]


def match_folds(match_ids, n_folds, seed=config.SEED):
    """Fold number per row; every match lands in exactly one fold."""
    unique = np.unique(np.asarray(match_ids))
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of = pd.Series(np.arange(len(unique)) % n_folds, index=unique[order])
    return fold_of.reindex(np.asarray(match_ids)).to_numpy()


def split_matches(df, share, seed=config.SEED):
    """Boolean mask: True for rows of a random `share` of the matches."""
    unique = np.unique(df["match_id"].to_numpy())
    rng = np.random.default_rng(seed)
    chosen = rng.choice(unique, size=max(1, int(round(share * len(unique)))), replace=False)
    return df["match_id"].isin(chosen).to_numpy()


def label_codes(df):
    return pd.Categorical(df["outcome"], categories=config.CLASSES).codes.astype(int)


class DuelOutcomeModel:
    def __init__(self, features=config.FEATURES, lgbm_params=None, seed=config.SEED):
        self.features = list(features)
        self.seed = seed
        self.lgbm_params = dict(config.LGBM_PARAMS, random_state=seed)
        self.lgbm_params.update(lgbm_params or {})

    def _matrix(self, df, mirror=False):
        X = df[self.features].copy()
        if mirror and "y" in X:
            X["y"] = duel_zones.PITCH_Y - X["y"]
        for col, levels in config.CATEGORICAL.items():
            if col in X:
                values = X[col].astype(object)
                if col == "att_duel_type":
                    values = values.where(values.notna(), "none")
                X[col] = pd.Categorical(values, categories=levels)
        for col in X.columns.difference(config.CATEGORICAL):
            X[col] = X[col].astype(float)
        return X.reset_index(drop=True)

    def _augmented(self, df):
        codes = label_codes(df)
        X = pd.concat([self._matrix(df), self._matrix(df, mirror=True)], ignore_index=True)
        return X, np.r_[codes, codes]

    def fit(self, train):
        import lightgbm as lgb

        if (label_codes(train) < 0).any():
            raise ValueError("Unknown outcome label")
        stop = split_matches(train, config.EARLY_STOP_SHARE, seed=self.seed + 1)
        X_fit, y_fit = self._augmented(train.loc[~stop])
        X_stop, y_stop = self._augmented(train.loc[stop])
        self.model_ = lgb.LGBMClassifier(**self.lgbm_params)
        self.model_.fit(X_fit, y_fit, eval_set=[(X_stop, y_stop)],
                        callbacks=[lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False)])
        if list(self.model_.classes_) != [0, 1, 2]:
            raise ValueError("Every class must appear in the training data")
        self.best_iteration_ = int(self.model_.best_iteration_ or self.model_.n_estimators)
        self.n_train_ = int((~stop).sum())
        return self

    def predict_proba(self, df):
        """(n, 3) [P(beat), P(recovered), P(stopped)], exactly symmetric in y about 40."""
        if not len(df):
            return np.empty((0, 3))
        p = self.model_.predict_proba(self._matrix(df))
        if "y" not in self.features:
            return p
        return (p + self.model_.predict_proba(self._matrix(df, mirror=True))) / 2

    def feature_importance(self):
        booster = self.model_.booster_
        return pd.DataFrame({"feature": booster.feature_name(),
                             "gain": booster.feature_importance("gain"),
                             "splits": booster.feature_importance("split")})

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model_.booster_.save_model(str(path))
        meta = {"features": self.features, "classes": config.CLASSES, "best_iteration": self.best_iteration_,
                "n_train": self.n_train_, "lgbm_params": self.lgbm_params,
                "categorical": config.CATEGORICAL}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def cross_fit(duels, features=config.FEATURES, n_folds=config.N_FOLDS, seed=config.SEED, lgbm_params=None,
              model_dir=None):
    """Out-of-fold probabilities for every duel. Returns (DataFrame p_beat / p_recovered / p_stopped / fold with
    the duels' index, list of fitted models)."""
    folds = match_folds(duels["match_id"], n_folds, seed)
    probs = np.full((len(duels), 3), np.nan)
    models = []
    for k in range(n_folds):
        held = folds == k
        model = DuelOutcomeModel(features, lgbm_params, seed=seed + k).fit(duels.loc[~held])
        probs[held] = model.predict_proba(duels.loc[held])
        models.append(model)
        if model_dir is not None:
            model.save(Path(model_dir) / f"fold_{k}.txt")
        print(f"  fold {k}: {held.sum():,} duels predicted, {model.best_iteration_} trees")
    out = pd.DataFrame(probs, columns=PROB_COLUMNS, index=duels.index)
    out["fold"] = folds
    return out, models
