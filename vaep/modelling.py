"""Shared model IO and probability assessment; no database or implicit test access."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent
TARGETS = ('label_scores', 'label_concedes')
MODEL_REASONS = {
    'constant': 'Training prevalence: the no-feature baseline in Decroos et al. (2019).',
    'logistic': 'L2/L-BFGS probability baseline, also compared in the original VAEP paper.',
    'xgboost': '100 depth-3 trees, learning rate 0.1: the paper appendix comparator; modern package and CPU settings differ.',
    'catboost': 'Main algorithm in the original paper. Explicit modern settings; not a claim to reproduce 2019 defaults.',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_split(folder, split):
    if split not in ('train', 'validation', 'test'):
        raise ValueError('Unknown partition')
    folder = Path(folder)
    columns = json.loads((folder / 'feature_schema.json').read_text())['features']
    X = pd.read_csv(folder / f'X_{split}.csv.gz')
    y = pd.read_csv(folder / f'y_{split}.csv.gz')
    keys = pd.read_csv(folder / f'keys_{split}.csv.gz', dtype={'game_id': str, 'action_id': str, 'team_id': str, 'player_id': str})
    if list(X) != columns or list(y) != list(TARGETS) or not len(X) == len(y) == len(keys):
        raise ValueError('Unaligned X/y/keys or incorrect feature schema')
    if not np.isfinite(X.to_numpy()).all() or not y.isin([0, 1]).all().all():
        raise ValueError('Invalid model inputs/labels')
    if keys.duplicated(['game_id', 'action_id']).any():
        raise ValueError('Duplicate action keys')
    return X, y, keys


def feature_columns(columns, variant):
    """Paper-inspired feature-set ablation on the existing representation."""
    if variant == 'all':
        return list(columns)
    locations = [c for c in columns if c == 'a0_present' or c.startswith(('a0_start_', 'a0_end_'))]
    types = [c for c in columns if c.startswith('a0_type_')]
    if variant == 'location':
        return locations
    if variant == 'type':
        return types
    if variant == 'location_type':
        return locations + types
    raise ValueError('Unknown feature variant')


def make_model(name, seed=19):
    if name == 'constant':
        from sklearn.dummy import DummyClassifier
        return DummyClassifier(strategy='prior')
    if name == 'logistic':
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver='lbfgs', max_iter=2500, random_state=seed))
    if name == 'xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                             objective='binary:logistic', eval_metric='logloss',
                             n_jobs=4, random_state=seed, tree_method='hist')
    if name == 'catboost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=1000, depth=6, learning_rate=0.03,
                                  l2_leaf_reg=3.0, loss_function='Logloss',
                                  random_seed=seed, thread_count=4,
                                  verbose=False, allow_writing_files=False)
    raise ValueError(name)


def metrics(y, p, baseline):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    if not len(y) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Empty or invalid predictions')
    brier = brier_score_loss(y, p)
    base_brier = brier_score_loss(y, np.full(len(y), baseline))
    return dict(n=len(y), positives=int(y.sum()), prevalence=float(y.mean()),
                mean_prediction=float(p.mean()),
                brier=float(brier), brier_skill=float(1-brier/base_brier) if base_brier else None,
                log_loss=float(log_loss(y, np.clip(p, 1e-12, 1-1e-12), labels=[0, 1])),
                roc_auc=float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
                average_precision=float(average_precision_score(y, p)) if y.sum() else None)


def reliability(y, p, bins=8):
    """Equal-count bins; identical probabilities stay together."""
    frame = pd.DataFrame({'y': np.asarray(y), 'p': np.asarray(p)})
    if frame.p.nunique() == 1:
        frame['bin'] = 0
    else:
        frame['bin'] = pd.qcut(frame.p, q=bins, duplicates='drop')
    return frame.groupby('bin', observed=True).agg(predicted=('p', 'mean'), observed=('y', 'mean'), n=('y', 'size'), positives=('y', 'sum')).reset_index(drop=True)


def match_bootstrap(y, p, game_ids, baseline, draws=1000, seed=19):
    """Paired differences against constant, resampling whole matches, action-weighted."""
    f = pd.DataFrame({'y': np.asarray(y), 'p': np.asarray(p), 'game': np.asarray(game_ids)})
    p = np.clip(f.p.to_numpy(), 1e-12, 1-1e-12)
    b = np.clip(baseline, 1e-12, 1-1e-12)
    f['brier_gain'] = (f.y-b)**2 - (f.y-f.p)**2
    f['log_loss_gain'] = -(f.y*np.log(b)+(1-f.y)*np.log(1-b)) + (f.y*np.log(p)+(1-f.y)*np.log(1-p))
    sums = f.groupby('game')[['brier_gain', 'log_loss_gain']].sum().to_numpy()
    counts = f.groupby('game').size().to_numpy()
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(counts), size=(draws, len(counts)))
    sampled = sums[indices].sum(axis=1)/counts[indices].sum(axis=1)[:, None]
    result = {'matches': len(counts), 'draws': draws, 'unit': 'whole match; action-weighted paired gain, positive favors model'}
    for i, col in enumerate(('brier_gain', 'log_loss_gain')):
        result[col] = {'estimate': float(sums[:, i].sum()/counts.sum()),
                       'low_95': float(np.quantile(sampled[:, i], .025)),
                       'high_95': float(np.quantile(sampled[:, i], .975))}
    return result
