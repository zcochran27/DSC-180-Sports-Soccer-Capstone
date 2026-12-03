"""Fit the predeclared VAEP pilot comparison. Reads train/validation ONLY."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import math
import warnings

import joblib
import pandas as pd

from vaep.modelling import ROOT, TARGETS, MODEL_REASONS, digest, dump, feature_columns, load_split, make_model, metrics


def run(dataset, output, models, ablations=True):
    if output.exists():
        raise ValueError('Use a new run directory; existing experiments are not overwritten')
    X, y, keys = load_split(dataset, 'train')
    Xv, yv, kv = load_split(dataset, 'validation')
    if set(keys.game_id) & set(kv.game_id) or keys.date_utc.max() >= kv.date_utc.min():
        raise ValueError('Invalid chronological match split')
    # Ensure all requested dependencies exist before creating an experiment.
    for name in models:
        make_model(name)
    output.mkdir(parents=True)
    (output / 'models').mkdir()
    versions = {'python': platform.python_version()}
    for package in ('numpy', 'pandas', 'scikit-learn', 'xgboost', 'catboost', 'matplotlib'):
        try: versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: pass
    registry = {
        'scope': '40-match men NCAA Fall 2025 pilot; custom v3 representation',
        'versions': versions, 'seed': 19,
        'selection': 'lowest validation Brier; log loss breaks ties; separate scoring/conceding choices',
        'primary_metrics': ['brier', 'roc_auc'], 'additional_metrics': ['log_loss', 'average_precision', 'calibration', 'match-bootstrap paired gains'],
        'class_weights': 'none', 'calibration': 'none in first fixed comparison',
        'training_policy': 'train only; no early stopping or test access; numeric one-hot features retained',
        'dataset_summary_sha256': digest(dataset / 'dataset_summary.json'),
        'input_sha256': {f'{kind}_{s}.csv.gz': digest(dataset/f'{kind}_{s}.csv.gz') for s in ('train', 'validation') for kind in ('X','y','keys')},
        'code_sha256': {p: digest(ROOT/p) for p in ('modelling.py', 'train.py')},
        'features': list(X), 'training_prevalence': {t: float(y[t].mean()) for t in TARGETS},
        'model_reasons': {n: MODEL_REASONS[n] for n in models}, 'candidates': [],
        'paper': 'https://doi.org/10.1145/3292500.3330758',
    }
    # Configuration is persisted before fitting, rather than reconstructed after results.
    candidates = [(n, 'all') for n in models]
    if ablations and 'catboost' in models:
        candidates += [('catboost', v) for v in ('location', 'type', 'location_type')]
    registry['candidate_names'] = [f'{n}__{v}' for n,v in candidates]
    dump(output/'experiment.json', registry)
    scores, predictions = [], kv.copy()
    for name, variant in candidates:
        candidate = f'{name}__{variant}'
        cols = feature_columns(list(X), variant)
        for target in TARGETS:
            model = make_model(name)
            print(f'Fitting {candidate}: {target}, {len(cols)} features', flush=True)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                model.fit(X[cols], y[target])
            warning_text = [str(w.message) for w in caught]
            p = model.predict_proba(Xv[cols])[:, list(model.classes_).index(1)]
            predictions[f'{candidate}__{target}'] = p
            score = dict(candidate=candidate, target=target, partition='validation', feature_count=len(cols),
                         warnings='; '.join(warning_text), **metrics(yv[target], p, registry['training_prevalence'][target]))
            scores.append(score)
            bundle = {'model': model, 'columns': cols, 'candidate': candidate, 'target': target}
            joblib.dump(bundle, output/'models'/f'{candidate}__{target}.joblib')
            params = model.get_all_params() if name == 'catboost' else model.get_params(deep=False)
            # Persist scalar constructor settings; pipeline settings are explicit in modelling.py.
            registry['candidates'].append(dict(candidate=candidate, target=target, features=len(cols),
                parameters={k:(None if isinstance(v,float) and not math.isfinite(v) else v)
                            for k,v in params.items() if isinstance(v,(str,int,float,bool,type(None)))}, warnings=warning_text))
            print(f"  validation Brier={score['brier']:.6f}, log loss={score['log_loss']:.6f}", flush=True)
    frame = pd.DataFrame(scores)
    frame.to_csv(output/'validation_metrics.csv', index=False)
    predictions.to_csv(output/'validation_predictions.csv.gz', index=False)
    selected = {}
    for target in TARGETS:
        best = frame[frame.target == target].sort_values(['brier','log_loss','candidate']).iloc[0]
        selected[target] = best.candidate
    registry['selected'] = selected
    dump(output/'experiment.json', registry)
    print('Frozen choices:', selected, flush=True)
    return registry


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT/'outputs/men2025_pilot')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--models', nargs='+', choices=list(MODEL_REASONS), default=['constant','logistic','xgboost','catboost'])
    parser.add_argument('--no-ablations', action='store_true')
    args = parser.parse_args()
    run(args.dataset, args.output, args.models, not args.no_ablations)
