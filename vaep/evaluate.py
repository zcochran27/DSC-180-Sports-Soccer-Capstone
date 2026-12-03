"""Assess validation or explicitly unseal test using the frozen experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from vaep.modelling import ROOT, TARGETS, digest, dump, load_split, match_bootstrap, metrics, reliability


def run(dataset, experiment, split, unseal=False):
    if split == 'test' and not unseal:
        raise ValueError('Test requires --unseal-test after model choices are frozen')
    registry = json.loads((experiment/'experiment.json').read_text())
    if digest(dataset/'dataset_summary.json') != registry['dataset_summary_sha256']:
        raise ValueError('Dataset provenance mismatch')
    output = experiment/f'evaluation_{split}'
    if output.exists():
        raise ValueError('Evaluation already exists; preserve it rather than repeating test decisions')
    X, y, keys = load_split(dataset, split)
    output.mkdir()
    scores, per_match, intervals, calibration = [], [], [], []
    predictions = keys.copy()
    action_map = {}
    with (dataset/'actions.jsonl').open() as f:
        for line in f:
            a=json.loads(line)
            action_map[(str(a['game_id']),str(a['action_id']))] = a
    current_goals=[]
    for k in keys.itertuples():
        a=action_map[(k.game_id,k.action_id)]
        current_goals.append(a['result_name'] in ('goal','owngoal') or
                             a['type_name'] in ('shot','shot_penalty','shot_freekick') and a['result_name']=='success')
    for entry in registry['candidates']:
        candidate,target=entry['candidate'],entry['target']
        bundle=joblib.load(experiment/'models'/f'{candidate}__{target}.joblib')
        model=bundle['model']
        p=model.predict_proba(X[bundle['columns']])[:,list(model.classes_).index(1)]
        predictions[f'{candidate}__{target}']=p
        base=registry['training_prevalence'][target]
        scores.append(dict(candidate=candidate,target=target,subset='all',**metrics(y[target],p,base)))
        mask=~pd.Series(current_goals).to_numpy()
        scores.append(dict(candidate=candidate,target=target,subset='excluding_current_goals',**metrics(y[target][mask],p[mask],base)))
        ci=match_bootstrap(y[target],p,keys.game_id,base)
        intervals.append(dict(candidate=candidate,target=target,**ci))
        cal=reliability(y[target],p)
        cal['candidate'],cal['target']=candidate,target
        calibration.append(cal)
        for gid,indices in keys.groupby('game_id').groups.items():
            per_match.append(dict(candidate=candidate,target=target,game_id=gid,**metrics(y[target].iloc[indices],p[indices],base)))
    pd.DataFrame(scores).to_csv(output/'metrics.csv',index=False)
    pd.DataFrame(per_match).to_csv(output/'per_match_metrics.csv',index=False)
    pd.concat(calibration,ignore_index=True).to_csv(output/'calibration.csv',index=False)
    predictions.to_csv(output/'predictions.csv.gz',index=False)
    dump(output/'match_bootstrap.json',intervals)
    dump(output/'assessment.json',dict(split=split,selected=registry['selected'],experiment_sha256=digest(experiment/'experiment.json'),
         test_policy='Single frozen assessment; candidate choices remain validation-only',
         scoring='Observed ten-action outcomes, not ground truth action/player value',
         uncertainty='Eight evaluation matches; intervals are descriptive pilot evidence, not definitive recruitment validation'))
    print(pd.DataFrame(scores).query("subset == 'all'").to_string(index=False))
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=ROOT/'outputs/men2025_pilot')
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--split',choices=['validation','test'],default='validation')
    parser.add_argument('--unseal-test',action='store_true')
    args=parser.parse_args()
    run(args.dataset,args.experiment,args.split,args.unseal_test)
