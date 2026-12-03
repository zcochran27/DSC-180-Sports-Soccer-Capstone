"""Perspective-safe VAEP differences on original action adjacency, with explicit resets.

Reference restart constants and 10-second reset follow socceraction formula.py.
Additional segment/period exclusions and own-goal reset are project conventions.
No player ranks are emitted; ambiguous duel actors are not individual credit.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import pandas as pd

from vaep.modelling import ROOT, TARGETS, dump

SHOT_TYPES = {'shot', 'shot_penalty', 'shot_freekick'}
DUEL_REVIEW = {'aerial_duel','loose_ball_duel','duel_aerial','duel_loose_ball'}
REFERENCE_PRIORS = {'shot_penalty': .792453, 'corner_crossed': .046500,
                    'corner_short': .046500, 'corner_pass': .046500}


def is_goal(a):
    return a['result_name'] in ('goal', 'owngoal') or a['type_name'] in SHOT_TYPES and a['result_name'] == 'success'


def price_actions(actions, predictions, restart_policy='reference'):
    if restart_policy not in ('reference', 'no_fixed_priors'):
        raise ValueError('Unknown restart policy')
    prediction_map = {}
    for p in predictions:
        key = (str(p['game_id']), str(p['action_id']))
        if key in prediction_map:
            raise ValueError('Duplicate prediction key')
        pair = (float(p['p_scores']), float(p['p_concedes']))
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in pair):
            raise ValueError('Invalid probabilities')
        prediction_map[key] = pair
    seen=set(); previous={}; rows=[]
    for a in actions:
        gid,aid=str(a['game_id']),str(a['action_id'])
        key=(gid,aid)
        if key in seen:
            raise ValueError('Duplicate action key')
        seen.add(key)
        prev=previous.get(gid)
        if prev and (a['period_id'],a['time_seconds']) < (prev['period_id'],prev['time_seconds']):
            raise ValueError('Input actions are not chronological')
        previous[gid]=a
        if key not in prediction_map:
            continue
        ps,pc=prediction_map[key]
        row=dict(a, p_scores=ps, p_concedes=pc, p_scores_before=None, p_concedes_before=None,
                 offensive_value=None, defensive_value=None, vaep_value=None,
                 status='priced', reset_reason='none', restart_policy=restart_policy,
                 individual_credit_eligible=str(a.get('player_id','')) not in ('','0','None') and a['type_name'] not in DUEL_REVIEW)
        if not a.get('action_valid',True) or a.get('ordering_ambiguous',False):
            row['status']='invalid_action'
        elif not prev or prev['period_id'] != a['period_id'] or prev.get('segment_id') != a.get('segment_id'):
            row['status']='sequence_boundary'
        elif not prev.get('action_valid',True) or prev.get('ordering_ambiguous',False):
            row['status']='invalid_predecessor'
        else:
            pp=prediction_map.get((gid,str(prev['action_id'])))
            if is_goal(prev):
                before_s,before_c=0.0,0.0
                row['reset_reason']='previous_goal'
            elif a['time_seconds']-prev['time_seconds'] > 10:
                before_s,before_c=0.0,0.0
                row['reset_reason']='gap_over_10_seconds'
            elif pp is None:
                row['status']='missing_predecessor_prediction'
                rows.append(row)
                continue
            else:
                before_s,before_c=pp if str(prev['team_id'])==str(a['team_id']) else pp[::-1]
            if restart_policy=='reference' and a['type_name'] in REFERENCE_PRIORS:
                before_s=REFERENCE_PRIORS[a['type_name']]
                row['reset_reason'] += '|reference_restart_prior'
            row.update(p_scores_before=before_s,p_concedes_before=before_c,
                       offensive_value=ps-before_s,defensive_value=before_c-pc,
                       vaep_value=ps-before_s+before_c-pc)
        rows.append(row)
    if set(prediction_map)-seen:
        raise ValueError('Predictions refer to nonexistent actions')
    return rows


def run(dataset, experiment, split, candidate=None):
    registry=json.loads((experiment/'experiment.json').read_text())
    evaluation=experiment/f'evaluation_{split}'
    pred=pd.read_csv(evaluation/'predictions.csv.gz',dtype={'game_id':str,'action_id':str})
    choices={t: candidate or registry['selected'][t] for t in TARGETS}
    pairs=pred[['game_id','action_id']].copy()
    pairs['p_scores']=pred[f"{choices['label_scores']}__label_scores"]
    pairs['p_concedes']=pred[f"{choices['label_concedes']}__label_concedes"]
    actions=[json.loads(line) for line in (dataset/'actions.jsonl').open()]
    suffix=candidate or 'selected'
    output=evaluation/f'action_values_{suffix}.csv.gz'
    if output.exists():
        raise ValueError('Action values already exist; choose a new experiment')
    values=pd.DataFrame(price_actions(actions,pairs.to_dict('records')))
    alternative=pd.DataFrame(price_actions(actions,pairs.to_dict('records'),'no_fixed_priors'))
    values['vaep_without_fixed_restart_priors']=alternative.vaep_value
    values.to_csv(output,index=False)
    dump(evaluation/f'action_values_{suffix}_summary.json',dict(
        choices=choices,status_counts=dict(Counter(values.status)),
        reference_priors=REFERENCE_PRIORS,gap_reset_seconds=10,
        representation='custom v3; observed post-action probability differences, not causal effects',
        individual_credit='aerial/loose-ball representatives excluded; no player rankings',
        excluded='first state of each period/segment, invalid predecessors, unavailable predecessor predictions',
        sensitivity='alternate column removes fixed penalty/corner priors, keeping other resets',
        source='https://raw.githubusercontent.com/ML-KULeuven/socceraction/master/socceraction/vaep/formula.py'))
    print(output)
    print(values.status.value_counts().to_string())
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=ROOT/'outputs/men2025_pilot')
    p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--split',choices=['validation','test'],default='validation')
    p.add_argument('--candidate',help='Explicit comparison model; default is validation-selected pair')
    args=p.parse_args()
    run(args.dataset,args.experiment,args.split,args.candidate)
