"""Stream held-out source actions and plot selected 3/10-model review cases.

Retains only a bounded gallery in memory; no player leaderboard or causal claim.
"""
from collections import Counter
import argparse
import gzip
from itertools import groupby
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vaep.modelling import dump
from vaep.extract_multiseason import file_hash
from vaep.plot_actions import pitch,draw_action
from vaep.value_actions import is_goal,price_actions
from vaep.window_features import LABELS

ROOT=Path(__file__).resolve().parent


def run(dataset,experiment):
    if not (experiment/'complete.json').exists():raise RuntimeError('Fixed assessment is not complete')
    manifest=json.loads((dataset/'dataset.json').read_text())
    p0=pd.read_parquet(experiment/'models/full_c3_h10/scores/test/predictions.parquet')
    p1=pd.read_parquet(experiment/'models/full_c3_h10/concedes/test/predictions.parquet')
    if not p0[['game_id','action_id']].equals(p1[['game_id','action_id']]):raise ValueError('Scoring/conceding action keys differ')
    p0=p0.rename(columns={'p':'p_scores'});p0['p_concedes']=p1.p
    del p1
    cache=experiment/'matrix_cache';info=json.loads((cache/'manifest.json').read_text());n=info['counts']['test']
    labels=np.memmap(cache/'test_y.u8',dtype='uint8',mode='r',shape=(n,len(LABELS)+1))
    ids=np.memmap(cache/'test_ids.i64',dtype='int64',mode='r',shape=(n,2))
    if not np.array_equal(p0[['game_id','action_id']].to_numpy(),ids):raise ValueError('Gallery predictions/labels are unaligned')
    p0['label_scores_h10']=labels[:,list(LABELS).index('label_scores_h10')]
    p0['label_concedes_h10']=labels[:,list(LABELS).index('label_concedes_h10')]
    tails=[]
    for target in ('scores','concedes'):
        p=p0['p_'+target].to_numpy();y=p0['label_'+target+'_h10'].to_numpy()
        for subset,eligible in [('all',np.ones(n,dtype=bool)),('excluding_current_goals',labels[:,-1]==0)]:
            for threshold in (.1,.25,.5,.75,.9,.99):
                mask=eligible & (p>=threshold);size=int(mask.sum())
                tails.append(dict(target=target,subset=subset,probability_at_least=threshold,actions=size,
                                  matches=int(len(np.unique(ids[mask,0]))),
                                  predicted_mean=float(p[mask].mean()) if size else None,
                                  observed_frequency=float(y[mask].mean()) if size else None))
    indices=p0.groupby('game_id',sort=False).indices
    best={};rng=np.random.default_rng(19);ordinary=0;status=Counter();types={}

    def keep(category,score,row,history):
        if category not in best or score>best[category][0]:best[category]=(score,row,history)

    for season in manifest['seasons']:
        if season['split']!='test':continue
        if file_hash(dataset/season['action_file'])!=season['actions_sha256']:
            raise ValueError('Source action fingerprint changed')
        count=0
        with gzip.open(dataset/season['action_file'],'rt') as stream:
            objects=(json.loads(line) for line in stream)
            for gid,group in groupby(objects,key=lambda a:int(a['game_id'])):
                actions=list(group)
                if gid not in indices:continue
                predictions=p0.iloc[indices[gid]].to_dict('records')
                observed={str(p['action_id']):p for p in predictions}
                values=price_actions(actions,predictions)
                pos={str(a['action_id']):i for i,a in enumerate(actions)}
                for row in values:
                    original=observed[str(row['action_id'])]
                    row.update({name:int(original[name]) for name in ('label_scores_h10','label_concedes_h10')})
                    if is_goal(row):
                        row['review_note']='Recorded own goal; includes outcome recognition' if row['result_name']=='owngoal' else 'Recorded goal; includes outcome recognition'
                    elif row['p_scores']>.5 and row['label_scores_h10']==0:
                        row['review_note']='High scoring probability, but no observed goal in the 10-action window'
                        if row['endpoint_method']=='provider_pass_endpoint' and abs(row['end_x']-105)<.1 and abs(row['end_y']-34)<.1:
                            row['review_note']+='; recorded endpoint is the goal-centre coordinate'
                    else:row['review_note']='Exploratory model value; inspect source sequence before player interpretation'
                    status[row['status']]+=1
                    if row['status']!='priced' or not row['individual_credit_eligible']:continue
                    t=types.setdefault(row['type_name'],dict(actions=0,vaep_sum=0.,offensive_sum=0.,defensive_sum=0.))
                    t['actions']+=1;t['vaep_sum']+=row['vaep_value'];t['offensive_sum']+=row['offensive_value'];t['defensive_sum']+=row['defensive_value']
                    i=pos[str(row['action_id'])]
                    history=[a for a in actions[max(0,i-2):i] if a['period_id']==row['period_id'] and a.get('segment_id')==row.get('segment_id')]
                    keep('Highest overall model value',row['vaep_value'],row,history)
                    keep('Most negative model value',-row['vaep_value'],row,history)
                    if row['reset_reason']=='none' and row['endpoint_method'] in ('provider_pass_endpoint','provider_carry_endpoint') and not is_goal(row):
                        if row['endpoint_method']=='provider_pass_endpoint':keep('Highest measured pass',row['vaep_value'],row,history)
                        else:keep('Highest measured carry',row['vaep_value'],row,history)
                    if row['type_name'] in ('tackle','interception','defensive_duel','clearance','keeper_save'):
                        keep('Largest defensive component',row['defensive_value'],row,history)
                    if not is_goal(row):
                        ordinary+=1
                        if rng.integers(ordinary)==0:best['Random eligible non-goal action']=(0.,row,history)
                count+=1
                if count%200==0:print('Reviewed held-out matches:',count,flush=True)
    output=experiment/'summary';output.mkdir(exist_ok=True)
    order=['Highest overall model value','Highest measured pass','Largest defensive component',
           'Most negative model value','Highest measured carry','Random eligible non-goal action']
    fig,axes=plt.subplots(3,2,figsize=(13,15));records=[]
    for ax,category in zip(axes.flat,order):
        pitch(ax)
        if category not in best:ax.set_title(category+': none eligible');continue
        _,row,history=best[category]
        for i,a in enumerate(history):draw_action(ax,a,row['team_id'],label=str(i+1))
        draw_action(ax,row,row['team_id'],True,label=str(len(history)+1))
        name=row['type_name'].replace('_',' ')
        if is_goal(row):name+=' (own goal)' if row['result_name']=='owngoal' else ' (goal)'
        ax.set_title(f"{category}\n{name} | model VAEP {row['vaep_value']:+.3f}",loc='left',fontsize=11,pad=12)
        caption=(f"Match {row['game_id']} | P{row['period_id']} {row['time_seconds']/60:.2f} min | event {row['source_event_id']}\n"
                 f"Score {row['p_scores_before']:.3f} → {row['p_scores']:.3f} | Concede {row['p_concedes_before']:.3f} → {row['p_concedes']:.3f}\n"
                 f"Offensive {row['offensive_value']:+.3f} | Defensive {row['defensive_value']:+.3f}\n"
                 f"Observed 10-action window: score {row['label_scores_h10']} | concede {row['label_concedes_h10']}\n"
                 f"{row['endpoint_method']} | Reset: {row['reset_reason']}")
        ax.text(0,-.06,caption,transform=ax.transAxes,va='top',fontsize=8,linespacing=1.5,color='#3e4853')
        records.append(dict(category=category,**row))
    title='Synthetic layout check' if 'synthetic' in manifest['scope'].lower() else 'Men NCAA 2024'
    fig.suptitle(title+' | full-data 3/10 CatBoost action review',fontsize=15,y=.995)
    fig.text(.5,.012,'Exploratory model values, not causal effects or verified player skill. Arrows use measured pass/carry endpoints.\nPoint events and shots do not depict observed trajectories. Faint context is rotated into the focal team frame.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.055,1,.97),h_pad=7,w_pad=2);fig.savefig(output/'expanded_action_gallery.png',dpi=150);plt.close(fig)
    pd.DataFrame(records).to_csv(output/'review_events.csv',index=False)
    pd.DataFrame(tails).to_csv(output/'probability_tail_audit.csv',index=False)
    pd.DataFrame([dict(action_type=name,**stats,mean_vaep=stats['vaep_sum']/stats['actions']) for name,stats in types.items()]).to_csv(output/'action_type_values.csv',index=False)
    dump(output/'action_review.json',dict(status_counts=dict(status),uniform_random_non_goal_population=ordinary,
         scope='2024 common-cohort predictions; original source adjacency',model='full_c3_h10',
         attribution='ambiguous aerial/loose-ball representatives excluded',
         tail_diagnostic='Exploratory post-assessment thresholds, conditional on fixed models; small high-probability groups need caution',
         limitations='Selected extremes are audit candidates, not independent validation of the action metric'))
    print(output/'expanded_action_gallery.png',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=ROOT/'outputs/men2019_2024_windows')
    p.add_argument('--experiment',type=Path,default=ROOT/'outputs/models_men2019_2024')
    args=p.parse_args();run(args.dataset,args.experiment)
