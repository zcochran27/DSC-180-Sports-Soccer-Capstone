"""Validation diagnostics and source-linked pitch cards for the VAEP pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Rectangle
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from vaep.modelling import ROOT, TARGETS
from vaep.value_actions import SHOT_TYPES, is_goal

COLORS={'constant__all':'#8b939c','logistic__all':'#3779a6','xgboost__all':'#b37534','catboost__all':'#2b8168'}
LABELS={'label_scores':'Scoring','label_concedes':'Conceding'}


def pitch(ax):
    ax.set_facecolor('#f3f6f1')
    for x,y,w,h in [(0,0,105,68),(0,13.84,16.5,40.32),(88.5,13.84,16.5,40.32),
                    (0,24.84,5.5,18.32),(99.5,24.84,5.5,18.32)]:
        ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor='#9aa89b',lw=1))
    ax.plot([52.5,52.5],[0,68],color='#9aa89b',lw=1)
    ax.add_patch(Circle((52.5,34),9.15,fill=False,edgecolor='#9aa89b',lw=1))
    ax.scatter([11,94],[34,34],s=6,color='#9aa89b')
    ax.add_patch(Arc((11,34),18.3,18.3,theta1=-53,theta2=53,color='#9aa89b',lw=1))
    ax.add_patch(Arc((94,34),18.3,18.3,theta1=127,theta2=233,color='#9aa89b',lw=1))
    ax.set(xlim=(-2,107),ylim=(-3,73),aspect='equal')
    ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values():s.set_visible(False)
    ax.annotate('Focal team attacks',xy=(105,71),xytext=(75,71),ha='right',va='center',
                fontsize=8,color='#586759',arrowprops=dict(arrowstyle='->',color='#586759'))


def draw_action(ax,a,focal,highlight=False,label=None):
    if not a.get('action_valid',True):return
    sx,sy,ex,ey=(a[k] for k in ('start_x','start_y','end_x','end_y'))
    if str(a['team_id'])!=str(focal):sx,sy,ex,ey=105-sx,68-sy,105-ex,68-ey
    # Only pass/carry payload endpoints describe observed movement.
    measured=a.get('endpoint_method') in ('provider_pass_endpoint','provider_carry_endpoint')
    color=('#256b58' if a.get('vaep_value',0)>=0 else '#bd4b46') if highlight else '#8e9aa6'
    alpha=1 if highlight else .55
    if measured and np.hypot(ex-sx,ey-sy)>.3:
        ax.annotate('',xy=(ex,ey),xytext=(sx,sy),arrowprops=dict(arrowstyle='-|>',color=color,
                    lw=2.8 if highlight else 1.1,alpha=alpha,linestyle='--' if a['type_name']=='dribble' else '-'))
    ax.scatter([sx],[sy],s=65 if highlight else 20,color=color,alpha=alpha,zorder=5)
    if label:ax.annotate(label,(sx,sy),xytext=(4,5),textcoords='offset points',fontsize=8,color=color)


def diagnostic_plots(dataset,experiment,split,output):
    folder=experiment/f'evaluation_{split}'
    scores=pd.read_csv(folder/'metrics.csv')
    cal=pd.read_csv(folder/'calibration.csv')
    pred=pd.read_csv(folder/'predictions.csv.gz')
    y=pd.read_csv(dataset/f'y_{split}.csv.gz')
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    for ax,target in zip(axes,TARGETS):
        d=scores[(scores.target==target)&(scores.subset=='all')&scores.candidate.isin(COLORS)]
        names=d.candidate.tolist()
        ax.bar(range(len(d)),100*d.brier_skill,color=[COLORS[n] for n in names])
        ax.set_xticks(range(len(d)),[n.split('__')[0] for n in names],rotation=15)
        ax.axhline(0,color='grey',lw=.8)
        ax.set(title=LABELS[target],ylabel='Brier skill vs training prevalence (%)')
    fig.suptitle(f'{split.title()} probability accuracy | 8 complete matches',fontsize=13)
    fig.tight_layout();fig.savefig(output/'brier_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for col,target in enumerate(TARGETS):
        ax=axes[0,col]
        for name,color in COLORS.items():
            d=cal[(cal.target==target)&(cal.candidate==name)]
            ax.plot(d.predicted,d.observed,'o-',label=name.split('__')[0],color=color,ms=4)
        # Rare-event range is shown with a clear zoom; complete values remain in CSV.
        upper=max(.03,float(cal[(cal.target==target)&cal.candidate.isin(COLORS)].observed.max())*1.12,
                  float(cal[(cal.target==target)&cal.candidate.isin(COLORS)].predicted.max())*1.12)
        ax.plot([0,upper],[0,upper],'--',color='grey',lw=.8)
        ax.set(xlim=(0,upper),ylim=(0,upper),title=LABELS[target]+' calibration',xlabel='Mean predicted probability',ylabel='Observed frequency')
        ax.legend(fontsize=8)
        ax=axes[1,col]
        for name,color in COLORS.items():
            if name=='constant__all':
                continue  # A constant's PR endpoints would draw a misleading diagonal.
            precision,recall,_=precision_recall_curve(y[target],pred[f'{name}__{target}'])
            ax.plot(recall,precision,label=name.split('__')[0],color=color,lw=1.3)
        ax.axhline(y[target].mean(),color='grey',ls='--',lw=.8,label='Evaluation prevalence')
        ax.set(xlabel='Recall',ylabel='Precision',title=LABELS[target]+' precision–recall',xlim=(0,1),ylim=(0,1))
    fig.suptitle(f'{split.title()} diagnostics | equal-count calibration bins; counts in calibration.csv',fontsize=12)
    fig.tight_layout();fig.savefig(output/'probability_diagnostics.png',dpi=160);plt.close(fig)


def gallery(values,actions,output,split):
    d=values[(values.status=='priced')&values.individual_credit_eligible].copy()
    d['is_goal']=d.apply(lambda r:is_goal(r.to_dict()),axis=1)
    move=d[d.type_name.isin(['pass','cross','dribble','take_on']) & ~d.is_goal & (d.reset_reason=='none')]
    defensive=d[d.type_name.isin(['tackle','interception','defensive_duel','keeper_save','clearance'])]
    selections=[('Highest value overall',d.nlargest(1,'vaep_value')),
                ('Highest non-shot action',move.nlargest(1,'vaep_value')),
                ('Largest defensive component',defensive.nlargest(1,'defensive_value')),
                ('Most negative action',d.nsmallest(1,'vaep_value')),
                ('Highest measured pass/carry',move[move.endpoint_method.isin(['provider_pass_endpoint','provider_carry_endpoint'])].nlargest(1,'vaep_value')),
                ('Random ordinary action',d[~d.is_goal].sample(1,random_state=19))]
    groups={}
    for a in actions:groups.setdefault(str(a['game_id']),[]).append(a)
    fig,axes=plt.subplots(3,2,figsize=(13,15))
    records=[]
    for ax,(category,frame) in zip(axes.flat,selections):
        pitch(ax)
        if frame.empty:ax.set_title(category+': none eligible');continue
        row=frame.iloc[0].to_dict();seq=groups[str(row['game_id'])]
        index=next(i for i,a in enumerate(seq) if str(a['action_id'])==str(row['action_id']))
        history=[a for a in seq[max(0,index-2):index] if a['period_id']==row['period_id'] and a.get('segment_id')==row['segment_id']]
        for i,a in enumerate(history):draw_action(ax,a,row['team_id'],label=str(i+1))
        draw_action(ax,row,row['team_id'],True,label=str(len(history)+1))
        title=f"{category}\n{row['type_name'].replace('_',' ')} | VAEP {row['vaep_value']:+.3f}"
        ax.set_title(title,fontsize=11,loc='left',pad=12)
        time=float(row['time_seconds']);clock=f"{int(time//60):02d}:{int(time%60):02d}"
        caption=(f"Match {row['game_id']} | P{row['period_id']} {clock} | event {row['source_event_id']}\n"
                 f"Score: {row['p_scores_before']:.3f} → {row['p_scores']:.3f}   "
                 f"Concede: {row['p_concedes_before']:.3f} → {row['p_concedes']:.3f}\n"
                 f"Offensive {row['offensive_value']:+.3f} | Defensive {row['defensive_value']:+.3f}\n"
                 f"Endpoint: {row['endpoint_method']} | Reset: {row['reset_reason']}")
        ax.text(0,-.06,caption,transform=ax.transAxes,va='top',fontsize=8,color='#3e4853',linespacing=1.5)
        records.append(dict(category=category,**row))
    fig.suptitle(f'CatBoost VAEP pilot | {split} examples, not validated player rankings',fontsize=16,y=.995)
    fig.text(.5,.012,'Arrows use measured pass/carry endpoints. Other events are points; shots do not show measured trajectories.\nGrey context is earlier observed action; opposing-team events are rotated into the focal team frame.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.055,1,.97),h_pad=7,w_pad=2)
    fig.savefig(output/'action_gallery.png',dpi=160);plt.close(fig)
    pd.DataFrame(records).to_csv(output/'gallery_events.csv',index=False)
    # A single source-linked sequence with probabilities in one common team frame.
    measured_move=move[move.endpoint_method.isin(['provider_pass_endpoint','provider_carry_endpoint'])]
    if measured_move.empty:
        return
    focus=measured_move.nlargest(1,'vaep_value').iloc[0]
    seq=groups[str(focus.game_id)]
    lookup={(str(r.game_id),str(r.action_id)):r for r in values.itertuples()}
    index=next(i for i,a in enumerate(seq) if str(a['action_id'])==str(focus.action_id))
    chosen=[a for a in seq[max(0,index-3):index+3] if a['period_id']==focus.period_id and a.get('segment_id')==focus.segment_id]
    fig,(ax,timeline)=plt.subplots(1,2,figsize=(13,5),gridspec_kw={'width_ratios':[1.4,1]})
    pitch(ax); points=[]
    for i,a in enumerate(chosen):
        r=lookup.get((str(a['game_id']),str(a['action_id'])))
        if r is None:continue
        item=r._asdict();draw_action(ax,item,focus.team_id,str(a['action_id'])==str(focus.action_id),str(i+1))
        s,c=(r.p_scores,r.p_concedes) if str(a['team_id'])==str(focus.team_id) else (r.p_concedes,r.p_scores)
        points.append((i+1,s,c))
    if points:
        x,s,c=np.array(points).T
        timeline.plot(x,s,'o-',label='Focal team scores',color='#2b8168')
        timeline.plot(x,c,'o-',label='Focal team concedes',color='#bd4b46')
        timeline.set(xlabel='Numbered action',ylabel='Predicted probability',ylim=(0,None))
        timeline.legend(fontsize=9)
        highlight_step=next(i+1 for i,a in enumerate(chosen) if str(a['action_id'])==str(focus.action_id))
        timeline.axvline(highlight_step,color='#9aa89b',ls=':',lw=1)
    ax.set_title(f"{focus.type_name.replace('_',' ')} | model VAEP {focus.vaep_value:+.3f}\nMatch {focus.game_id} | source event {focus.source_event_id}",fontsize=11,loc='left')
    timeline.set_title('After-action probability timeline',fontsize=12)
    fig.text(.5,.02,'Exploratory pilot values. Surrounding observed actions explain context; later actions were not inputs for the highlighted action.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,1));fig.savefig(output/'sequence_example.png',dpi=160);plt.close(fig)


def run(dataset,experiment,split):
    evaluation=experiment/f'evaluation_{split}'
    output=evaluation/'figures';output.mkdir(exist_ok=True)
    diagnostic_plots(dataset,experiment,split,output)
    values=pd.read_csv(evaluation/'action_values_catboost__all.csv.gz',dtype={'game_id':str,'action_id':str,'source_event_id':str,'team_id':str,'player_id':str})
    actions=[json.loads(line) for line in (dataset/'actions.jsonl').open()]
    gallery(values,actions,output,split)
    print(output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=ROOT/'outputs/men2025_pilot')
    p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--split',choices=['validation','test'],default='validation')
    args=p.parse_args();run(args.dataset,args.experiment,args.split)
