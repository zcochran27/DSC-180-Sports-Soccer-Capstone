"""Summarize frozen outcomes, with paired model-versus-model match intervals."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from vaep.modelling import dump
from vaep.window_features import LABELS

ROOT=Path(__file__).resolve().parent


def paired_gain(y,reference,candidate,game_ids,draws=1000):
    y=np.asarray(y);reference=np.asarray(reference);candidate=np.asarray(candidate)
    b0=(y-reference)**2;b1=(y-candidate)**2
    p0=np.clip(reference,1e-12,1-1e-12);p1=np.clip(candidate,1e-12,1-1e-12)
    l0=-(y*np.log(p0)+(1-y)*np.log(1-p0));l1=-(y*np.log(p1)+(1-y)*np.log(1-p1))
    frame=pd.DataFrame(dict(game=np.asarray(game_ids),brier_gain=b0-b1,log_loss_gain=l0-l1))
    grouped=frame.groupby('game');sums=grouped[['brier_gain','log_loss_gain']].sum().to_numpy();counts=grouped.size().to_numpy()
    rng=np.random.default_rng(19);sample=rng.integers(0,len(counts),size=(draws,len(counts)))
    gains=sums[sample].sum(axis=1)/counts[sample].sum(axis=1)[:,None]
    result=dict(actions=len(y),matches=len(counts),reference_brier=float(b0.mean()),candidate_brier=float(b1.mean()))
    for i,name in enumerate(('brier_gain','log_loss_gain')):
        result[name]=float(sums[:,i].sum()/counts.sum())
        result[name+'_low95']=float(np.quantile(gains[:,i],.025))
        result[name+'_high95']=float(np.quantile(gains[:,i],.975))
    return result


def run(experiment):
    if not (experiment/'complete.json').exists():raise RuntimeError('Frozen test assessment is not complete')
    output=experiment/'summary';output.mkdir(exist_ok=True)
    cache=experiment/'matrix_cache';manifest=json.loads((cache/'manifest.json').read_text());rows=[]
    for split in ('validation','test'):
        n=manifest['counts'][split]
        labels=np.memmap(cache/f'{split}_y.u8',dtype='uint8',mode='r',shape=(n,len(LABELS)+1))
        ids=np.memmap(cache/f'{split}_ids.i64',dtype='int64',mode='r',shape=(n,2))
        for reference,candidate,name in [('small24_c3_h10','full_c3_h10','More training matches'),
                                          ('full_c3_h10','full_c5_h10','Longer action context')]:
            for target in ('scores','concedes'):
                p0=pd.read_parquet(experiment/'models'/reference/target/split/'predictions.parquet')
                p1=pd.read_parquet(experiment/'models'/candidate/target/split/'predictions.parquet')
                if not np.array_equal(p0[['game_id','action_id']].to_numpy(),ids) or not np.array_equal(p1[['game_id','action_id']].to_numpy(),ids):
                    raise ValueError('Pairwise predictions do not use identical original action keys')
                y=np.asarray(labels[:,list(LABELS).index(f'label_{target}_h10')])
                for subset,mask in [('all',np.ones(n,dtype=bool)),('excluding_current_goals',labels[:,-1]==0)]:
                    rows.append(dict(partition=split,comparison=name,reference=reference,candidate=candidate,target=target,subset=subset,
                                **paired_gain(y[mask],p0.p.to_numpy()[mask],p1.p.to_numpy()[mask],ids[:,0][mask])))
    pd.DataFrame(rows).to_csv(output/'paired_model_comparisons.csv',index=False)
    metrics=pd.read_csv(experiment/'test_metrics.csv')
    full=metrics[(metrics['subset']=='all')&metrics.candidate.str.startswith('full_')]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    order=['full_c3_h5','full_c3_h10','full_c3_h15','full_c5_h10']
    for ax,target in zip(axes,('scores','concedes')):
        d=full[full.target==target].set_index('candidate').reindex(order)
        ax.bar(['3 / 5','3 / 10','3 / 15','5 / 10'],100*d.brier_skill,color=['#3779a6','#2b8168','#b37534','#8762a8'])
        ax.axhline(0,color='grey',lw=.8);ax.set(title=target.title(),xlabel='Context / outcome actions',ylabel='Brier skill vs horizon-specific constant (%)')
    fig.suptitle('Men NCAA 2024 | fixed historical assessment',fontsize=13)
    fig.tight_layout();fig.savefig(output/'window_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,target in zip(axes,('scores','concedes')):
        d=metrics[(metrics['subset']=='all')&(metrics.target==target)].set_index('candidate').reindex(['small24_c3_h10','full_c3_h10'])
        ax.bar(['24 training matches','Full training cohort'],d.brier,color=['#8b939c','#2b8168'])
        ax.set(title=target.title(),ylabel='Brier score (lower is better)')
    fig.suptitle('Same 2024 actions, same 3/10 windows, different training amount',fontsize=12)
    fig.tight_layout();fig.savefig(output/'training_size_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    calibration=[]
    for row,split in enumerate(('validation','test')):
        for col,target in enumerate(('scores','concedes')):
            ax=axes[row,col]
            upper=.03
            for candidate,color,label in [('small24_c3_h10','#8b939c','24 training matches'),('full_c3_h10','#2b8168','All training matches')]:
                d=pd.read_csv(experiment/'models'/candidate/target/split/'calibration.csv')
                calibration.extend(d.assign(partition=split,target=target,candidate=candidate).to_dict('records'))
                ax.plot(d.predicted,d.observed,'o-',color=color,label=label,ms=4)
                upper=max(upper,float(d.predicted.max())*1.1,float(d.observed.max())*1.1)
            upper=min(1.,upper)
            ax.plot([0,upper],[0,upper],'--',color='grey',lw=.8)
            ax.set(xlim=(0,upper),ylim=(0,upper),title=f'{split.title()}: {target}',xlabel='Mean predicted probability',ylabel='Observed frequency')
            ax.legend(fontsize=8)
    fig.suptitle('3/10 probability calibration | equal-count bins, ties kept together',fontsize=12)
    fig.tight_layout();fig.savefig(output/'calibration_comparison.png',dpi=160);plt.close(fig)
    pd.DataFrame(calibration).to_csv(output/'calibration_comparison.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,target in zip(axes,('scores','concedes')):
        upper=.03
        for candidate,color in zip(order,('#3779a6','#2b8168','#b37534','#8762a8')):
            d=pd.read_csv(experiment/'models'/candidate/target/'test/calibration.csv')
            ax.plot(d.predicted,d.observed,'o-',color=color,label=candidate.removeprefix('full_'),ms=3)
            upper=max(upper,float(d.predicted.max())*1.1,float(d.observed.max())*1.1)
        upper=min(1.,upper);ax.plot([0,upper],[0,upper],'--',color='grey',lw=.8)
        ax.set(xlim=(0,upper),ylim=(0,upper),title=target.title(),xlabel='Mean predicted probability',ylabel='Observed frequency')
        ax.legend(fontsize=8)
    fig.suptitle('2024 calibration by action windows | distinct outcome targets',fontsize=12)
    fig.tight_layout();fig.savefig(output/'window_calibration.png',dpi=160);plt.close(fig)
    importance=[]
    for candidate in ('full_c3_h10','full_c5_h10'):
        for target in ('scores','concedes'):
            model=CatBoostClassifier();model.load_model(str(experiment/'models'/candidate/target/'model.cbm'))
            for name,value in zip(model.feature_names_,model.get_feature_importance()):
                lag=name.split('_')[0] if name.startswith('a') else 'score_and_clock'
                importance.append(dict(candidate=candidate,target=target,feature=name,context_group=lag,importance=float(value)))
    importance=pd.DataFrame(importance)
    importance.to_csv(output/'feature_importance.csv',index=False)
    importance.groupby(['candidate','target','context_group']).importance.sum().reset_index().to_csv(output/'context_importance.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,6))
    for ax,target in zip(axes,('scores','concedes')):
        d=importance[(importance.candidate=='full_c3_h10') & (importance.target==target)].nlargest(12,'importance').sort_values('importance')
        ax.barh(d.feature,d.importance,color='#2b8168')
        ax.set(title=target.title(),xlabel='Within-model importance (%)')
    fig.suptitle('3/10 CatBoost training feature importance | predictive, not causal',fontsize=12)
    fig.tight_layout();fig.savefig(output/'feature_importance.png',dpi=160);plt.close(fig)
    dump(output/'summary.json',dict(status='completed frozen assessment',
        paired_gain_sign='Positive Brier/log-loss gain favors candidate over reference',
        interval='1000 whole-match paired bootstrap draws; overlapping actions are not independent',
        horizons='Distinct prediction tasks; compare prevalence and horizon-specific skill, not raw loss across tasks'))
    print(pd.DataFrame(rows).query("partition=='test' and subset=='all'").to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,default=ROOT/'outputs/models_men2019_2024')
    args=p.parse_args();run(args.experiment)
