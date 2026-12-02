"""Fixed four-window CatBoost study, plus a 24-training-match size control.

All matches are used; Parquet batches and on-disk float32 arrays bound Python
memory. CatBoost quantizes using training-only borders. Fits are sequential.
Validation results are frozen before the single 2024 assessment.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostClassifier, Pool

from vaep.extract_multiseason import file_hash
from vaep.modelling import dump, metrics, reliability, match_bootstrap
from vaep.window_features import MAX_FEATURES, LABELS, context_columns

ROOT=Path(__file__).resolve().parent
COMBINATIONS=((3,10),(5,10),(3,5),(3,15))
PARAMETERS=dict(iterations=1000,depth=6,learning_rate=.03,l2_leaf_reg=3.,loss_function='Logloss',
                random_seed=19,thread_count=4,allow_writing_files=False,use_best_model=False,
                used_ram_limit='3gb',verbose=100)


def prepare_cache(dataset,cache):
    manifest=json.loads((dataset/'dataset.json').read_text())
    fingerprint=file_hash(dataset/'dataset.json')
    marker=cache/'manifest.json'
    if marker.exists():
        existing=json.loads(marker.read_text())
        if existing['dataset_sha256']!=fingerprint:raise ValueError('Cache provenance mismatch')
        return existing
    counts={s:sum(x['rows'] for x in manifest['seasons'] if x['split']==s) for s in ('train','validation','test')}
    if any(n==0 for n in counts.values()):raise ValueError('Empty chronological split')
    d=manifest['date_ranges']
    if not d['train']['last']<d['validation']['first'] or not d['validation']['last']<d['test']['first']:
        raise ValueError('Season/date chronology overlaps')
    need=sum(counts.values())*(4*len(MAX_FEATURES)+len(LABELS)+1+16)
    if need+2*2**30>shutil.disk_usage(dataset).free:raise RuntimeError('Insufficient disk for bounded-memory feature arrays')
    cache.mkdir(parents=True,exist_ok=True)
    for split,n in counts.items():
        X=np.memmap(cache/f'{split}_X.f32',dtype='float32',mode='w+',shape=(n,len(MAX_FEATURES)),order='F')
        y=np.memmap(cache/f'{split}_y.u8',dtype='uint8',mode='w+',shape=(n,len(LABELS)+1))
        ids=np.memmap(cache/f'{split}_ids.i64',dtype='int64',mode='w+',shape=(n,2))
        offset=0
        for source in manifest['seasons']:
            if source['split']!=split:continue
            path=dataset/source['file']
            if file_hash(path)!=source['sha256']:raise ValueError('Common-cohort source fingerprint changed')
            for batch in pq.ParquetFile(path).iter_batches(batch_size=4096,columns=list(MAX_FEATURES)+list(LABELS)+['is_current_goal','game_id','action_id']):
                size=batch.num_rows
                values=np.column_stack([batch.column(c).to_numpy() for c in MAX_FEATURES])
                if not np.isfinite(values).all():raise ValueError('Non-finite features')
                X[offset:offset+size]=values
                y[offset:offset+size]=np.column_stack([batch.column(c).to_numpy() for c in list(LABELS)+['is_current_goal']])
                ids[offset:offset+size]=np.column_stack([np.asarray(batch.column(c).to_pylist(),dtype='int64') for c in ('game_id','action_id')])
                offset+=size
            print(f'Prepared {split}: {source["year"]} {source["term"]} ({offset:,} rows so far)',flush=True)
        if offset!=n:raise ValueError('Parquet/matrix row mismatch')
        X.flush();y.flush();ids.flush();del X,y,ids;gc.collect()
    result=dict(dataset_sha256=fingerprint,counts=counts,features=list(MAX_FEATURES),labels=list(LABELS),layout='float32 Fortran-order feature memmap; uint8 labels; int64 join-only IDs')
    dump(marker,result)
    return result


def arrays(cache,info,split):
    n=info['counts'][split]
    return (np.memmap(cache/f'{split}_X.f32',dtype='float32',mode='r',shape=(n,len(MAX_FEATURES)),order='F'),
            np.memmap(cache/f'{split}_y.u8',dtype='uint8',mode='r',shape=(n,len(LABELS)+1)),
            np.memmap(cache/f'{split}_ids.i64',dtype='int64',mode='r',shape=(n,2)))


def target_index(target,horizon):return list(LABELS).index(f'label_{target}_h{horizon}')


def assess(y,p,ids,baseline,current_goals,target,candidate,output):
    output.mkdir(parents=True,exist_ok=True)
    scores=[]
    for subset,mask in [('all',np.ones(len(y),dtype=bool)),('excluding_current_goals',current_goals==0)]:
        scores.append(dict(candidate=candidate,target=target,subset=subset,**metrics(y[mask],p[mask],baseline)))
    pd.DataFrame(scores).to_csv(output/'metrics.csv',index=False)
    reliability(y,p).to_csv(output/'calibration.csv',index=False)
    dump(output/'match_bootstrap.json',match_bootstrap(y,p,ids[:,0],baseline,draws=1000))
    frame=pd.DataFrame({'game_id':ids[:,0],'y':y,'p':p})
    rows=[]
    for gid,g in frame.groupby('game_id',sort=False):
        rows.append(dict(game_id=int(gid),**metrics(g.y,g.p,baseline)))
    pd.DataFrame(rows).to_csv(output/'per_match.csv',index=False)
    # Numeric IDs are join keys, never features. Predictive outputs remain local.
    pd.DataFrame({'game_id':ids[:,0],'action_id':ids[:,1],'p':p}).to_parquet(output/'predictions.parquet',index=False,compression='zstd')
    dump(output/'complete.json',{'candidate':candidate,'target':target,'n':len(y),'metrics_sha256':file_hash(output/'metrics.csv')})
    return scores


def trained_model(dataset,cache,info,output,candidate,context,horizon,target,small=False):
    folder=output/'models'/candidate/target
    folder.mkdir(parents=True,exist_ok=True)
    done=folder/'validation_complete.json'
    if done.exists():
        saved=json.loads(done.read_text())
        if file_hash(folder/'model.cbm')!=saved['model_sha256']:raise ValueError('Model fingerprint changed')
        print('Already validated:',candidate,target,flush=True)
        return saved
    X,y,ids=arrays(cache,info,'train')
    label=np.asarray(y[:,target_index(target,horizon)])
    selected_ids=None
    if small:
        unique=np.unique(ids[:,0])
        selected_ids=sorted(unique,key=lambda g:hashlib.sha256(f'{int(g)}:19'.encode()).digest())[:24]
        keep=np.isin(ids[:,0],selected_ids)
        X=np.asfortranarray(X[keep]);label=label[keep]
    if len(np.unique(label))!=2:raise ValueError('A training target lacks both classes')
    prevalence=float(label.mean())
    columns=context_columns(context)
    ignored=[i for i,c in enumerate(MAX_FEATURES) if c not in columns]
    print(f'Fitting {candidate}/{target}: {len(label):,} rows; {len(columns)} effective features',flush=True)
    start=time.monotonic()
    pool=Pool(X,label=label,feature_names=list(MAX_FEATURES),thread_count=4)
    pool.quantize(border_count=254,random_seed=19,used_ram_limit='3gb')
    borders=folder/'training_borders.tsv';pool.save_quantization_borders(str(borders))
    # Reference settings are fixed, not tuned on the 2024 assessment.
    model=CatBoostClassifier(**PARAMETERS,ignored_features=ignored)
    model.fit(pool)
    model.save_model(str(folder/'model.cbm'))
    del pool,X,y,ids;gc.collect()
    Xv,yv,iv=arrays(cache,info,'validation')
    validation=Pool(Xv,feature_names=list(MAX_FEATURES),thread_count=4)
    validation.quantize(input_borders=str(borders),used_ram_limit='3gb')
    p=model.predict_proba(validation)[:,1]
    scores=assess(np.asarray(yv[:,target_index(target,horizon)]),p,iv,prevalence,np.asarray(yv[:,-1]),target,candidate,folder/'validation')
    saved=dict(candidate=candidate,context=context,horizon=horizon,target=target,small_control=small,
               train_rows=len(label),training_prevalence=prevalence,training_matches=[int(g) for g in selected_ids] if small else 'all eligible training matches',
               elapsed_seconds=time.monotonic()-start,parameters=model.get_all_params(),
               model_sha256=file_hash(folder/'model.cbm'),validation_scores=scores)
    dump(done,saved)
    del model,validation,Xv,yv,iv,p;gc.collect()
    return saved


def run(dataset,output,iterations=1000,validation_only=False):
    global PARAMETERS
    PARAMETERS={**PARAMETERS,'iterations':iterations}
    output.mkdir(parents=True,exist_ok=True)
    cache=output/'matrix_cache';info=prepare_cache(dataset,cache)
    experiment_path=output/'experiment.json'
    spec=dict(dataset_sha256=info['dataset_sha256'],combinations=[list(x) for x in COMBINATIONS],
              small_training_matches=24,parameters=PARAMETERS,seed=19,
              primary_model='CatBoost numeric features; same hyperparameters as pilot',
              quantization='254 training-only borders; validation/test use frozen borders; no class balancing or calibration',
              selection='Compare context 3 vs 5 only within horizon 10 using validation Brier. Different horizons are distinct prediction tasks, not ranked by raw loss.',
              versions={p:importlib.metadata.version(p) for p in ('catboost','numpy','pandas','pyarrow','scikit-learn')},
              code_sha256={p:file_hash(ROOT/p) for p in ('run_multiseason.py','window_features.py','modelling.py')})
    if experiment_path.exists():
        if json.loads(experiment_path.read_text())!=spec:raise ValueError('Resumed experiment code/settings differ; use a new run directory')
    else:dump(experiment_path,spec)
    if (output/'complete.json').exists():
        complete=json.loads((output/'complete.json').read_text())
        if complete['test_metrics_sha256']!=file_hash(output/'test_metrics.csv'):
            raise ValueError('Stored test assessment changed')
        if complete['frozen_choices_sha256']!=file_hash(output/'frozen_choices.json'):
            raise ValueError('Frozen choices changed')
        print('Study already complete; stored test assessment preserved byte-for-byte.',flush=True)
        return
    fitted=[]
    tasks=[('small24_c3_h10',3,10,True)]+[(f'full_c{c}_h{h}',c,h,False) for c,h in COMBINATIONS]
    for name,context,horizon,small in tasks:
        for target in ('scores','concedes'):
            fitted.append(trained_model(dataset,cache,info,output,name,context,horizon,target,small))
    rows=[dict(partition='validation',**row) for fit in fitted for row in fit['validation_scores']]
    pd.DataFrame(rows).to_csv(output/'validation_metrics.csv',index=False)
    frozen=output/'frozen_choices.json'
    chosen={}
    for target in ('scores','concedes'):
        candidates=[r for r in rows if r['target']==target and r['subset']=='all' and r['candidate'] in ('full_c3_h10','full_c5_h10')]
        chosen[target]=min(candidates,key=lambda r:(r['brier'],r['log_loss']))['candidate']
    freeze=dict(context_choice_h10=chosen,experiment_sha256=file_hash(experiment_path),
                model_sha256={f'{f["candidate"]}/{f["target"]}':f['model_sha256'] for f in fitted},
                note='All models/settings frozen before assessing 2024. Horizon tasks remain separate.')
    if frozen.exists() and json.loads(frozen.read_text())!=freeze:raise ValueError('Frozen model choices changed')
    if not frozen.exists():dump(frozen,freeze)
    if validation_only:
        print('Validation complete; test remains unassessed.',flush=True);return
    Xt,yt,it=arrays(cache,info,'test')
    results=[]
    for fit in fitted:
        folder=output/'models'/fit['candidate']/fit['target']
        destination=folder/'test'
        if (destination/'complete.json').exists():
            # Resume reads the same stored assessment; it does not re-fit/re-select.
            rows=pd.read_csv(destination/'metrics.csv').to_dict('records')
        else:
            model=CatBoostClassifier();model.load_model(str(folder/'model.cbm'))
            test=Pool(Xt,feature_names=list(MAX_FEATURES),thread_count=4)
            test.quantize(input_borders=str(folder/'training_borders.tsv'),used_ram_limit='3gb')
            p=model.predict_proba(test)[:,1]
            rows=assess(np.asarray(yt[:,target_index(fit['target'],fit['horizon'])]),p,it,fit['training_prevalence'],np.asarray(yt[:,-1]),fit['target'],fit['candidate'],destination)
            del model,test,p;gc.collect()
        results.extend(dict(partition='test',**r) for r in rows)
        print('Test stored:',fit['candidate'],fit['target'],flush=True)
    pd.DataFrame(results).to_csv(output/'test_metrics.csv',index=False)
    dump(output/'complete.json',dict(frozen_choices_sha256=file_hash(frozen),test_metrics_sha256=file_hash(output/'test_metrics.csv'),
         note='Single fixed retrospective 2024 assessment; no model revisions selected using test outcomes.'))
    print('Expanded study complete:',output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=ROOT/'outputs/men2019_2024_windows')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/models_men2019_2024')
    p.add_argument('--iterations',type=int,default=1000,help='1000 for the fixed study; smaller only for separately named smoke tests')
    p.add_argument('--validation-only',action='store_true')
    args=p.parse_args();run(args.dataset,args.output,args.iterations,args.validation_only)
