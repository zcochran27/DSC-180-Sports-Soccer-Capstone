"""Independently inspect persisted seasonal inputs without rebuilding features."""
from collections import Counter
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from vaep.extract_multiseason import file_hash
from vaep.modelling import dump
from vaep.window_features import MAX_FEATURES, LABELS

ROOT=Path(__file__).resolve().parent


def run(raw,dataset):
    source=json.loads((raw/'manifest.json').read_text())
    data=json.loads((dataset/'dataset.json').read_text())
    if file_hash(raw/'manifest.json')!=data['manifest_sha256']:
        raise ValueError('Manifest fingerprint changed')
    games={str(g['match_id']):g for g in source['matches']}
    seen_games=set();all_rows=0;seasons=[];rejections=Counter()
    for season in data['seasons']:
        for name,field in [('file','sha256'),('action_file','actions_sha256'),('ledger_file','ledger_sha256')]:
            if file_hash(dataset/season[name])!=season[field]:raise ValueError('Artifact fingerprint changed')
        expected={k for k,g in games.items() if int(g['year'])==season['year'] and g['term']==season['term']}
        reports=season['match_reports']
        if {r['game_id'] for r in reports}!=expected:raise ValueError('Missing match reconciliation reports')
        accepted={r['game_id'] for r in reports if r['accepted']}
        for r in reports:
            if not r['accepted']:rejections.update(r['reasons'])
        last=None;keys=set();season_games=set();count=0;positives=Counter()
        parquet=pq.ParquetFile(dataset/season['file'])
        if len(set(parquet.schema_arrow.names))!=len(parquet.schema_arrow.names):raise ValueError('Repeated columns')
        for batch in parquet.iter_batches(batch_size=4096):
            X=np.column_stack([batch.column(c).to_numpy() for c in MAX_FEATURES])
            if not np.isfinite(X).all():raise ValueError('Nonfinite feature value')
            y=np.column_stack([batch.column(c).to_numpy() for c in LABELS])
            if not np.isin(y,[0,1]).all():raise ValueError('Nonbinary outcome')
            for target in ('scores','concedes'):
                nested=np.column_stack([batch.column(f'label_{target}_h{h}').to_numpy() for h in (5,10,15)])
                if (np.diff(nested,axis=1)<0).any():raise ValueError('Nested horizon labels disagree')
            for lag in range(5):
                if not (batch.column(f'a{lag}_present').to_numpy()==1).all():raise ValueError('Incomplete history in common cohort')
            if np.any((batch.column('is_current_goal').to_numpy()==1) & (y[:,:2].sum(axis=1)==0)):
                raise ValueError('Current goal absent from shortest outcome window')
            for c in LABELS:positives[c]+=int(batch.column(c).to_numpy().sum())
            rows=batch.select(['game_id','action_id','date_utc','year','term','action_valid','label_safe','ordering_ambiguous']).to_pylist()
            for row in rows:
                gid=row['game_id'];g=games[gid]
                if gid not in accepted or row['year']!=int(g['year']) or row['term']!=g['term'] or row['date_utc']!=g['date_utc']:
                    raise ValueError('Row does not match approved match metadata')
                if g['split']!=season['split']:raise ValueError('Match crossed chronological partitions')
                if row['action_valid']!='True' or row['label_safe']!='True' or row['ordering_ambiguous']!='False':
                    raise ValueError('Unsafe row entered common cohort')
                if gid!=last:
                    if gid in season_games or gid in seen_games:raise ValueError('Repeated or split match')
                    season_games.add(gid);keys=set();last=gid
                if row['action_id'] in keys:raise ValueError('Duplicate action key')
                keys.add(row['action_id'])
            count+=batch.num_rows
        if count!=season['rows'] or dict(positives)!=season['label_positives'] or len(season_games)!=season['matches_with_rows']:
            raise ValueError('Persisted counts disagree')
        seen_games.update(season_games);all_rows+=count
        seasons.append(dict(year=season['year'],term=season['term'],split=season['split'],rows=count,matches_with_rows=len(season_games),rejected_matches=len(expected)-len(accepted)))
        print('Validated:',season['year'],season['term'],f'{count:,} rows',flush=True)
    if all_rows!=data['rows']:raise ValueError('Global row count mismatch')
    d=data['date_ranges']
    if not d['train']['last']<d['validation']['first']<d['validation']['last']<d['test']['first']:
        raise ValueError('Chronology overlap')
    result=dict(status='passed',rows=all_rows,matches_with_rows=len(seen_games),seasons=seasons,
                rejected_match_reasons=dict(rejections),dataset_sha256=file_hash(dataset/'dataset.json'),
                checks=['artifact fingerprints','approved match/date/split alignment','unique action keys','finite features',
                        'complete five-action presence','binary and nested horizon labels','safe conversion flags','persisted counts'])
    dump(dataset/'validation.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=ROOT/'data/raw/men2019_2024')
    p.add_argument('--dataset',type=Path,default=ROOT/'outputs/men2019_2024_windows')
    args=p.parse_args();run(args.raw,args.dataset)
