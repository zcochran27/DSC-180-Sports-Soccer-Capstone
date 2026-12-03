"""Validate the persisted model handoff without fitting or inspecting model scores."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
from itertools import zip_longest
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def check(output, raw_dir):
    summary=json.loads((output/'dataset_summary.json').read_text())
    schema=json.loads((output/'feature_schema.json').read_text())
    manifest=json.loads((output/'split_manifest.json').read_text())['matches']
    games={str(g['match_id']):g for g in manifest}
    columns=schema['features']
    if len(columns)!=len(set(columns)):
        raise AssertionError('Duplicate feature names')
    for name,digest in summary['code_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, 'Source changed: rebuild dataset'
    assert hashlib.sha256((raw_dir/'matches.json').read_bytes()).hexdigest()==summary['manifest_sha256']
    for source in summary['sources']:
        assert hashlib.sha256((raw_dir/source['file']).read_bytes()).hexdigest()==source['sha256']
    seen_keys=set();seen_dates={};counts={}
    for split in ('train','validation','test'):
        with gzip.open(output/f'X_{split}.csv.gz','rt') as xf, gzip.open(output/f'y_{split}.csv.gz','rt') as yf, gzip.open(output/f'keys_{split}.csv.gz','rt') as kf:
            xs,ys,ks=csv.DictReader(xf),csv.DictReader(yf),csv.DictReader(kf)
            assert xs.fieldnames==columns, 'Feature schema mismatch'
            assert ys.fieldnames==['label_scores','label_concedes']
            n=0;pos=Counter();match_ids=set()
            for x,y,k in zip_longest(xs,ys,ks):
                assert x is not None and y is not None and k is not None, 'Unaligned exports'
                assert all(math.isfinite(float(x[c])) for c in columns)
                assert all(y[c] in ('0','1') for c in ys.fieldnames)
                key=(k['game_id'],k['action_id'])
                assert key not in seen_keys, 'Action leaked into multiple rows/splits'
                seen_keys.add(key)
                g=games[k['game_id']]
                assert g['split']==split
                date=k['date_utc'][:10]
                assert seen_dates.get(date,split)==split, 'Calendar date split leakage'
                seen_dates[date]=split
                assert k['action_valid']=='True' and k['label_safe']=='True' and k['ordering_ambiguous']=='False'
                match_ids.add(k['game_id']);n+=1
                for target in ys.fieldnames:pos[target]+=int(y[target])
            expected=summary['splits'][split]
            assert n==expected['model_rows'] and len(match_ids)==expected['model_matches']
            assert pos['label_scores']==expected['score_positives']
            assert pos['label_concedes']==expected['concede_positives']
            assert 0<pos['label_scores']<n and 0<pos['label_concedes']<n
            counts[split]=n
    dates={s:sorted(d for d,split in seen_dates.items() if split==s) for s in counts}
    assert dates['train'][-1]<dates['validation'][0] and dates['validation'][-1]<dates['test'][0]
    ledger_count=0;ledger_ids=set()
    with gzip.open(output/'conversion_ledger.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line);key=(r['game_id'],r['source_event_id'])
            assert key not in ledger_ids
            ledger_ids.add(key);ledger_count+=1
    assert ledger_count==summary['raw_events']
    action_count=0;action_sources=set();goals=Counter()
    with (output/'actions.jsonl').open() as f:
        for line in f:
            a=json.loads(line);gid=a['game_id'];g=games[gid];action_count+=1
            assert (gid,a['source_event_id']) in ledger_ids
            for eid in a['source_event_ids']:
                key=(gid,eid)
                assert key not in action_sources, 'Source event attributed to multiple actions'
                action_sources.add(key)
            if a['result_name']=='owngoal':
                team=g['away_team_id'] if a['team_id']==g['home_team_id'] else g['home_team_id']
                goals[(gid,str(team))]+=1
            elif a['result_name']=='success' and a['type_name'] in ('shot','shot_penalty','shot_freekick'):
                goals[(gid,a['team_id'])]+=1
    assert action_count==summary['converted_actions']
    report=json.loads((output/'conversion_report.json').read_text())
    for g in report['games']:
        if g['accepted']:
            game=games[g['game_id']]
            assert goals[(g['game_id'],str(game['home_team_id']))]==game['home_score']
            assert goals[(g['game_id'],str(game['away_team_id']))]==game['away_score']
    return {'passed':True,'checked_model_rows':counts,'checked_source_events':ledger_count,'checked_actions':action_count,'checks':['input/code fingerprints','aligned numeric X/y/key files','both target classes in every split','disjoint match/date partitions','full source ledger','no duplicate action/source attribution','goal reconciliation']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'outputs/men2025_pilot')
    p.add_argument('--raw-dir',type=Path,default=ROOT/'data/raw/men2025_pilot')
    args=p.parse_args()
    result=check(args.output,args.raw_dir)
    (args.output/'integrity_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
