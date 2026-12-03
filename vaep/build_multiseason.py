"""Convert seasonal Parquet exports one match at a time; preserve the frozen pilot.

Writes one common-cohort feature/label Parquet per source season. A completed
season is immutable and resumable, with source and code fingerprints.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from vaep.convert import convert_events
from vaep.extract_multiseason import file_hash, split_for_year
from vaep.features import METADATA_COLUMNS
from vaep.window_features import MAX_FEATURES, LABELS, common_rows

ROOT=Path(__file__).resolve().parent


def schema():
    fields=[pa.field(c,pa.float32()) for c in MAX_FEATURES]
    fields += [pa.field(c,pa.int8()) for c in LABELS]
    fields += [pa.field(c,pa.string()) for c in METADATA_COLUMNS]
    fields += [pa.field('is_current_goal',pa.int8()),pa.field('year',pa.int16()),pa.field('term',pa.string())]
    return pa.schema(fields)


def iter_matches(path):
    last_id=None;current=[]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
        for event in batch.to_pylist():
            gid=str(event['match_id'])
            if last_id is not None and gid!=last_id:
                yield last_id,current
                current=[]
            current.append(event);last_id=gid
    if current:yield last_id,current


def process_match(item):
    gid,events,g=item
    if len(events)!=int(g['expected_rows']):raise ValueError('Manifest/source count disagreement')
    converted=convert_events(events,[g])
    accepted=converted['report']['games'][0]['accepted']
    rows=common_rows(converted['actions'],[g]) if accepted else []
    return gid,len(events),converted,rows


def processed_matches(source,games,workers):
    if workers==1:
        for gid,events in iter_matches(source):yield process_match((gid,events,games[gid]))
        return
    # Bound in-flight matches rather than materializing every game's dictionaries.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending=deque()
        for gid,events in iter_matches(source):
            pending.append(pool.submit(process_match,(gid,events,games[gid])))
            if len(pending)>=workers*2:yield pending.popleft().result()
        while pending:yield pending.popleft().result()


def run(raw,output,wait=False,workers=1):
    manifest=json.loads((raw/'manifest.json').read_text())
    games={str(g['match_id']):g for g in manifest['matches']}
    output.mkdir(parents=True,exist_ok=True)
    code={n:file_hash(ROOT/n) for n in ['convert.py','features.py','window_features.py','build_multiseason.py']}
    stats=[]
    for year,term in sorted({(int(g['year']),g['term']) for g in games.values()}):
        source=raw/f'events_{year}_{term.lower()}.parquet'
        source_marker=source.with_name(source.name+'.verified.json')
        if wait:
            import time
            if not source.exists() or not source_marker.exists():
                print(f'Waiting for verified export {source.name}',flush=True)
            while not source.exists() or not source_marker.exists():time.sleep(5)
        elif not source.exists() or not source_marker.exists():
            raise RuntimeError(f'Export still incomplete: {source.name}; rerun after extraction finishes')
        source_info=json.loads(source_marker.read_text())
        if file_hash(source)!=source_info['sha256']:
            raise ValueError('Raw source fingerprint changed')
        name=f'common_{year}_{term.lower()}'
        destination=output/(name+'.parquet');marker=output/(name+'.verified.json')
        if destination.exists() and marker.exists():
            existing=json.loads(marker.read_text())
            if existing['source_sha256']!=source_info['sha256'] or existing['code_sha256']!=code:
                raise ValueError('Existing converted season uses different inputs/code; choose a new output directory')
            if file_hash(destination)!=existing['sha256']:raise ValueError('Converted season fingerprint changed')
            stats.append(existing);print(f'Already verified {name}: {existing["rows"]:,} rows',flush=True);continue
        temporary=destination.with_suffix('.partial')
        counts=Counter();positives=Counter();reports=[];seen=set()
        ledger_path=output/(name+'_ledger.jsonl.gz')
        action_path=output/(name+'_actions.jsonl.gz')
        import gzip
        with pq.ParquetWriter(temporary,schema(),compression='zstd') as writer,gzip.open(ledger_path,'wt') as ledger,gzip.open(action_path,'wt') as action_file:
            for gid,n_events,converted,rows in processed_matches(source,games,workers):
                if gid in seen or gid not in games:raise ValueError('Duplicate or unknown match in source export')
                seen.add(gid);g=games[gid]
                if int(g['year'])!=year or g['term']!=term or n_events!=int(g['expected_rows']):
                    raise ValueError('Manifest/source match disagreement')
                report=converted['report']['games'][0]
                reports.append(report)
                for item in converted['ledger']:ledger.write(json.dumps(item)+'\n')
                for item in converted['actions']:action_file.write(json.dumps(item)+'\n')
                if rows:
                    normalized=[]
                    for r in rows:
                        v={c:r[c] for c in MAX_FEATURES+LABELS}
                        v.update({c:str(r[c]) for c in METADATA_COLUMNS})
                        v.update(is_current_goal=r['is_current_goal'],year=year,term=term)
                        normalized.append(v)
                        for label in LABELS:positives[label]+=r[label]
                    writer.write_table(pa.Table.from_pylist(normalized,schema=schema()))
                counts.update(source_events=n_events,converted_actions=len(converted['actions']),rows=len(rows),
                              matches=1,accepted_matches=int(report['accepted']),matches_with_rows=int(bool(rows)))
                if counts['matches']%50==0:print(f'{year} {term}: {counts["matches"]} matches; {counts["rows"]:,} common actions',flush=True)
        expected_ids={gid for gid,g in games.items() if int(g['year'])==year and g['term']==term}
        if seen!=expected_ids:raise ValueError('Source does not contain all manifested matches')
        temporary.replace(destination)
        result=dict(year=year,term=term,split=split_for_year(year),file=destination.name,**dict(counts),
                    label_positives=dict(positives),source_sha256=source_info['sha256'],code_sha256=code,
                    sha256=file_hash(destination),match_reports=reports)
        result['action_file']=action_path.name
        result['actions_sha256']=file_hash(action_path)
        result['ledger_file']=ledger_path.name
        result['ledger_sha256']=file_hash(ledger_path)
        marker.write_text(json.dumps(result,indent=2)+'\n');stats.append(result)
        print(f'Verified {name}: {counts["rows"]:,} common actions',flush=True)
    total=dict(scope=manifest['scope'],seasons=stats,features=list(MAX_FEATURES),labels=list(LABELS),
               combinations=[[3,10],[5,10],[3,5],[3,15]],
               eligibility='same action IDs across windows; five contiguous valid history actions and fifteen complete horizon actions',
               split=manifest['split'],manifest_sha256=file_hash(raw/'manifest.json'),
               rows=sum(s['rows'] for s in stats),source_events=sum(s['source_events'] for s in stats))
    total['date_ranges']={s:dict(first=min(g['date_utc'] for g in games.values() if g['split']==s),
                               last=max(g['date_utc'] for g in games.values() if g['split']==s))
                          for s in ('train','validation','test')}
    total['worker_processes']=workers
    (output/'dataset.json').write_text(json.dumps(total,indent=2)+'\n')
    print('Common-cohort dataset complete:',output,flush=True)
    return total


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=ROOT/'data/raw/men2019_2024')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/men2019_2024_windows')
    p.add_argument('--wait-for-export',action='store_true')
    p.add_argument('--workers',type=int,choices=[1,2,3,4],default=3)
    args=p.parse_args();run(args.raw,args.output,args.wait_for_export,args.workers)
