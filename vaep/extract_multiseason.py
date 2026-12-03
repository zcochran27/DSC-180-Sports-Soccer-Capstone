"""Resumable read-only MotherDuck export; never contacts the Wyscout API.

Reads the existing project token into process memory without printing it. COPY
writes local Parquet files only; no database tables/views are created or changed.
"""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
# The database holds Fall 2021+ only since 2026-12-03, so new extractions go to a new folder.
# data/raw/men2019_2024 is the saved Fall 2019-2024 + Spring 2021 run (its manifest keeps the old SQL).
DEFAULT_OUTPUT=ROOT/'data/raw/men2021_2024'
EVENT_COLUMNS=('match_id event_id period minute second match_timestamp team_id opponent_team_id player_id '
 'type_primary type_secondary loc_x loc_y possession_id possession_event_index related_event_id pass_accurate '
 'pass_end_location_x pass_end_location_y carry_end_location_x carry_end_location_y shot_is_goal shot_on_target '
 'shot_body_part shot_goal_zone ground_duel_duel_type ground_duel_related_duel_id ground_duel_kept_possession '
 'ground_duel_recovered_possession ground_duel_take_on aerial_duel_related_duel_id aerial_duel_first_touch').split()

SCOPE_SQL="""SELECT DISTINCT m.match_id,m.comp_id,m.season_id,m.date_utc::VARCHAR date_utc,
 m.status,m.duration,m.home_team_id,m.away_team_id,m.home_score,m.away_score,
 c.name competition_name,st.year,st.term
FROM wyscout_dev.wyscout.matches m
JOIN wyscout_dev.wyscout.season_terms st USING(season_id,comp_id)
JOIN wyscout_dev.wyscout.competitions c USING(comp_id)
WHERE st.year BETWEEN 2021 AND 2024 AND st.kind='regular'
 AND c.gender='male' AND c.division_level=1 AND m.status='Played'
 AND st.term='Fall'"""

MANIFEST_SQL=f"""WITH scope AS ({SCOPE_SQL}),counts AS (
 SELECT e.match_id,count(*) expected_rows,count_if(e.period='1H') first_half,
 count_if(e.period='2H') second_half FROM wyscout_dev.wyscout.events e
 JOIN scope s USING(match_id) GROUP BY e.match_id)
SELECT s.*,n.expected_rows FROM scope s JOIN counts n USING(match_id)
WHERE s.duration='Regular' AND n.expected_rows>=800 AND n.first_half>0 AND n.second_half>0
ORDER BY s.year,s.term,s.date_utc,s.match_id"""

COVERAGE_SQL=f"""WITH scope AS ({SCOPE_SQL}),counts AS (
 SELECT e.match_id,count(*) n,count_if(e.period='1H') h1,count_if(e.period='2H') h2
 FROM wyscout_dev.wyscout.events e JOIN scope s USING(match_id) GROUP BY e.match_id)
SELECT s.year,s.term,count(*) stored_matches,count(n.match_id) matches_with_events,
 sum(coalesce(n.n,0)) event_rows,
 count_if(s.duration='Regular' AND n.n>=800 AND n.h1>0 AND n.h2>0) eligible_matches
FROM scope s LEFT JOIN counts n USING(match_id) GROUP BY s.year,s.term ORDER BY s.year,s.term"""


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def query_rows(con,sql):
    result=con.execute(sql)
    columns=[d[0] for d in result.description]
    return [dict(zip(columns,row)) for row in result.fetchall()]


def split_for_year(year):
    return 'train' if int(year)<=2022 else 'validation' if int(year)==2023 else 'test'


def run(output):
    import duckdb
    import pyarrow.parquet as pq
    from dotenv import load_dotenv
    load_dotenv(ROOT.parent/'.env',override=False)
    token=os.environ.get('MOTHERDUCK_TOKEN') or os.environ.get('motherduck_token')
    if not token:
        raise RuntimeError('No MotherDuck token in process environment or existing project .env; no credentials were read back or printed.')
    os.environ['motherduck_token']=token
    if int(duckdb.__version__.split('.')[0])>=2:
        raise RuntimeError('Use DuckDB <2 for the current project connection.')
    output.mkdir(parents=True,exist_ok=True)
    # Use only the existing database. No ingestion, DDL, or remote COPY destination.
    con=None
    try:
        con=duckdb.connect('md:wyscout_dev')
        path=output/'manifest.json'
        if path.exists():
            manifest=json.loads(path.read_text())
            if manifest['scope_sql']!=SCOPE_SQL:
                raise ValueError('Existing manifest scope differs; choose another output directory')
            games=manifest['matches']
        else:
            coverage=query_rows(con,COVERAGE_SQL)
            games=query_rows(con,MANIFEST_SQL)
            if not games or len({str(g['match_id']) for g in games})!=len(games):
                raise ValueError('Empty manifest or duplicate matches across term joins')
            for g in games:
                g['split']=split_for_year(g['year'])
                for key in ('match_id','comp_id','season_id','home_team_id','away_team_id'):g[key]=str(g[key])
            manifest=dict(scope='All eligible men NCAA D1 Fall 2021–2024',
                extracted_on=date.today().isoformat(),scope_sql=SCOPE_SQL,manifest_sql=MANIFEST_SQL,
                inclusion='Played regular-duration matches; >=800 stored events; both regulation halves',
                coverage=coverage,matches=games,
                split='train 2021–2022; validation 2023; test 2024',
                windows=[[3,10],[5,10],[3,5],[3,15]],
                code_sha256=file_hash(Path(__file__)))
            temporary=path.with_suffix('.partial')
            temporary.write_text(json.dumps(manifest,indent=2,default=str)+'\n');temporary.replace(path)
        sources=[]
        for year,term in sorted({(int(g['year']),g['term']) for g in games}):
            subset=[g for g in games if int(g['year'])==year and g['term']==term]
            expected=sum(int(g['expected_rows']) for g in subset)
            name=f'events_{year}_{term.lower()}.parquet'
            destination=output/name;marker=output/(name+'.verified.json')
            if destination.exists() and marker.exists():
                saved=json.loads(marker.read_text())
                if saved['expected_rows']!=expected or file_hash(destination)!=saved['sha256']:
                    raise ValueError(f'Existing export integrity failed: {name}')
                sources.append(saved);print(f'Already verified {year} {term}: {expected:,} events',flush=True);continue
            ids=','.join(str(int(g['match_id'])) for g in subset)
            query=f"SELECT {','.join(EVENT_COLUMNS)} FROM wyscout_dev.wyscout.events WHERE match_id IN ({ids}) ORDER BY match_id,event_id"
            temporary=output/(name+'.partial')
            literal=str(temporary).replace("'","''")
            print(f'Exporting {year} {term}: {len(subset):,} matches; {expected:,} events',flush=True)
            con.execute(f"COPY ({query}) TO '{literal}' (FORMAT PARQUET,COMPRESSION ZSTD,ROW_GROUP_SIZE 20000)")
            actual=pq.ParquetFile(temporary).metadata.num_rows
            if actual!=expected:
                raise ValueError(f'Export row count mismatch for {name}: {actual} vs {expected}')
            temporary.replace(destination)
            saved=dict(file=name,year=year,term=term,matches=len(subset),expected_rows=expected,
                       sha256=file_hash(destination),query=query)
            marker.write_text(json.dumps(saved,indent=2)+'\n');sources.append(saved)
            print(f'Verified {name} ({destination.stat().st_size/2**20:.1f} MiB)',flush=True)
        (output/'export_complete.json').write_text(json.dumps(dict(sources=sources,total_matches=len(games),
            total_events=sum(s['expected_rows'] for s in sources),manifest_sha256=file_hash(path)),indent=2)+'\n')
        print('Export complete:',output,flush=True)
    except Exception as exc:
        # Connection diagnostics must not echo token-bearing URLs or configuration.
        raise RuntimeError(str(exc).replace(token,'[REDACTED]')) from None
    finally:
        if con is not None:con.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args()
    try:run(args.output)
    except Exception as exc:
        print(f'Export failed: {exc}',file=sys.stderr)
        sys.exit(1)
