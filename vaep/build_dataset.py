"""Build a versioned native-Wyscout-v3 VAEP baseline dataset; never trains models."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

from vaep.convert import convert_events
from vaep.features import FEATURE_COLUMNS, METADATA_COLUMNS, TARGET_COLUMNS, build_dataset, split_games
from vaep.preprocess import load_table

ROOT = Path(__file__).resolve().parent


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def write_rows(path, rows, columns):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(row.get(k)) if isinstance(row.get(k), (list,dict)) else row.get(k) for k in columns})


def run(raw_dir, output):
    _, games = load_table(raw_dir / 'matches.json')
    if not games:
        raise ValueError('Empty match manifest')
    raw = []
    provenance = []
    for game in games:
        path = raw_dir / ('events_' + str(game['match_id']) + '.json')
        metadata, events = load_table(path)
        if len(events) != int(game['expected_rows']):
            raise ValueError(f'Manifest/event count mismatch for {game["match_id"]}')
        if any(str(e['match_id']) != str(game['match_id']) for e in events):
            raise ValueError('Mixed match IDs in event file')
        if len({str(e['event_id']) for e in events}) != len(events):
            raise ValueError('Duplicate source event IDs')
        raw.extend(events)
        provenance.append({'file':path.name,'rows':len(events),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'queried_on':metadata.get('queried_on')})
    # Fix time split before conversion exclusions; outcomes never choose boundaries.
    splits = split_games(games)
    converted = convert_events(raw, games)
    actions = converted['actions']
    rows = build_dataset(actions, games)
    for row in rows:
        row['split'] = splits[str(row['game_id'])]
    model_rows = [r for r in rows if r['mask_scores'] and r['mask_concedes'] and r['label_window_actions'] == 10]
    for r in model_rows:
        if any(not isinstance(r[c], (int,float)) or not math.isfinite(r[c]) for c in FEATURE_COLUMNS):
            raise ValueError('Non-finite/non-numeric feature')
    output.mkdir(parents=True, exist_ok=True)
    dump(output/'conversion_report.json', converted['report'])
    with (output/'actions.jsonl').open('w') as f:
        for a in actions:
            f.write(json.dumps(a)+'\n')
    with gzip.open(output/'conversion_ledger.jsonl.gz','wt') as f:
        for item in converted['ledger']:
            f.write(json.dumps(item)+'\n')
    write_rows(output/'review_metadata.csv.gz', rows, ('split',)+METADATA_COLUMNS+TARGET_COLUMNS)
    split_stats = {}
    for split in ('train','validation','test'):
        subset = [r for r in model_rows if r['split']==split]
        write_rows(output/f'X_{split}.csv.gz',subset,FEATURE_COLUMNS)
        write_rows(output/f'y_{split}.csv.gz',subset,('label_scores','label_concedes'))
        write_rows(output/f'keys_{split}.csv.gz',subset,METADATA_COLUMNS)
        split_stats[split] = {
            'model_rows':len(subset),'model_matches':len({r['game_id'] for r in subset}),
            'manifest_matches':sum(s==split for s in splits.values()),
            'score_positives':sum(r['label_scores'] for r in subset),
            'concede_positives':sum(r['label_concedes'] for r in subset),
            'first_date':min((r['date_utc'] for r in subset),default=None),
            'last_date':max((r['date_utc'] for r in subset),default=None),
        }
    readiness = all(s['model_rows']>0 and 0<s['score_positives']<s['model_rows'] and 0<s['concede_positives']<s['model_rows'] for s in split_stats.values())
    dump(output/'feature_schema.json',{
        'version':'native-v3-vaep-baseline-v1','features':FEATURE_COLUMNS,'targets':['label_scores','label_concedes'],
        'feature_count':len(FEATURE_COLUMNS),'reference_pitch_metres':[105,68],
        'coordinate_convention':'per action actor attacks +x; opponent lag states rotated into current actor frame',
        'history':'current + two previous actions within same game/period/conversion segment',
        'labels':'current plus next nine converted actions within same game/period/segment',
        'export_filter':'both label masks true AND label_window_actions == 10; target-dependent positive tails excluded',
        'score_state':'after current action; rebuilt from converted goal events',
        'metadata_is_not_features':METADATA_COLUMNS,
        'excluded_inputs':['final scores','future possession outcomes','shot_xg','post_shot_xg','player season totals','identity IDs','conversion flags'],
    })
    dump(output/'split_manifest.json',{'policy':'approximate60/20/20 whole UTC calendar dates; fixed before conversion filters','matches':[{**g,'split':splits[str(g['match_id'])]} for g in games]})
    summary={
        'scope':'Men NCAA D1 Fall 2025; 40-match deterministic weekly pilot, not whole-season model evidence',
        'raw_events':len(raw),'manifest_matches':len(games),'converted_actions':len(actions),
        'review_rows':len(rows),'model_rows':len(model_rows),'feature_count':len(FEATURE_COLUMNS),
        'splits':split_stats,'mechanically_ready_for_baseline_model':readiness,
        'representation':'custom native-v3 action stream, not certified SPADL',
        'sources':provenance,'manifest_sha256':hashlib.sha256((raw_dir/'matches.json').read_bytes()).hexdigest(),
        'action_type_counts':dict(Counter(a['type_name'] for a in actions)),
        'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'convert.py',ROOT/'features.py',ROOT/'build_dataset.py')},
        'limits':['pilot size is for baseline development, not final performance claims','conversion conventions require sensitivity checks','unidentified actors excluded from player rankings','only full ten-action windows enter exports'],
    }
    dump(output/'dataset_summary.json',summary)
    lines=['# Modelling dataset readiness','',f"Mechanically ready for a baseline model: **{readiness}**",'',f"Source events: {len(raw):,}; converted actions: {len(actions):,}; full-window modelling rows: {len(model_rows):,}; numeric features: {len(FEATURE_COLUMNS)}.",'','Custom native-v3 action representation; not certified SPADL. No model has been trained.','','| Split | Rows | Matches | Score positives | Concede positives |','|---|---:|---:|---:|---:|']
    for split,s in split_stats.items():
        lines.append(f"| {split} | {s['model_rows']} | {s['model_matches']} | {s['score_positives']} | {s['concede_positives']} |")
    lines += ['','## Model handoff','','Read aligned `X_train.csv.gz` and `y_train.csv.gz` for fitting. Select the exact feature list in `feature_schema.json`. Fit any further imputation/scaling or feature selection on training data only. Use validation for tuning and calibration; reserve test for a single final assessment. `keys_*.csv.gz` joins predictions to actions; it is not model input.','','Start with separate scoring/conceding probability models and training-prevalence references. Report log loss, Brier score, precision-recall metrics, and calibration, with match-level uncertainty. Class counts in this pilot are small; expand data before drawing recruitment conclusions.','','## Exclusions','','Review conversion_report.json and the complete source-event ledger. No censored partial windows are included in X/y, even if a positive outcome was observed. This avoids target-dependent selection of short tails. Match splits are fixed before conversion-based exclusions.','','## Remaining review','','The dataset is ready for an explicitly documented project baseline. Recheck custom duel attribution, point endpoints, unknown outcomes, dropped actions, and timing conventions before claiming equivalence to published SPADL/VAEP results.']
    (output/'READINESS.md').write_text('\n'.join(lines)+'\n')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir',type=Path,default=ROOT/'data/raw/men2025_pilot')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/men2025_pilot')
    args=parser.parse_args()
    result=run(args.raw_dir,args.output)
    print(json.dumps({k:result[k] for k in ('raw_events','converted_actions','model_rows','feature_count','mechanically_ready_for_baseline_model','splits')},indent=2))
