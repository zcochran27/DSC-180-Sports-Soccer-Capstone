"""Audit Wyscout v3 source events. This is not a SPADL converter or VAEP model.

No database connection or credentials are required. No events are dropped.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PERIODS = {'1H': 1, '2H': 2, 'E1': 3, 'E2': 4}


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def timestamp_seconds(value):
    """Parse HH:MM:SS.fraction; preserve provider clock origin for later review."""
    if not isinstance(value, str):
        return None
    parts = value.split(':')
    if len(parts) != 3:
        return None
    h, m, s = map(number, parts)
    if h is None or m is None or s is None:
        return None
    if h < 0 or h != int(h) or not 0 <= m < 60 or m != int(m) or not 0 <= s < 60:
        return None
    return 3600 * h + 60 * m + s


def valid_location(x, y):
    x, y = number(x), number(y)
    return x is not None and y is not None and 0 <= x <= 100 and 0 <= y <= 100


def load_table(path):
    payload = json.loads(path.read_text())
    if payload.get('truncated'):
        raise ValueError('Truncated connector response is not a complete event export')
    rows = payload['rows']
    if payload.get('expected_rows', len(rows)) != len(rows):
        raise ValueError('Export row count does not match expected database count')
    return payload, [dict(zip(payload['columns'], row, strict=True)) for row in rows]


def audit_events(raw):
    """Create source-level flags and field mappings without claiming action semantics."""
    keys = Counter((r.get('match_id'), r.get('event_id')) for r in raw)
    seconds = Counter((r.get('match_id'), r.get('period'), r.get('minute'), r.get('second')) for r in raw)
    fine = Counter((r.get('match_id'), r.get('period'), r.get('match_timestamp')) for r in raw if timestamp_seconds(r.get('match_timestamp')) is not None)
    rows = []
    for original in raw:
        r = dict(original)
        minute, second = number(r.get('minute')), number(r.get('second'))
        clock_ok = minute is not None and second is not None and minute >= 0 and minute == int(minute) and 0 <= second < 60 and second == int(second)
        r['clock_raw_seconds'] = minute * 60 + second if clock_ok else None
        r['timestamp_raw_seconds'] = timestamp_seconds(r.get('match_timestamp'))
        r['period_order'] = PERIODS.get(r.get('period'))
        typ = r.get('type_primary')
        endpoint = 'pass' if typ == 'pass' else 'carry' if typ == 'carry' else None
        r['end_x_raw'] = r.get(endpoint + '_end_location_x') if endpoint else None
        r['end_y_raw'] = r.get(endpoint + '_end_location_y') if endpoint else None
        r['endpoint_source'] = endpoint
        # These are provider observations, not SPADL result IDs. A non-goal shot
        # cannot be classified as a goal, save, miss or block from this flag alone.
        r['provider_pass_accurate'] = r.get('pass_accurate') if typ == 'pass' else None
        r['provider_shot_is_goal'] = r.get('shot_is_goal') if typ == 'shot' else None
        flags = {
            'duplicate_key': keys[(r.get('match_id'), r.get('event_id'))] > 1,
            'missing_identity': any(r.get(c) is None for c in ('match_id','event_id','team_id','player_id','type_primary')),
            'unknown_period': r.get('period') not in PERIODS and r.get('period') != 'P',
            'shootout': r.get('period') == 'P',
            'invalid_clock': not clock_ok,
            'missing_or_invalid_timestamp': r['timestamp_raw_seconds'] is None,
            'missing_or_invalid_start': not valid_location(r.get('loc_x'),r.get('loc_y')),
            'missing_or_invalid_endpoint': endpoint is not None and not valid_location(r['end_x_raw'],r['end_y_raw']),
            'missing_pass_outcome': typ == 'pass' and not isinstance(r.get('pass_accurate'), bool),
            'missing_shot_goal_flag': typ == 'shot' and not isinstance(r.get('shot_is_goal'), bool),
            'second_level_tie': seconds[(r.get('match_id'),r.get('period'),r.get('minute'),r.get('second'))] > 1,
            'timestamp_tie': r['timestamp_raw_seconds'] is not None and fine[(r.get('match_id'),r.get('period'),r.get('match_timestamp'))] > 1,
        }
        for name, value in flags.items():
            r['flag_' + name] = value
        r['spadl_status'] = 'not_converted'
        rows.append(r)
    # Keep export order. Never build action histories from an unverified sort.
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (list,dict)) else v for k,v in r.items()})


def run(input_path, matches_path, output):
    metadata, raw = load_table(input_path)
    _, matches = load_table(matches_path)
    rows = audit_events(raw)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'events_review.csv', rows)
    flags = {k: sum(r[k] for r in rows) for k in rows[0] if k.startswith('flag_')} if rows else {}
    type_rows = []
    for typ in sorted({r.get('type_primary') or '<missing>' for r in rows}):
        subset = [r for r in rows if (r.get('type_primary') or '<missing>') == typ]
        type_rows.append({'type_primary':typ,'events':len(subset),'invalid_start':sum(r['flag_missing_or_invalid_start'] for r in subset),'invalid_endpoint':sum(r['flag_missing_or_invalid_endpoint'] for r in subset),'mapping_status':'requires_review'})
    write_csv(output / 'action_type_inventory.csv', type_rows)
    clocks = defaultdict(list)
    for r in rows:
        clocks[(r.get('match_id'),r.get('period'))].append(r)
    period_rows = []
    for (match_id,period), group in sorted(clocks.items()):
        vals = [r['clock_raw_seconds'] for r in group if r['clock_raw_seconds'] is not None]
        ts = [r['timestamp_raw_seconds'] for r in group if r['timestamp_raw_seconds'] is not None]
        diffs = [r['timestamp_raw_seconds']-r['clock_raw_seconds'] for r in group if r['timestamp_raw_seconds'] is not None and r['clock_raw_seconds'] is not None]
        period_rows.append({'match_id':match_id,'period':period,'events':len(group),'min_clock_s':min(vals) if vals else None,'max_clock_s':max(vals) if vals else None,'min_timestamp_s':min(ts) if ts else None,'max_timestamp_s':max(ts) if ts else None,'min_timestamp_minus_clock_s':min(diffs) if diffs else None,'max_timestamp_minus_clock_s':max(diffs) if diffs else None})
    write_csv(output / 'period_clocks.csv', period_rows)
    goal_checks=[]
    for m in matches:
        group=[r for r in rows if str(r.get('match_id'))==str(m['match_id'])]
        home=sum(r.get('team_id')==m['home_team_id'] and r.get('shot_is_goal') is True for r in group)
        away=sum(r.get('team_id')==m['away_team_id'] and r.get('shot_is_goal') is True for r in group)
        goal_checks.append({'match_id':m['match_id'],'home_shot_goals':home,'away_shot_goals':away,'recorded_home_score':m['home_score'],'recorded_away_score':m['away_score'],'simple_goal_count_agrees':home==m['home_score'] and away==m['away_score'],'note':'diagnostic only; own goals and shootouts require explicit reconciliation'})
    write_csv(output / 'goal_checks.csv',goal_checks)
    summary={'source':metadata.get('source'),'queried_on':metadata.get('queried_on'),'input_sha256':hashlib.sha256(input_path.read_bytes()).hexdigest(),'events':len(rows),'matches':len({r.get('match_id') for r in rows}),'flags':flags,'types':type_rows,'periods':period_rows,'goals':goal_checks,'ready_for_vaep':False,'blockers':['Validate subsecond timestamp clock origin and remaining ties','Verify coordinate direction and scale','Complete v3 event-to-action mapping including duels and own goals','Validate conversion and sequence boundaries before features/labels']}
    (output / 'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# VAEP source-event preprocessing audit','',f"Source: {summary['source']}; queried {summary['queried_on']}.",f"Stored rows audited: {len(rows)}; matches: {summary['matches']}.",'','## Quality flags (overlap; not exclusion counts)','']
    lines += [f'- {k.removeprefix("flag_")}: {v}' for k,v in flags.items()]
    lines += ['','## Status','','All source rows are retained. Review columns are not a model feature matrix.','No coordinate flips, event-to-action conversion, history generation, labels, training or VAEP scores have been performed.','The export count was checked against the database; this does not prove the original provider feed is complete.','','## Remaining decisions','']
    lines += ['- '+x for x in summary['blockers']]
    (output / 'AUDIT.md').write_text('\n'.join(lines)+'\n')
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'data/raw/sample_events.json')
    parser.add_argument('--matches',type=Path,default=ROOT/'data/raw/sample_matches.json')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/sample')
    args=parser.parse_args()
    result=run(args.input,args.matches,args.output)
    print(json.dumps({'events':result['events'],'matches':result['matches'],'output':str(args.output),'ready_for_vaep':False},indent=2))
