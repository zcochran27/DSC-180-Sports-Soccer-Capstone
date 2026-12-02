"""Common-cohort 3/4/5-action histories and 5/10/15-action labels.

The frozen pilot features.py is deliberately unchanged. Reuse its validation,
coordinate conventions and score reconstruction, then extend histories/labels.
"""
from collections import defaultdict

from vaep.features import (FEATURE_COLUMNS, STATE_COLUMNS, METADATA_COLUMNS,
                      build_dataset, _games, _goal_team, _state_features)

CONTEXTS = (3, 4, 5)
HORIZONS = (5, 10, 15)
MAX_FEATURES = tuple(FEATURE_COLUMNS) + tuple(f'a{lag}_{name}' for lag in (3, 4) for name in STATE_COLUMNS)
LABELS = tuple(f'label_{target}_h{h}' for h in HORIZONS for target in ('scores', 'concedes'))


def context_columns(context):
    if context not in CONTEXTS:
        raise ValueError('Context must be 3, 4 or 5 actions including current')
    return [c for c in MAX_FEATURES if not c.startswith('a') or int(c[1:c.index('_')]) < context]


def common_rows(actions, games):
    """Return rows with all five histories and a full fifteen-action future.

    Every window combination uses these identical action IDs. No positive-only
    tail retention, padding difference or variable exclusion can explain gains.
    """
    base = build_dataset(actions, games)
    metadata = _games(games)
    grouped = defaultdict(list)
    for a in actions:
        grouped[str(a['game_id'])].append(a)
    positions = {(gid,str(a['action_id'])): i for gid,seq in grouped.items() for i,a in enumerate(seq)}
    output=[]
    for original in base:
        gid,aid=str(original['game_id']),str(original['action_id'])
        seq=grouped[gid];i=positions[(gid,aid)];a=seq[i]
        history=seq[max(0,i-4):i+1]
        future=seq[i:i+15]
        if len(history)!=5 or len(future)!=15:
            continue
        contiguous=all(x['period_id']==a['period_id'] and x.get('segment_id')==a.get('segment_id')
                       and x.get('action_valid',True) and x.get('label_safe',True)
                       and not x.get('ordering_ambiguous',False) for x in history+future)
        if not contiguous:
            continue
        row={c:original[c] for c in FEATURE_COLUMNS+METADATA_COLUMNS}
        for lag in (3,4):
            row.update({f'a{lag}_{k}':v for k,v in _state_features(seq[i-lag],str(a['team_id']),a['time_seconds']).items()})
        game=metadata[gid];team=str(a['team_id'])
        opponent=game['away_team_id'] if team==game['home_team_id'] else game['home_team_id']
        for h in HORIZONS:
            goals={_goal_team(x,game) for x in future[:h]}
            row[f'label_scores_h{h}']=int(team in goals)
            row[f'label_concedes_h{h}']=int(opponent in goals)
        row['is_current_goal']=int(_goal_team(a,game) is not None)
        output.append(row)
    return output
