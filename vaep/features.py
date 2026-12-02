"""VAEP state features, censored labels, and chronological whole-match splits.

Interface
---------
``build_dataset(actions, games) -> list[dict]`` accepts validated action dictionaries
with game_id, action_id, period_id (1..4), time_seconds (within the period), team_id,
player_id, start_x/start_y/end_x/end_y, type_name, result_name, bodypart_name.
Optional action_valid/label_safe/ordering_ambiguous flags and segment_id delimit
usable conversion segments. Invalid rows can retain unknown coordinates so that
known goals still reconstruct the score; those rows cannot train either target.
Coordinates are meters on a 105 x 68 pitch, oriented so EACH action's own team
attacks toward increasing x. This differs from home-team-oriented SPADL coordinates;
adapt those before calling. Input order within each game must already be validated.
Ties preserve that supplied order. No sorting by event/action ID is inferred here.

Game dictionaries require game_id (or match_id), date (or date_utc), home_team_id,
away_team_id. Final scores may be present but are never used as features. Games
must begin at 0-0: incomplete feeds or nonzero starting scores must be rejected by
the converter. Successful shot / shot_penalty / shot_freekick actions are goals;
result_name='goal' is also accepted, and 'owngoal' credits the opposing team.

Rows contain FEATURE_COLUMNS (numeric model inputs), METADATA_COLUMNS (join keys),
and TARGET_COLUMNS. Select only FEATURE_COLUMNS when modelling. Three action
states (current, previous, second previous) are oriented to the CURRENT actor's
team; missing histories are zero-padded with a presence mask and never cross a
period OR conversion segment. The reconstructed score is AFTER the current action. Thus an actual goal
is observable in current result features, as in standard post-action VAEP states.

Labels inspect the current action plus up to nine subsequent converted actions,
never crossing a match, period, or conversion segment. This explicit bounded variant differs
from implementations which allow labels across halftime. Incomplete period tails
have a valid positive label if observed, but an unobserved negative is None and its
target-specific mask is zero. Do not train on a target without its mask.

``split_games(games) -> dict[str, str]`` assigns complete calendar-date groups to
train/validation/test in approximate 60/20/20 proportions. It requires at least
three distinct dates and nonempty partitions; no outcomes enter split selection.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
import math

FIELD_LENGTH = 105.0
FIELD_WIDTH = 68.0
LABEL_HORIZON = 10
ACTION_TYPES = (
    'pass', 'cross', 'throw_in', 'freekick_crossed', 'freekick_short', 'freekick_pass',
    'corner_crossed', 'corner_short', 'corner_pass', 'take_on', 'foul', 'tackle',
    'interception', 'shot', 'shot_penalty', 'shot_freekick', 'keeper_save',
    'keeper_claim', 'keeper_punch', 'keeper_pick_up', 'clearance', 'bad_touch',
    'non_action', 'dribble', 'goalkick', 'aerial_duel', 'loose_ball_duel',
    'touch', 'keeper_exit', 'goalkeeper_exit', 'control', 'duel_aerial',
    'duel_loose_ball', 'offensive_duel', 'defensive_duel', 'unknown',
)
RESULTS = ('fail', 'success', 'offside', 'owngoal', 'yellow_card', 'red_card', 'goal', 'unknown')
BODY_PARTS = ('foot', 'head', 'other', 'head/other', 'foot_left', 'foot_right', 'unknown')
SHOT_TYPES = frozenset(('shot', 'shot_penalty', 'shot_freekick'))
STATE_NUMERIC = (
    'present', 'same_team', 'time_since_action', 'start_x', 'start_y', 'end_x',
    'end_y', 'dx', 'dy', 'length', 'start_distance_goal', 'end_distance_goal',
    'start_angle_goal', 'end_angle_goal',
)
STATE_COLUMNS = STATE_NUMERIC + tuple('type_' + s for s in ACTION_TYPES) + tuple('result_' + s for s in RESULTS) + tuple('bodypart_' + s for s in BODY_PARTS)
FEATURE_COLUMNS = ('period_id', 'period_time_seconds', 'goals_for', 'goals_against', 'goal_difference') + tuple(f'a{lag}_{name}' for lag in range(3) for name in STATE_COLUMNS)
METADATA_COLUMNS = ('game_id', 'action_id', 'team_id', 'player_id', 'date_utc', 'segment_id', 'action_valid', 'label_safe', 'ordering_ambiguous')
TARGET_COLUMNS = ('label_scores', 'label_concedes', 'mask_scores', 'mask_concedes', 'label_window_actions')


def _finite(value, field):
    if isinstance(value, bool):
        raise ValueError(f'{field} must be numeric, not bool')
    try:
        x = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{field} must be finite numeric') from exc
    if not math.isfinite(x):
        raise ValueError(f'{field} must be finite numeric')
    return x


def _id(value, field):
    if value is None or str(value) == '':
        raise ValueError(f'Missing {field}')
    return str(value)


def _game_date(game):
    value = game.get('date_utc', game.get('date'))
    if value is None:
        raise ValueError('Game requires date/date_utc')
    if isinstance(value, datetime):
        # The input database uses UTC; callers must normalize other zones first.
        return value.isoformat(sep=' ')
    if isinstance(value, date):
        return value.isoformat()
    text = str(value)
    try:
        datetime.fromisoformat(text.replace('Z', '+00:00'))
    except ValueError as exc:
        raise ValueError(f'Invalid game date {value!r}') from exc
    return text


def _games(games):
    out = {}
    for game in games:
        gid = _id(game.get('game_id', game.get('match_id')), 'game_id')
        if gid in out:
            raise ValueError(f'Duplicate game metadata {gid}')
        home, away = _id(game.get('home_team_id'), 'home_team_id'), _id(game.get('away_team_id'), 'away_team_id')
        if home == away:
            raise ValueError('Home and away teams must differ')
        out[gid] = dict(game_id=gid, home_team_id=home, away_team_id=away, date_utc=_game_date(game))
    return out


def split_games(games):
    """Assign whole date groups chronologically; IDs never straddle partitions."""
    metadata = _games(games)
    by_date = defaultdict(list)
    for gid, game in metadata.items():
        by_date[game['date_utc'][:10]].append(gid)
    dates = sorted(by_date)
    if len(dates) < 3:
        raise ValueError('Chronological train/validation/test needs at least three distinct match dates')
    cumulative = []
    total = len(metadata)
    n = 0
    for d in dates:
        n += len(by_date[d])
        cumulative.append(n)
    # Select cuts jointly, minimizing count deviations while keeping partitions
    # nonempty. Date groups are never divided even when this changes proportions.
    first, second = min(((i, j) for i in range(1, len(dates)-1) for j in range(i+1, len(dates))), key=lambda cut: (abs(cumulative[cut[0]-1]-0.6*total)+abs(cumulative[cut[1]-1]-0.8*total), cut))
    result = {}
    for i, d in enumerate(dates):
        name = 'train' if i < first else 'validation' if i < second else 'test'
        result.update({gid: name for gid in by_date[d]})
    return result


def _goal_team(action, game):
    result = action['result_name']
    if result == 'owngoal':
        return game['away_team_id'] if action['team_id'] == game['home_team_id'] else game['home_team_id']
    if result == 'goal' or (result == 'success' and action['type_name'] in SHOT_TYPES):
        return action['team_id']
    return None


def _goal_geometry(x, y):
    dx, dy = FIELD_LENGTH-x, FIELD_WIDTH/2-y
    return math.hypot(dx, dy), math.atan2(abs(7.32*dx), dx*dx+dy*dy-3.66*3.66)


def _state_features(action, actor, now):
    if action is None or not action.get('action_valid', True):
        return dict.fromkeys(STATE_COLUMNS, 0)
    same = action['team_id'] == actor
    sx, sy, ex, ey = (action[c] for c in ('start_x','start_y','end_x','end_y'))
    if not same:
        sx, sy, ex, ey = FIELD_LENGTH-sx, FIELD_WIDTH-sy, FIELD_LENGTH-ex, FIELD_WIDTH-ey
    sd, sa = _goal_geometry(sx, sy)
    ed, ea = _goal_geometry(ex, ey)
    values = dict(present=1, same_team=int(same), time_since_action=now-action['time_seconds'], start_x=sx, start_y=sy, end_x=ex, end_y=ey, dx=ex-sx, dy=ey-sy, length=math.hypot(ex-sx, ey-sy), start_distance_goal=sd, end_distance_goal=ed, start_angle_goal=sa, end_angle_goal=ea)
    for name, key, vocab in (('type','type_name',ACTION_TYPES), ('result','result_name',RESULTS), ('bodypart','bodypart_name',BODY_PARTS)):
        value = action.get(key)
        value = value if value in vocab else 'unknown'
        values.update({name+'_'+category:int(category==value) for category in vocab})
    return values


def build_dataset(actions, games):
    """Validate normalized actions and return whitelisted numeric features/labels.

    Raises on duplicates, time reversals, invalid geometry or unknown teams. Empty
    input yields no rows. Goal reconciliation against final scores belongs to the
    upstream conversion audit and is intentionally separate from feature creation.
    """
    metadata = _games(games)
    grouped = defaultdict(list)
    keys = set()
    for raw in actions:
        action = dict(raw)
        gid = _id(action.get('game_id'), 'game_id')
        aid = _id(action.get('action_id'), 'action_id')
        if gid not in metadata:
            raise ValueError(f'Missing metadata for game {gid}')
        if (gid, aid) in keys:
            raise ValueError(f'Duplicate action key {(gid, aid)}')
        keys.add((gid, aid))
        team = _id(action.get('team_id'), 'team_id')
        if team not in (metadata[gid]['home_team_id'], metadata[gid]['away_team_id']):
            raise ValueError(f'Action team is not a participant in {gid}')
        period = _finite(action.get('period_id'), 'period_id')
        if period not in (1,2,3,4):
            raise ValueError('period_id must be 1..4; shootouts unsupported')
        t = _finite(action.get('time_seconds'), 'time_seconds')
        if t < 0:
            raise ValueError('time_seconds must be nonnegative and period-relative')
        action['action_valid'] = bool(action.get('action_valid', True))
        action['label_safe'] = bool(action.get('label_safe', True))
        action['ordering_ambiguous'] = bool(action.get('ordering_ambiguous', False))
        action['segment_id'] = action.get('segment_id', 'default')
        for column, maximum in (('start_x',FIELD_LENGTH),('end_x',FIELD_LENGTH),('start_y',FIELD_WIDTH),('end_y',FIELD_WIDTH)):
            if action['action_valid']:
                action[column] = _finite(action.get(column), column)
                if not 0 <= action[column] <= maximum:
                    raise ValueError(f'Out-of-range {column}')
        action.update(game_id=gid, action_id=aid, team_id=team, player_id=_id(action.get('player_id'),'player_id'), period_id=int(period), time_seconds=t)
        for name in ('type_name','result_name','bodypart_name'):
            if not action.get(name):
                raise ValueError(f'Missing {name}; use explicit unknown if reviewed')
        if grouped[gid]:
            prev = grouped[gid][-1]
            if (action['period_id'], t) < (prev['period_id'], prev['time_seconds']):
                raise ValueError(f'Actions out of chronological order in {gid}')
        grouped[gid].append(action)

    out = []
    for gid in sorted(grouped, key=lambda x:(metadata[x]['date_utc'],x)):
        game = metadata[gid]
        score = {game['home_team_id']:0, game['away_team_id']:0}
        all_actions = grouped[gid]
        for i, action in enumerate(all_actions):
            goal = _goal_team(action, game)
            if goal:
                score[goal] += 1
            team = action['team_id']
            opponent = game['away_team_id'] if team == game['home_team_id'] else game['home_team_id']
            row = {c: action[c] for c in ('game_id','action_id','team_id','player_id')}
            row['date_utc'] = game['date_utc']
            row.update({c:action[c] for c in ('segment_id','action_valid','label_safe','ordering_ambiguous')})
            row.update(period_id=action['period_id'], period_time_seconds=action['time_seconds'], goals_for=score[team], goals_against=score[opponent], goal_difference=score[team]-score[opponent])
            for lag in range(3):
                history = all_actions[i-lag:i+1] if i >= lag else []
                contiguous = history and all(a['period_id'] == action['period_id'] and a['segment_id'] == action['segment_id'] for a in history)
                prev = history[0] if contiguous else None
                row.update({f'a{lag}_{k}':v for k,v in _state_features(prev,team,action['time_seconds']).items()})
            window = []
            for future in all_actions[i:i+LABEL_HORIZON]:
                if future['period_id'] != action['period_id'] or future['segment_id'] != action['segment_id'] or not future['label_safe']:
                    break
                window.append(future)
            scoring_teams = {_goal_team(a,game) for a in window}
            for name, target in (('scores',team),('concedes',opponent)):
                positive = target in scoring_teams
                usable = action['action_valid'] and action['label_safe'] and not action['ordering_ambiguous']
                observed = usable and (positive or len(window) == LABEL_HORIZON)
                row['label_'+name] = int(positive) if observed else None
                row['mask_'+name] = int(observed)
            row['label_window_actions'] = len(window)
            if set(row) != set(FEATURE_COLUMNS + METADATA_COLUMNS + TARGET_COLUMNS):
                raise AssertionError('Unexpected model dataset schema')
            out.append(row)
    return out
