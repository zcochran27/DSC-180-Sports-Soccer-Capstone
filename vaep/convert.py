"""Explicit Wyscout v3 baseline action adapter (not certified SPADL).

All coordinates remain relative to the acting team's attacking direction, scaled
to 105 x 68 m. Point endpoints for instantaneous events are declared, not inferred
ball trajectories. No synthetic dribbles or next-event locations are introduced.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import groupby

from vaep.preprocess import number, timestamp_seconds, valid_location

PERIODS = {'1H': 1, '2H': 2, 'E1': 3, 'E2': 4}
OFFSETS = {1: 0, 2: 2700, 3: 5400, 4: 6300}
PASS_TYPES = {'pass': 'pass', 'throw_in': 'throw_in', 'corner': 'corner_pass',
              'goal_kick': 'goalkick', 'free_kick': 'freekick_pass'}
CONTEXT_TYPES = {'game_interruption', 'offside'}


def good_id(value):
    n = number(value)
    return n is not None and n > 0 and n == int(n)


def tags(event):
    value = event.get('type_secondary')
    return set(value) if isinstance(value, list) else set()


def event_clock(event):
    ts = timestamp_seconds(event.get('match_timestamp'))
    if ts is None:
        return None
    period = PERIODS.get(event.get('period'))
    if period is None:
        return None
    # Provider match_timestamp is cumulative with conventional period offsets.
    # Negative period-relative times are rejected, never silently corrected.
    return ts - OFFSETS[period]


def map_event(event):
    """Return (action fields or None, decision, reason).

    Known contextual omissions define a restricted baseline action vocabulary.
    Unsupported/invalid records are instead treated as sequence gaps.
    """
    typ, secondary = event.get('type_primary'), tags(event)
    if event.get('period') == 'P':
        return None, 'context', 'shootout_excluded'
    if typ in CONTEXT_TYPES:
        return None, 'context', 'non_action_context'
    if typ == 'shot_against' and 'save' not in secondary and not any(t.startswith('save_') for t in secondary):
        return None, 'context', 'goalkeeper_counterpart_without_save'
    if not all(good_id(event.get(c)) for c in ('match_id','event_id','team_id','player_id')):
        return None, 'gap', 'missing_or_zero_identity'
    period = PERIODS.get(event.get('period'))
    clock = event_clock(event)
    if period is None or clock is None or clock < 0:
        return None, 'gap', 'invalid_period_or_clock'
    if not valid_location(event.get('loc_x'), event.get('loc_y')):
        return None, 'gap', 'invalid_start_location'
    if typ == 'goal_kick' and float(event['loc_x']) > 50:
        return None, 'gap', 'suspicious_goal_kick_location'
    sx, sy = float(event['loc_x']) * 1.05, float(event['loc_y']) * .68
    ex, ey, endpoint = sx, sy, 'point_action'
    result, bodypart = 'unknown', 'unknown'

    # Goal attribution takes precedence over generic pass/touch handling.
    if 'own_goal' in secondary or 'own_goal' == typ:
        action_type, result = 'bad_touch', 'owngoal'
    elif event.get('shot_is_goal') is not None or typ in {'shot', 'penalty'}:
        if not isinstance(event.get('shot_is_goal'), bool):
            return None, 'gap', 'missing_shot_outcome'
        action_type = 'shot_penalty' if typ == 'penalty' else 'shot_freekick' if typ == 'free_kick' else 'shot'
        result = 'success' if event['shot_is_goal'] else 'fail'
        bodypart = {'right_foot':'foot','left_foot':'foot','head':'head','other':'other','head_or_other':'head/other'}.get(event.get('shot_body_part'),'unknown')
        # Goal-center endpoint is a representation convention, not a measured
        # shot destination; retain the source shot zone separately in the ledger.
        ex, ey, endpoint = 105.0, 34.0, 'shot_goal_center_convention'
    elif typ in PASS_TYPES:
        if not isinstance(event.get('pass_accurate'), bool):
            return None, 'gap', 'missing_pass_outcome'
        if not valid_location(event.get('pass_end_location_x'),event.get('pass_end_location_y')):
            return None, 'gap', 'invalid_pass_endpoint'
        action_type = PASS_TYPES[typ]
        if typ == 'pass' and 'cross' in secondary:
            action_type = 'cross'
        if typ == 'corner' and ('cross' in secondary or 'corner_cross' in secondary):
            action_type = 'corner_crossed'
        if typ == 'free_kick' and ('cross' in secondary or 'free_kick_cross' in secondary):
            action_type = 'freekick_crossed'
        result = 'success' if event['pass_accurate'] else 'fail'
        bodypart = 'head' if 'head_pass' in secondary else 'other' if 'hand_pass' in secondary or typ == 'throw_in' else 'unknown'
        ex, ey, endpoint = float(event['pass_end_location_x'])*1.05, float(event['pass_end_location_y'])*.68, 'provider_pass_endpoint'
    elif typ in {'touch','acceleration'} and ('carry' in secondary or typ == 'acceleration'):
        if not valid_location(event.get('carry_end_location_x'),event.get('carry_end_location_y')):
            return None, 'gap', 'invalid_carry_endpoint'
        action_type = 'dribble'
        result = 'fail' if 'loss' in secondary else 'unknown'
        ex, ey, endpoint = float(event['carry_end_location_x'])*1.05, float(event['carry_end_location_y'])*.68, 'provider_carry_endpoint'
    elif typ == 'duel':
        if 'aerial_duel' in secondary:
            action_type = 'aerial_duel'
        elif 'loose_ball_duel' in secondary:
            action_type = 'loose_ball_duel'
        elif 'offensive_duel' in secondary or event.get('ground_duel_duel_type') in {'offensive_duel','dribble'}:
            action_type = 'take_on' if 'dribble' in secondary or event.get('ground_duel_take_on') is True else 'offensive_duel'
        elif 'defensive_duel' in secondary:
            action_type = 'defensive_duel'
        else:
            return None, 'gap', 'unpaired_or_unsupported_defensive_duel'
        # Kept possession is not synonymous with winning a duel; keep the result
        # unknown unless a direct loss tag states an unsuccessful contribution.
        result = 'fail' if 'loss' in secondary else 'unknown'
        if 'carry' in secondary and valid_location(event.get('carry_end_location_x'),event.get('carry_end_location_y')):
            ex, ey, endpoint = float(event['carry_end_location_x'])*1.05,float(event['carry_end_location_y'])*.68,'provider_carry_endpoint'
    elif typ == 'interception':
        action_type, result = 'interception', 'unknown'
    elif typ == 'clearance':
        action_type = 'clearance'
    elif typ == 'touch':
        action_type, result = ('bad_touch','fail') if 'loss' in secondary else ('control','unknown')
    elif typ == 'infraction':
        action_type, result = 'foul', 'fail'
    elif typ == 'shot_against':
        action_type, result = 'keeper_save', 'success'
    elif typ == 'goalkeeper_exit':
        action_type = 'keeper_claim'
    else:
        return None, 'gap', 'unsupported_primary_type'
    action = {
        'game_id':str(event['match_id']), 'period_id':period,'time_seconds':clock,
        'team_id':str(event['team_id']), 'player_id':str(event['player_id']),
        'start_x':sx,'start_y':sy,'end_x':ex,'end_y':ey,
        'type_name':action_type,'result_name':result,'bodypart_name':bodypart,
        'source_event_id':str(event['event_id']), 'source_event_ids':[str(event['event_id'])],
        'endpoint_method':endpoint,
    }
    return action, 'mapped', 'explicit_v3_baseline_mapping'


def normalize_games(games):
    if isinstance(games, dict):
        games = list(games.values())
    result = {}
    for original in games:
        g = dict(original)
        game_id = str(g.get('game_id',g.get('match_id')))
        for name in ('home_team_id','away_team_id'):
            g[name] = str(g[name])
        result[game_id] = g
    return result


def convert_events(raw_events, games):
    """Convert a bounded export, retaining a full source-event decision ledger.

    Unresolved equal-clock action groups are removed and split segments. Same-
    possession unique indexes resolve ties only within that group. Unknown action
    records also split segments. Goal mismatches quarantine the entire match.
    """
    games = normalize_games(games)
    by_game = defaultdict(list)
    for event in raw_events:
        by_game[str(event.get('match_id'))].append(event)
    actions, ledger, game_reports = [], [], []
    for game_id, events in sorted(by_game.items()):
        ids = Counter(str(e.get('event_id')) for e in events)
        lookup = {str(e.get('event_id')):e for e in events}
        counterpart = {}
        # Union explicitly linked views of the same duel. Reciprocal or one-way
        # duel-specific references establish linkage without event-ID chronology.
        parent={str(e.get('event_id')):str(e.get('event_id')) for e in events if e.get('type_primary')=='duel'}
        def find(eid):
            while parent[eid]!=eid:
                parent[eid]=parent[parent[eid]];eid=parent[eid]
            return eid
        def union(a,b):
            a,b=find(a),find(b)
            if a!=b:parent[b]=a
        for e in events:
            if e.get('type_primary') != 'duel':
                continue
            for field in ('ground_duel_related_duel_id','aerial_duel_related_duel_id'):
                other = lookup.get(str(e.get(field)))
                if (other and other.get('type_primary')=='duel' and other.get('period')==e.get('period')
                    and str(other.get('event_id')) in parent):
                    union(str(e['event_id']),str(other['event_id']))
        # Loose-ball views have no dedicated pair field in the flattened schema.
        # Only merge exact-time, reflected-location, opponent views sharing their
        # following event reference. Other loose records stay independent and are
        # reported, rather than using a broad temporal-neighbour guess.
        loose=defaultdict(list)
        for e in events:
            if e.get('type_primary')=='duel' and 'loose_ball_duel' in tags(e):
                loose[(e.get('period'),e.get('match_timestamp'),e.get('related_event_id'))].append(e)
        for key,group in loose.items():
            if key[-1] is None:continue
            for i,e in enumerate(group):
                for other in group[i+1:]:
                    if (str(e.get('team_id'))!=str(other.get('team_id'))
                        and valid_location(e.get('loc_x'),e.get('loc_y'))
                        and valid_location(other.get('loc_x'),other.get('loc_y'))
                        and abs(float(e['loc_x'])+float(other['loc_x'])-100)<=1
                        and abs(float(e['loc_y'])+float(other['loc_y'])-100)<=1):
                        union(str(e['event_id']),str(other['event_id']))
        components=defaultdict(list)
        for eid in parent:components[find(eid)].append(eid)
        for component in components.values():
            if len(component)<2:continue
            def preference(eid):
                e=lookup[eid]
                return (not good_id(e.get('player_id')), 'offensive_duel' not in tags(e),
                        'recovery' not in tags(e),int(eid) if good_id(eid) else 0)
            representative=min(component,key=preference)
            for eid in component:
                if eid!=representative:counterpart[eid]=representative
        records = []
        for e in events:
            eid = str(e.get('event_id'))
            if eid in counterpart:
                action, decision, reason = None,'context','merged_duel_counterpart'
            elif ids[eid] > 1:
                action, decision, reason = None,'gap','duplicate_event_id'
            else:
                action, decision, reason = map_event(e)
            if action:
                action['source_event_ids'] += [other for other,source in counterpart.items() if source == eid]
            record = {'game_id':game_id,'source_event_id':eid,'source_type':e.get('type_primary'),
                      'decision':decision,'reason':reason,'period_id':PERIODS.get(e.get('period')),
                      'time_seconds':event_clock(e),'action_id':None,'segment_id':None,
                      'source_event_ids':action['source_event_ids'] if action else [],
                      'merged_into_source_event_id':counterpart.get(eid),
                      'goal_flag':e.get('shot_is_goal'),'source_tags':sorted(tags(e))}
            ledger.append(record)
            records.append((e,action,record))
        local=[]; segment=0
        # Context records do not add artificial order constraints.
        useful=[x for x in records if x[2]['decision'] != 'context']
        useful.sort(key=lambda x:(PERIODS.get(x[0].get('period'),99), event_clock(x[0]) if event_clock(x[0]) is not None else -1, str(x[0].get('event_id'))))
        previous_period=None
        for (period,clock), grouped in groupby(useful,key=lambda x:(PERIODS.get(x[0].get('period')),event_clock(x[0]))):
            group=list(grouped)
            if period != previous_period:
                segment+=1; previous_period=period
            mapped=[x for x in group if x[1] is not None]
            if len(mapped)>1:
                poss={x[0].get('possession_id') for x in mapped}
                indexes=[number(x[0].get('possession_event_index')) for x in mapped]
                resolved=len(poss)==1 and None not in poss and all(i is not None and i>=0 for i in indexes) and len(set(indexes))==len(indexes)
                if resolved:
                    group.sort(key=lambda x:number(x[0].get('possession_event_index')) if number(x[0].get('possession_event_index')) is not None else -1)
                else:
                    segment+=1
                    for _,a,r in mapped:
                        r['decision']='gap';r['reason']='unresolved_action_timestamp_tie'
                    segment+=1
                    continue
            for e,action,record in group:
                if action is None:
                    segment+=1
                    continue
                action.update(action_id=len(local),segment_id=segment,action_valid=True,label_safe=True,ordering_ambiguous=False)
                record.update(action_id=action['action_id'],segment_id=segment)
                local.append(action)
        g=games.get(game_id)
        reasons=[]
        if g is None:
            reasons.append('missing_match_metadata')
        else:
            expected={g['home_team_id']:int(g['home_score']),g['away_team_id']:int(g['away_score'])}
            observed=Counter()
            for a in local:
                if a['result_name']=='owngoal':
                    benef=g['away_team_id'] if a['team_id']==g['home_team_id'] else g['home_team_id']
                    observed[benef]+=1
                elif a['type_name'] in {'shot','shot_penalty','shot_freekick'} and a['result_name']=='success':
                    observed[a['team_id']]+=1
                if a['team_id'] not in expected:
                    reasons.append('action_team_not_in_match')
            if any(observed[t]!=v for t,v in expected.items()):
                reasons.append('converted_goals_disagree_with_match_score')
            if not all(any(a['period_id']==p for a in local) for p in (1,2)):
                reasons.append('missing_regulation_period')
        bad_goal=[r for _,a,r in records if (r['goal_flag'] is True or r['source_type']=='own_goal' or 'own_goal' in r['source_tags']) and r['decision'] not in {'mapped','context'}]
        if bad_goal:
            reasons.append('invalid_or_ambiguous_goal_event')
        accepted=not reasons
        for _,_,record in records:
            record['match_accepted']=accepted
        if accepted:
            actions.extend(local)
        game_reports.append({'game_id':game_id,'accepted':accepted,'reasons':sorted(set(reasons)),
                             'raw_events':len(events),'converted_actions':len(local),
                             'model_actions':len(local) if accepted else 0,'segments':len({a['segment_id'] for a in local})})
    report={'adapter':'wyscout-v3-restricted-baseline-v1','certified_spadl':False,
            'games':game_reports,'source_events':len(raw_events),'model_actions':len(actions),
            'accepted_matches':sum(g['accepted'] for g in game_reports),
            'decisions':dict(Counter(r['reason'] for r in ledger)),
            'limitations':['Custom v3 action vocabulary includes aerial and loose-ball duels with unknown result',
                           'No inferred actions or next-event endpoints',
                           'Point endpoints represent instantaneous events, not measured ball trajectories',
                           'Linked ground duels emit offensive representative; linked aerial duels prefer recovery view then smallest source ID',
                           'Loose-ball duplicate grouping is deliberately conservative; unmatched views can remain separate',
                           'Duel result unknown is not equivalent to a loss or possession win',
                           'Histories and labels must not cross segment boundaries',
                           'Goal-center shot endpoints are a fixed representation convention']}
    return {'actions':actions,'ledger':ledger,'report':report}
