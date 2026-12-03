import unittest

from vaep.convert import convert_events, map_event


def event(eid='1',typ='pass',period='1H',timestamp='00:00:01.100',**kw):
    e=dict(match_id='9',event_id=eid,period=period,minute=0,second=1,
           match_timestamp=timestamp,team_id='11',player_id='21',
           loc_x=50,loc_y=50,type_primary=typ,type_secondary=[],
           pass_accurate=True,pass_end_location_x=60,pass_end_location_y=40)
    e.update(kw)
    return e


class ConverterTests(unittest.TestCase):
    def games(self,home=0,away=0):
        return [dict(match_id='9',home_team_id='11',away_team_id='12',home_score=home,away_score=away)]

    def secondhalf(self):
        return event('99',period='2H',timestamp='00:45:02.100')

    def test_penalty_goal_is_preserved(self):
        a,decision,_=map_event(event(typ='penalty',shot_is_goal=True,shot_body_part='right_foot'))
        self.assertEqual((a['type_name'],a['result_name']),('shot_penalty','success'))
        self.assertEqual(decision,'mapped')

    def test_restart_endpoint_and_outcome(self):
        a,_,_=map_event(event(typ='corner',pass_accurate=False))
        self.assertEqual(a['end_x'],63)
        self.assertEqual(a['result_name'],'fail')
        self.assertEqual(a['type_name'],'corner_pass')
        b,_,_=map_event(event(typ='free_kick',type_secondary=['free_kick_cross']))
        self.assertEqual(b['type_name'],'freekick_crossed')

    def test_zero_actor_is_gap(self):
        a,decision,_=map_event(event(player_id='0'))
        self.assertIsNone(a);self.assertEqual(decision,'gap')

    def test_carry_secondary_on_touch(self):
        a,_,_=map_event(event(typ='touch',type_secondary=['carry'],carry_end_location_x=70,carry_end_location_y=60))
        self.assertEqual(a['type_name'],'dribble')
        self.assertEqual(a['result_name'],'unknown')

    def test_reciprocal_duel_emits_once(self):
        a=event('1',typ='duel',type_secondary=['offensive_duel','ground_duel'],ground_duel_related_duel_id='2')
        b=event('2',typ='duel',type_secondary=['defensive_duel','ground_duel'],ground_duel_related_duel_id='1',team_id='12')
        out=convert_events([a,b,self.secondhalf()],self.games())
        self.assertEqual(len(out['actions']),2)
        self.assertEqual(out['actions'][0]['source_event_ids'],['1','2'])

    def test_unresolved_tie_splits_not_arbitrary_sort(self):
        out=convert_events([event('1'),event('2'),self.secondhalf()],self.games())
        self.assertEqual(out['actions'],[])
        self.assertEqual(out['report']['decisions']['unresolved_action_timestamp_tie'],2)

    def test_possession_index_resolves_tie(self):
        out=convert_events([event('2',possession_id='50',possession_event_index=1),event('1',possession_id='50',possession_event_index=0),self.secondhalf()],self.games())
        self.assertEqual([a['source_event_id'] for a in out['actions']],['1','2','99'])

    def test_score_mismatch_quarantines_match(self):
        out=convert_events([event(),self.secondhalf()],self.games(home=1))
        self.assertEqual(out['actions'],[])
        self.assertIn('converted_goals_disagree_with_match_score',out['report']['games'][0]['reasons'])

    def test_own_goal_credits_other_team(self):
        goal=event(type_secondary=['own_goal'])
        out=convert_events([goal,self.secondhalf()],self.games(away=1))
        self.assertEqual(len(out['actions']),2)
        self.assertEqual(out['actions'][0]['result_name'],'owngoal')

    def test_clock_and_no_side_flip(self):
        a,_,_=map_event(self.secondhalf())
        self.assertAlmostEqual(a['time_seconds'],2.1)
        self.assertEqual(a['start_x'],52.5)

    def test_primary_own_goal_credits_opponent(self):
        out=convert_events([event(typ='own_goal'),self.secondhalf()],self.games(away=1))
        self.assertEqual(out['actions'][0]['result_name'],'owngoal')

    def test_linked_aerial_component_emits_once(self):
        a=event('1',typ='duel',type_secondary=['aerial_duel'],aerial_duel_related_duel_id='2')
        b=event('2',typ='duel',team_id='12',type_secondary=['aerial_duel','recovery'],aerial_duel_related_duel_id='1')
        out=convert_events([a,b,self.secondhalf()],self.games())
        self.assertEqual(len(out['actions']),2)
        self.assertEqual(out['actions'][0]['source_event_id'],'2')
        self.assertEqual(out['actions'][0]['result_name'],'unknown')

    def test_loose_ball_exact_mirror_pair_emits_once(self):
        a=event('1',typ='duel',type_secondary=['loose_ball_duel'],related_event_id='5',loc_x=40,loc_y=30)
        b=event('2',typ='duel',team_id='12',type_secondary=['loose_ball_duel'],related_event_id='5',loc_x=60,loc_y=70)
        out=convert_events([a,b,self.secondhalf()],self.games())
        self.assertEqual(len(out['actions']),2)
        self.assertEqual(out['actions'][0]['type_name'],'loose_ball_duel')

    def test_unknown_interception_outcome_not_invented(self):
        a,_,_=map_event(event(typ='interception'))
        self.assertEqual(a['result_name'],'unknown')

    def test_far_half_goal_kick_is_semantic_gap(self):
        a,decision,reason=map_event(event(typ='goal_kick',loc_x=100))
        self.assertIsNone(a)
        self.assertEqual((decision,reason),('gap','suspicious_goal_kick_location'))

    def test_invalid_primary_own_goal_quarantines_match(self):
        out=convert_events([event(typ='own_goal',player_id='0'),self.secondhalf()],self.games())
        self.assertFalse(out['report']['games'][0]['accepted'])
        self.assertIn('invalid_or_ambiguous_goal_event',out['report']['games'][0]['reasons'])


if __name__=='__main__': unittest.main()
