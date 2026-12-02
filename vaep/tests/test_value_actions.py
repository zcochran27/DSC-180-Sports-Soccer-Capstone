import unittest

from vaep.value_actions import price_actions


class ValueTests(unittest.TestCase):
    def a(self,i,**kw):
        a=dict(game_id='g',action_id=str(i),period_id=1,segment_id=1,time_seconds=i,
               team_id='H',player_id='p',type_name='pass',result_name='success',action_valid=True)
        a.update(kw);return a

    def p(self,i,s,c):return dict(game_id='g',action_id=str(i),p_scores=s,p_concedes=c)

    def test_same_team_difference_and_identity(self):
        rows=price_actions([self.a(0),self.a(1)],[self.p(0,.1,.03),self.p(1,.2,.01)])
        self.assertEqual(rows[0]['status'],'sequence_boundary')
        self.assertAlmostEqual(rows[1]['offensive_value'],.1)
        self.assertAlmostEqual(rows[1]['defensive_value'],.02)
        self.assertAlmostEqual(rows[1]['vaep_value'],.12)

    def test_team_switch_swaps_both_previous_probabilities(self):
        r=price_actions([self.a(0),self.a(1,team_id='A')],[self.p(0,.3,.01),self.p(1,.08,.1)])[1]
        self.assertAlmostEqual(r['offensive_value'],.07)
        self.assertAlmostEqual(r['defensive_value'],.2)

    def test_never_bridge_filtered_predecessor_or_period_or_segment(self):
        r=price_actions([self.a(0),self.a(1),self.a(2)],[self.p(0,.1,.1),self.p(2,.2,.1)])
        self.assertEqual(r[1]['status'],'missing_predecessor_prediction')
        for field,value in [('period_id',2),('segment_id',2)]:
            r=price_actions([self.a(0),self.a(1,**{field:value})],[self.p(0,.1,.1),self.p(1,.2,.1)])
            self.assertEqual(r[1]['status'],'sequence_boundary')

    def test_goal_and_own_goal_reset(self):
        for kw in [dict(type_name='shot'),dict(result_name='owngoal')]:
            r=price_actions([self.a(0,**kw),self.a(1)],[self.p(0,.9,.01),self.p(1,.02,.01)])[1]
            self.assertEqual(r['reset_reason'],'previous_goal')
            self.assertAlmostEqual(r['vaep_value'],.01)

    def test_gap_and_reference_restart_sensitivity(self):
        actions=[self.a(0),self.a(1,time_seconds=15,type_name='shot_penalty')]
        predictions=[self.p(0,.1,.1),self.p(1,.9,.01)]
        r=price_actions(actions,predictions)[1]
        self.assertAlmostEqual(r['p_scores_before'],.792453)
        r2=price_actions(actions,predictions,'no_fixed_priors')[1]
        self.assertEqual(r2['p_scores_before'],0)

    def test_duel_representative_is_not_individual_credit(self):
        r=price_actions([self.a(0),self.a(1,type_name='aerial_duel')],[self.p(0,.1,.1),self.p(1,.2,.1)])[1]
        self.assertFalse(r['individual_credit_eligible'])

    def test_duplicates_invalid_probs_and_time_reversal_fail(self):
        for actions,p in [([self.a(0)],[self.p(0,1.1,0)]),
                          ([self.a(0)],[self.p(0,.1,0),self.p(0,.1,0)]),
                          ([self.a(1),self.a(0)],[])]:
            with self.assertRaises(ValueError):price_actions(actions,p)


if __name__=='__main__':unittest.main()
