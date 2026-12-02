import unittest

from vaep.window_features import common_rows, context_columns


class WindowTests(unittest.TestCase):
    def game(self):return dict(game_id='g',date='2022-09-01',home_team_id='H',away_team_id='A')
    def actions(self,n=30):
        return [dict(game_id='g',action_id=str(i),team_id='H',player_id='p',period_id=1,
                     time_seconds=float(i),segment_id=1,start_x=10.,start_y=20.,end_x=30.,end_y=25.,
                     type_name='pass',result_name='success',bodypart_name='foot') for i in range(n)]

    def test_full_history_and_maximum_horizon_common_cohort(self):
        rows=common_rows(self.actions(),[self.game()])
        self.assertEqual([r['action_id'] for r in rows],[str(i) for i in range(4,16)])
        self.assertTrue(all(r['a4_present']==1 for r in rows))

    def test_three_nested_horizons_include_current(self):
        a=self.actions();a[10]['type_name']='shot'
        rows={r['action_id']:r for r in common_rows(a,[self.game()])}
        self.assertEqual([rows['4'][f'label_scores_h{h}'] for h in (5,10,15)],[0,1,1])
        self.assertEqual([rows['10'][f'label_scores_h{h}'] for h in (5,10,15)],[1,1,1])

    def test_no_history_or_label_bridge_across_segment(self):
        a=self.actions(50)
        for x in a[20:]:x['segment_id']=2
        ids={int(r['action_id']) for r in common_rows(a,[self.game()])}
        self.assertTrue(all(i<=5 or i>=24 for i in ids))

    def test_context_schema_contains_no_extra_lags_or_labels(self):
        for n in (3,4,5):
            c=context_columns(n)
            self.assertEqual(len(c),5+65*n)
            self.assertNotIn('game_id',c)
            self.assertFalse(any(x.startswith(f'a{n}_') for x in c))

    def test_opponent_own_goal_and_future_not_features(self):
        a=self.actions();a[12].update(result_name='owngoal')
        r=common_rows(a,[self.game()])[0]
        self.assertEqual(r['label_concedes_h10'],1)
        self.assertEqual(r['label_scores_h10'],0)
        self.assertEqual(r['goals_against'],0)
        self.assertEqual(r['a4_start_x'],10.)


if __name__=='__main__':unittest.main()
