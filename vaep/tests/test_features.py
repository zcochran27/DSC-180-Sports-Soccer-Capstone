import copy
import json
from pathlib import Path
import unittest

from vaep.features import ACTION_TYPES, FEATURE_COLUMNS, build_dataset, split_games


class FeaturesTests(unittest.TestCase):
    def game(self, gid='g', day='2025-09-01'):
        return dict(game_id=gid,date=day,home_team_id='H',away_team_id='A',home_score=99,away_score=98)

    def action(self, i, **kw):
        a=dict(game_id='g',action_id=str(i),period_id=1,time_seconds=float(i),team_id='H',player_id='p',start_x=10.0,start_y=20.0,end_x=30.0,end_y=25.0,type_name='pass',result_name='success',bodypart_name='foot')
        a.update(kw)
        return a

    def test_goal_own_goal_and_opponent_perspective(self):
        actions=[self.action(0,type_name='shot'), self.action(1,team_id='A'), self.action(2,result_name='owngoal')]
        rows=build_dataset(actions,[self.game()])
        self.assertEqual((rows[0]['goals_for'], rows[0]['goals_against']),(1,0))
        self.assertEqual(rows[0]['label_scores'],1)
        self.assertEqual(rows[0]['label_concedes'],1)
        self.assertEqual((rows[1]['goals_for'],rows[1]['goals_against']),(0,1))
        self.assertEqual(rows[1]['label_scores'],1)
        self.assertEqual((rows[2]['goals_for'],rows[2]['goals_against']),(1,1))

    def test_history_flipped_to_current_team(self):
        rows=build_dataset([self.action(0),self.action(1,team_id='A')],[self.game()])
        self.assertEqual(rows[1]['a1_start_x'],95)
        self.assertEqual(rows[1]['a1_start_y'],48)
        self.assertEqual(rows[1]['a1_end_x'],75)
        self.assertEqual(rows[1]['a1_same_team'],0)
        self.assertEqual(rows[1]['a0_start_x'],10)
        self.assertEqual(rows[1]['a1_time_since_action'],1)

    def test_no_cross_period_history_or_labels_but_score_persists(self):
        actions=[self.action(0,type_name='shot'),self.action(1),self.action(2,period_id=2,time_seconds=0,type_name='shot',team_id='A')]
        rows=build_dataset(actions,[self.game()])
        self.assertIsNone(rows[1]['label_concedes'])
        self.assertEqual(rows[1]['mask_concedes'],0)
        self.assertEqual(rows[2]['a1_present'],0)
        self.assertEqual(rows[2]['goals_against'],1)
        self.assertEqual(rows[2]['goals_for'],1)

    def test_horizon_includes_current_and_nine_future(self):
        actions=[self.action(i) for i in range(12)]
        actions[10]['type_name']='shot'
        rows=build_dataset(actions,[self.game()])
        self.assertEqual(rows[0]['label_scores'],0)
        self.assertEqual(rows[0]['mask_scores'],1)
        self.assertEqual(rows[1]['label_scores'],1)
        self.assertEqual(rows[10]['label_scores'],1)
        self.assertIsNone(rows[11]['label_scores'])

    def test_partial_tail_has_separate_target_masks(self):
        rows=build_dataset([self.action(0),self.action(1,type_name='shot')],[self.game()])
        self.assertEqual((rows[0]['label_scores'],rows[0]['mask_scores']),(1,1))
        self.assertEqual((rows[0]['label_concedes'],rows[0]['mask_concedes']),(None,0))

    def test_segment_holes_stop_histories_and_labels(self):
        actions=[self.action(0,segment_id=1),self.action(1,segment_id=2,type_name='shot')]
        rows=build_dataset(actions,[self.game()])
        self.assertIsNone(rows[0]['label_scores'])
        self.assertEqual(rows[1]['a1_present'],0)
        self.assertEqual(rows[1]['label_scores'],1)

    def test_invalid_goal_preserves_score_but_cannot_train(self):
        actions=[self.action(0,type_name='shot',action_valid=False,start_x=None),self.action(1)]
        rows=build_dataset(actions,[self.game()])
        self.assertEqual(rows[0]['goals_for'],1)
        self.assertEqual(rows[0]['a0_present'],0)
        self.assertEqual(rows[0]['mask_scores'],0)
        self.assertEqual(rows[1]['goals_for'],1)

    def test_order_ambiguity_masks_training(self):
        rows=build_dataset([self.action(0,type_name='shot',ordering_ambiguous=True)],[self.game()])
        self.assertEqual(rows[0]['mask_scores'],0)
        self.assertIsNone(rows[0]['label_scores'])

    def test_final_scores_and_future_actions_do_not_change_features(self):
        actions=[self.action(i) for i in range(12)]
        first=build_dataset(actions,[self.game()])[0]
        changed=copy.deepcopy(actions)
        changed[8]['type_name']='shot'
        game=self.game(); game.update(home_score=0,away_score=0)
        second=build_dataset(changed,[game])[0]
        self.assertEqual({c:first[c] for c in FEATURE_COLUMNS},{c:second[c] for c in FEATURE_COLUMNS})
        self.assertEqual(first['goals_for'],0)
        self.assertNotEqual(first['label_scores'],second['label_scores'])

    def test_complete_match_separation(self):
        rows=build_dataset([self.action(0,type_name='shot'),self.action(0,game_id='other')],[self.game(),self.game('other')])
        self.assertEqual(rows[1]['a1_present'],0)
        self.assertEqual(rows[1]['goals_for'],0)
        self.assertIsNone(rows[1]['label_scores'])

    def test_bad_actions_rejected(self):
        for actions in ([self.action(0),self.action(0)], [self.action(2),self.action(1)], [self.action(0,start_x=float('nan'))], [self.action(0,team_id='X')], [self.action(0,period_id=5)]):
            with self.subTest(actions=actions):
                with self.assertRaises(ValueError):build_dataset(actions,[self.game()])

    def test_split_whole_days_without_overlap(self):
        games=[self.game(str(i),f'2025-09-{1+i//2:02d}') for i in range(20)]
        parts=split_games(games)
        self.assertEqual(set(parts.values()),{'train','validation','test'})
        for i in range(0,20,2):self.assertEqual(parts[str(i)],parts[str(i+1)])
        self.assertEqual([sum(v==p for v in parts.values()) for p in ('train','validation','test')],[12,4,4])
        with self.assertRaises(ValueError):split_games(games[:4])

    def test_only_numeric_whitelisted_features(self):
        row=build_dataset([self.action(0)],[self.game()])[0]
        self.assertTrue(all(isinstance(row[c],(int,float)) for c in FEATURE_COLUMNS))
        self.assertFalse(any(c in FEATURE_COLUMNS for c in ('player_id','team_id','game_id','home_score','away_score','label_scores')))

    def test_defensive_duel_has_explicit_feature(self):
        row=build_dataset([self.action(0,type_name='defensive_duel')],[self.game()])[0]
        self.assertEqual(row['a0_type_defensive_duel'],1)
        self.assertEqual(row['a0_type_unknown'],0)

    def test_snapshot_mapped_types_are_in_feature_vocabulary(self):
        from itertools import islice
        from vaep.convert import map_event
        from vaep.extract import iter_matches
        snapshot=Path(__file__).resolve().parents[1]/'data/raw/snapshot/male_2025_fall.parquet'
        if not snapshot.exists():
            self.skipTest('Local snapshot (python -m vaep.train download) is unavailable')
        types=set()
        for _, events in islice(iter_matches(snapshot),40):
            for event in events:
                action, _, _ = map_event(event)
                if action:
                    types.add(action['type_name'])
        self.assertTrue(types)
        self.assertEqual(types-set(ACTION_TYPES),set())

    def test_adapter_integration_own_goal_and_halftime(self):
        from vaep.convert import convert_events
        game=dict(match_id='9',date_utc='2025-09-01',home_team_id='1',away_team_id='2',home_score=1,away_score=1)
        def event(i, stamp, **kw):
            e=dict(match_id='9',event_id=str(i),team_id='1',player_id='10',period='1H',match_timestamp=stamp,loc_x=50,loc_y=50,type_primary='pass',type_secondary=[],pass_accurate=True,pass_end_location_x=60,pass_end_location_y=50)
            e.update(kw)
            return e
        raw=[event(1,'00:00:01.000'),event(2,'00:00:02.000',type_primary='shot',shot_is_goal=True),event(3,'00:00:03.000',type_primary='own_goal'),event(4,'00:45:01.000',period='2H')]
        converted=convert_events(raw,[game])
        self.assertEqual(converted['report']['accepted_matches'],1)
        rows=build_dataset(converted['actions'],[game])
        self.assertEqual(rows[0]['label_scores'],1)
        self.assertEqual(rows[0]['label_concedes'],1)
        self.assertEqual((rows[-1]['goals_for'],rows[-1]['goals_against']),(1,1))
        self.assertEqual(rows[-1]['a1_present'],0)
        self.assertAlmostEqual(rows[-1]['period_time_seconds'],1)

    def test_adapter_unresolved_tie_is_not_linked_over(self):
        from vaep.convert import convert_events
        game=dict(match_id='9',date_utc='2025-09-01',home_team_id='1',away_team_id='2',home_score=0,away_score=0)
        def event(i, stamp, **kw):
            e=dict(match_id='9',event_id=str(i),team_id='1',player_id='10',period='1H',match_timestamp=stamp,loc_x=50,loc_y=50,type_primary='pass',type_secondary=[],pass_accurate=True,pass_end_location_x=60,pass_end_location_y=50)
            e.update(kw)
            return e
        raw=[event(1,'00:00:01.000'),event(2,'00:00:02.000'),event(3,'00:00:02.000'),event(4,'00:00:03.000'),event(5,'00:45:01.000',period='2H')]
        converted=convert_events(raw,[game])
        self.assertEqual(converted['report']['accepted_matches'],1)
        rows=build_dataset(converted['actions'],[game])
        self.assertEqual(len(rows),3)
        self.assertNotEqual(rows[0]['segment_id'],rows[1]['segment_id'])
        self.assertEqual(rows[1]['a1_present'],0)
        self.assertIsNone(rows[0]['label_scores'])


if __name__=='__main__':unittest.main()
