"""End-to-end tiny synthetic fixtures, never substitutes for soccer evidence."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from vaep.build_multiseason import run as build
from vaep.extract_multiseason import file_hash, split_for_year


class MultiSeasonTests(unittest.TestCase):
    def test_pairwise_gain_compares_models_on_same_matches(self):
        from vaep.summarize_multiseason import paired_gain
        result=paired_gain([0,1,0,1],[.5,.5,.5,.5],[0,1,0,1],[1,1,2,2],draws=100)
        self.assertAlmostEqual(result['brier_gain'],.25)
        self.assertAlmostEqual(result['brier_gain_low95'],.25)
        identical=paired_gain([0,1],[.2,.8],[.2,.8],[1,1],draws=100)
        self.assertEqual(identical['brier_gain'],0)

    def fixture(self,raw):
        raw.mkdir();games=[]
        for year in (2022,2023,2024):
            events=[]
            for j in range(2):
                gid=str(year*10+j)
                games.append(dict(match_id=gid,year=year,term='Fall',date_utc=f'{year}-09-0{j+1} 12:00:00',
                                  home_team_id='10',away_team_id='20',home_score=1,away_score=0,
                                  split=split_for_year(year),expected_rows=80))
                for i in range(80):
                    goal=i==15
                    events.append(dict(match_id=int(gid),event_id=int(gid)*100+i,period='1H' if i<40 else '2H',minute=0 if i<40 else 45,second=i%40,
                        match_timestamp=f'00:{0 if i<40 else 45:02d}:{i%40:02d}.000',team_id=10 if i%2 else 20,opponent_team_id=20 if i%2 else 10,
                        player_id=100+i%2,type_primary='shot' if goal else 'pass',type_secondary=[],loc_x=20+i%40,loc_y=30.,
                        pass_accurate=None if goal else True,pass_end_location_x=25+i%40,pass_end_location_y=40.,
                        shot_is_goal=True if goal else None))
            source=raw/f'events_{year}_fall.parquet';pq.write_table(pa.Table.from_pylist(events),source)
            source.with_name(source.name+'.verified.json').write_text(json.dumps({'sha256':file_hash(source)}))
        (raw/'manifest.json').write_text(json.dumps(dict(scope='Synthetic fixture only',matches=games,split='fixed years')))

    def test_streamed_build_is_common_cohort_and_resumable(self):
        from vaep.validate_multiseason import run as validate
        with tempfile.TemporaryDirectory() as temp:
            raw=Path(temp)/'raw';out=Path(temp)/'dataset';self.fixture(raw)
            with contextlib.redirect_stdout(io.StringIO()):
                first=build(raw,out);second=build(raw,out)
            self.assertEqual(first['rows'],second['rows'])
            self.assertEqual(first['rows'],264)
            self.assertEqual({s['split'] for s in first['seasons']},{'train','validation','test'})
            table=pq.read_table(out/first['seasons'][0]['file'])
            self.assertEqual(table.num_rows,88)
            self.assertEqual(len(first['features']),330)
            self.assertEqual(first['combinations'],[[3,10],[5,10],[3,5],[3,15]])
            for s in first['seasons']:
                self.assertTrue((out/s['action_file']).exists())
            with contextlib.redirect_stdout(io.StringIO()):
                checked=validate(raw,out)
            self.assertEqual(checked['rows'],264)
            # A changed persisted manifest must invalidate downstream provenance.
            (raw/'manifest.json').write_text((raw/'manifest.json').read_text()+' ')
            with self.assertRaisesRegex(ValueError,'fingerprint'):
                validate(raw,out)

    def test_four_models_smoke_and_frozen_test_resume(self):
        from vaep.run_multiseason import run
        from vaep.summarize_multiseason import run as summarize
        from vaep.review_multiseason_actions import run as review
        with tempfile.TemporaryDirectory() as temp:
            raw=Path(temp)/'raw';data=Path(temp)/'data';models=Path(temp)/'models';self.fixture(raw)
            with contextlib.redirect_stdout(io.StringIO()):
                build(raw,data);run(data,models,iterations=2,validation_only=True)
                self.assertFalse((models/'test_metrics.csv').exists())
                run(data,models,iterations=2)
                assessment=file_hash(models/'test_metrics.csv')
                run(data,models,iterations=2)
                summarize(models);review(data,models)
            self.assertEqual(assessment,file_hash(models/'test_metrics.csv'))
            self.assertTrue((models/'summary/expanded_action_gallery.png').exists())
            self.assertTrue((models/'summary/calibration_comparison.png').exists())
            self.assertTrue((models/'frozen_choices.json').exists())
            frozen=json.loads((models/'frozen_choices.json').read_text())
            self.assertEqual(len(frozen['model_sha256']),10)

    def test_parallel_conversion_matches_sequential_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            raw=Path(temp)/'raw';self.fixture(raw)
            sequential=Path(temp)/'one';parallel=Path(temp)/'two'
            with contextlib.redirect_stdout(io.StringIO()):
                a=build(raw,sequential,workers=1);b=build(raw,parallel,workers=2)
            self.assertEqual(a['rows'],b['rows'])
            for s in a['seasons']:
                self.assertTrue(pq.read_table(sequential/s['file']).equals(pq.read_table(parallel/s['file'])))


if __name__=='__main__':unittest.main()
