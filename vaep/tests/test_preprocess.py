"""Semantic checks: missing outcomes and ambiguous ordering must stay visible."""
import json
from pathlib import Path
import tempfile
import unittest

from vaep.preprocess import audit_events, load_table, timestamp_seconds


class PreprocessingTests(unittest.TestCase):
    def event(self, **kw):
        return dict(match_id='1',event_id='2',team_id='3',player_id='4',period='1H',minute=0,second=1,match_timestamp='00:00:01.100',type_primary='pass',loc_x=50,loc_y=50,**kw)

    def test_tied_seconds_distinct_subseconds_retained(self):
        a=self.event(); b=dict(a,event_id='5',match_timestamp='00:00:01.900')
        out=audit_events([b,a])
        self.assertEqual([r['event_id'] for r in out],['5','2'])
        self.assertTrue(all(r['flag_second_level_tie'] for r in out))
        self.assertFalse(any(r['flag_timestamp_tie'] for r in out))

    def test_missing_outcome_is_not_failure(self):
        row=audit_events([self.event()])[0]
        self.assertIsNone(row['provider_pass_accurate'])
        self.assertTrue(row['flag_missing_pass_outcome'])

    def test_out_of_range_endpoint_flagged_not_filled(self):
        row=audit_events([self.event(pass_end_location_x=101,pass_end_location_y=20)])[0]
        self.assertTrue(row['flag_missing_or_invalid_endpoint'])
        self.assertEqual(row['end_x_raw'],101)

    def test_duplicate_and_shootout_preserved(self):
        a=dict(self.event(),period='P')
        out=audit_events([a,a])
        self.assertEqual(len(out),2)
        self.assertTrue(all(r['flag_duplicate_key'] and r['flag_shootout'] for r in out))

    def test_invalid_timestamp(self):
        self.assertIsNone(timestamp_seconds('00:90:01'))
        self.assertIsNone(timestamp_seconds('nan:00:00'))
        self.assertAlmostEqual(timestamp_seconds('00:45:01.25'),2701.25)

    def test_partial_export_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'input.json'
            for payload in ({'columns':[],'rows':[],'truncated':True},{'columns':[],'rows':[],'expected_rows':1}):
                p.write_text(json.dumps(payload))
                with self.assertRaises(ValueError):load_table(p)


if __name__=='__main__':unittest.main()
