"""Snapshot helpers and the train.py split rules on tiny synthetic inputs."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from vaep.extract import file_hash, iter_matches
from vaep.train import is_complete_match, partition_role, pilot_match_ids


class ExtractTests(unittest.TestCase):
    def test_file_hash_is_sha256(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'x.bin'
            path.write_bytes(b'abc' * 1000)
            self.assertEqual(file_hash(path), hashlib.sha256(b'abc' * 1000).hexdigest())

    def test_iter_matches_groups_consecutive_events(self):
        events = [dict(match_id=m, event_id=i) for m, n in ((1, 3), (2, 2), (3, 1)) for i in range(n)]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'events.parquet'
            pq.write_table(pa.Table.from_pylist(events), path)
            matches = list(iter_matches(path))
        self.assertEqual([m for m, _ in matches], ['1', '2', '3'])
        self.assertEqual([len(e) for _, e in matches], [3, 2, 1])


class SplitTests(unittest.TestCase):
    def game(self, **kw):
        g = dict(match_id=1, gender='male', year=2025, term='Fall', date_utc='2025-09-01 12:00:00')
        g.update(kw)
        return g

    def test_roles(self):
        self.assertEqual(partition_role(self.game(year=2022, date_utc='2022-09-01'), set()), 'train')
        self.assertEqual(partition_role(self.game(year=2024, date_utc='2024-09-01'), set()), 'validation')
        self.assertEqual(partition_role(self.game(), set()), 'test')
        self.assertEqual(partition_role(self.game(), {1}), 'pilot_excluded')
        self.assertEqual(partition_role(self.game(gender='female'), {1}), 'test')
        self.assertEqual(partition_role(self.game(year=2026, date_utc='2026-09-01'), set()), 'score_only')

    def test_pilot_ids_file(self):
        ids = pilot_match_ids()
        self.assertEqual(len(ids), 40)
        self.assertIn(5726587, ids)

    def test_complete_match(self):
        game = dict(date_utc='2025-09-01', duration='Regular', expected_rows=900, first_half=450, second_half=450,
                    home_team_id=1, away_team_id=2, home_score=1, away_score=0)
        self.assertTrue(is_complete_match(game))
        self.assertFalse(is_complete_match(dict(game, expected_rows=799)))
        self.assertFalse(is_complete_match(dict(game, away_team_id=1)))


if __name__ == '__main__':
    unittest.main()
