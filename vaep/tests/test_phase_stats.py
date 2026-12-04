import unittest

import duckdb
import numpy as np
import pandas as pd

from vaep import phase_stats as ps


class LabelSqlTests(unittest.TestCase):
    def test_actor_view_label_and_mirror(self):
        sql = (f"SELECT {ps._label_sql('tip', 'team', 'phase')} AS l FROM (VALUES "
               "(1, 1, 'build_up'), (1, 2, 'build_up'), (1, 2, 'finish'), (1, 2, 'chaotic'), "
               "(NULL, 2, 'chaotic')) t(tip, team, phase)")
        labels = [r[0] for r in duckdb.sql(sql).fetchall()]
        self.assertEqual(labels, ["build_up", "defending_build_up", "low_block", "chaotic", None])

    def test_eleven_phase_names(self):
        self.assertEqual(len(ps.PHASE_NAMES), 11)
        self.assertEqual(len(set(ps.PHASE_NAMES)), 11)


class WideTotalsTests(unittest.TestCase):
    def test_player_pivot_zero_fill_and_share(self):
        long = pd.DataFrame({
            "match_id": [1, 1, 1], "player_id": [9, 9, 9],
            "phase_name": ["build_up", "defending_build_up", None],
            "vaep": [0.3, -0.1, 0.05], "vaep_offensive": [0.3, 0.0, 0.05],
            "vaep_defensive": [0.0, -0.1, 0.0], "vaep_actions": [3.0, 1.0, 1.0]})
        w = ps.wide_totals(long, "player").iloc[0]
        self.assertAlmostEqual(w["total_vaep_in_build_up"], 0.3)
        self.assertAlmostEqual(w["total_vaep_in_defending_build_up"], -0.1)
        self.assertEqual(w["total_vaep_in_low_block"], 0.0)
        self.assertAlmostEqual(w["vaep_phase_share"], 4 / 5)

    def test_team_difference_and_per10(self):
        long = pd.DataFrame({
            "match_id": [1, 1], "team_id": [5, 6], "phase_name": ["build_up", "defending_build_up"],
            "vaep": [0.4, 0.0], "vaep_offensive": [0.4, 0.0], "vaep_defensive": [0.0, 0.0],
            "vaep_actions": [2.0, 0.0], "vaep_against": [0.0, 0.4]})
        totals = ps.wide_totals(long, "team")
        seconds = ps.wide_seconds(pd.DataFrame({
            "match_id": [1, 1], "team_id": [5, 6], "phase_name": ["build_up", "defending_build_up"],
            "seconds": [300.0, 300.0]}))
        table = pd.DataFrame({"match_id": [1, 1], "team_id": [5, 6], "exposure": [1.0, 1.0]})
        out = ps.finish(table, totals, "team", seconds).set_index("team_id")
        self.assertAlmostEqual(out.loc[5, "per10_vaep_in_build_up"], 0.4 * 600 / 300)
        self.assertAlmostEqual(out.loc[6, "total_vaep_difference_in_defending_build_up"], -0.4)
        # the opponent's own build_up = this team's against in defending_build_up
        self.assertAlmostEqual(out.loc[5, "total_vaep_in_build_up"],
                               out.loc[6, "total_vaep_against_in_defending_build_up"])
        # no time in a phase -> per10 is NULL, not inf
        self.assertTrue(np.isnan(out.loc[5, "per10_vaep_in_finish"]))
        self.assertEqual(list(out.reset_index().columns[-len(ps.columns("team")):]), ps.columns("team"))

    def test_finish_is_idempotent_and_zero_exposure_is_null(self):
        long = pd.DataFrame({"match_id": [1], "player_id": [9], "phase_name": ["direct"], "vaep": [0.2],
                             "vaep_offensive": [0.2], "vaep_defensive": [0.0], "vaep_actions": [1.0]})
        totals = ps.wide_totals(long, "player")
        table = pd.DataFrame({"match_id": [1, 1], "player_id": [9, 10], "exposure": [0.5, 0.0]})
        once = ps.finish(table, totals, "player")
        twice = ps.finish(once, totals, "player")
        self.assertEqual(list(once.columns), list(twice.columns))
        self.assertAlmostEqual(once.loc[0, "average_vaep_in_direct"], 0.4)
        self.assertEqual(once.loc[1, "total_vaep_in_direct"], 0.0)
        self.assertTrue(np.isnan(once.loc[1, "average_vaep_in_direct"]))

    def test_term_sums_and_rates(self):
        cols = ps.total_columns("team")
        matches = pd.DataFrame(0.0, index=range(2), columns=cols)
        matches["team_id"], matches["year"], matches["term"] = 5, 2025, "Fall"
        matches["total_vaep_in_build_up"] = [0.2, 0.4]
        matches["total_vaep_actions_in_build_up"] = [2.0, 2.0]
        matches["total_vaep_actions"] = [4.0, 4.0]
        for p in ps.PHASE_NAMES:
            matches[f"seconds_in_{p}"] = 0.0
        matches["seconds_in_build_up"] = [300.0, 300.0]
        totals = pd.DataFrame({"team_id": [5], "year": [2025], "term": ["Fall"], "exposure_vaep": [2.0]})
        t = ps.term_columns(matches, totals, "team", "team_id").iloc[0]
        self.assertAlmostEqual(t["total_vaep_in_build_up"], 0.6)
        self.assertAlmostEqual(t["average_vaep_in_build_up"], 0.3)
        self.assertAlmostEqual(t["per10_vaep_in_build_up"], 0.6 * 600 / 600)
        self.assertAlmostEqual(t["vaep_phase_share"], 0.5)


class GroupColumnTests(unittest.TestCase):
    def test_group_phases(self):
        self.assertEqual(ps.OFFENSIVE_PHASES, ["set_play", "direct", "transition", "finish", "build_up"])
        self.assertEqual(ps.DEFENSIVE_PHASES, ["defending_set_play", "defending_direct", "defending_transition",
                                               "low_block", "defending_build_up"])
        cols = ps.columns("player")
        self.assertIn("average_vaep_passing_in_build_up", cols)
        self.assertIn("total_vaep_defensive_duels_actions_in_low_block", cols)
        self.assertNotIn("total_vaep_passing_in_chaotic", cols)
        self.assertNotIn("total_vaep_passing_in_low_block", cols)
        self.assertNotIn("total_vaep_defensive_duels_in_build_up", cols)
        self.assertIn("per10_vaep_dribbling_in_finish", ps.columns("team"))
        self.assertEqual(len(cols), len(set(cols)))

    def test_group_sql_filters(self):
        rows = ("(1, 'action', 'pass', 0.1), (1, 'action', 'take_on', 0.2), "
                "(1, 'duel_mirror', 'take_on', -0.2), (1, 'action', 'defensive_duel', 0.05), "
                "(2, 'action', 'pass', 0.3)")
        sql = (f"SELECT {ps._group_sql('v', own='v.team = 1 AND ')} "
               f"FROM (VALUES {rows}) v(team, credit_type, type_name, vaep_value)")
        r = duckdb.sql(sql).df().iloc[0]
        self.assertAlmostEqual(r["vaep_passing"], 0.1)
        self.assertEqual(r["vaep_passing_actions"], 1)
        self.assertAlmostEqual(r["vaep_dribbling"], 0.2)          # the mirror row is not dribbling
        self.assertAlmostEqual(r["vaep_defensive_duels"], -0.15)  # defensive duel + mirror credit
        self.assertEqual(r["vaep_defensive_duels_actions"], 2)

    def test_group_pivot_keeps_only_its_phases(self):
        long = pd.DataFrame({
            "match_id": [1, 1, 1], "player_id": [9, 9, 9],
            "phase_name": ["build_up", "low_block", "chaotic"],
            "vaep": [0.3, -0.1, 0.1], "vaep_offensive": [0.3, 0.0, 0.1], "vaep_defensive": [0.0, -0.1, 0.0],
            "vaep_actions": [2.0, 1.0, 1.0], "vaep_passing": [0.25, 0.0, 0.1],
            "vaep_passing_actions": [1.0, 0.0, 1.0], "vaep_defensive_duels": [0.0, -0.1, 0.0],
            "vaep_defensive_duels_actions": [0.0, 1.0, 0.0]})
        table = pd.DataFrame({"match_id": [1], "player_id": [9], "exposure": [0.5]})
        out = ps.finish(table, ps.wide_totals(long, "player"), "player").iloc[0]
        self.assertAlmostEqual(out["total_vaep_passing_in_build_up"], 0.25)
        self.assertAlmostEqual(out["average_vaep_passing_in_build_up"], 0.5)
        self.assertAlmostEqual(out["total_vaep_defensive_duels_in_low_block"], -0.1)
        self.assertEqual(out["total_vaep_dribbling_actions_in_finish"], 0.0)


if __name__ == "__main__":
    unittest.main()
