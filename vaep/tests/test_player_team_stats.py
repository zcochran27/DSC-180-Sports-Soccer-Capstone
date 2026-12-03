import unittest

import pandas as pd

from vaep import player_team_stats


def action(aid, team, player, typ, vaep, off, dfn, status="priced", eligible=True, goal=False, sources=None):
    return dict(game_id="1", action_id=str(aid), source_event_id=str(100 + aid),
                source_event_ids=sources or str(100 + aid), team_id=team, player_id=player, type_name=typ,
                offensive_value=off, defensive_value=dfn, vaep_value=vaep, status=status,
                individual_credit_eligible=eligible, is_goal=goal)


GAMES = {"1": {"home_team_id": "A", "away_team_id": "B"}}
RAW = pd.DataFrame({"match_id": [1, 1], "event_id": [900, 901], "team_id": [20, 10], "player_id": [7, 0]})


def values():
    return pd.DataFrame([
        action(0, "A", "p1", "pass", 0.02, 0.015, 0.005),
        action(1, "A", "p1", "shot", 0.50, 0.50, 0.0, goal=True),
        # linked ground duel: attacker event 102 plus defender event 900 (team B, player 7) and
        # an unknown-player event 901 on team A that must not be mirrored
        action(2, "A", "p2", "take_on", -0.03, -0.02, -0.01, sources="102,900,901"),
        action(3, "B", "p9", "aerial_duel", 0.01, 0.01, 0.0, eligible=False),
        action(4, "B", "p9", "interception", 0.04, 0.01, 0.03),
        action(5, "B", "p9", "pass", None, None, None, status="sequence_boundary"),
    ])


class PlayerTeamStatsTests(unittest.TestCase):

    def test_duel_mirror_goes_to_linked_defender_only(self):
        v = values()
        v["team_id"] = v["team_id"].map({"A": "10", "B": "20"})
        credits = player_team_stats.player_credits(v, RAW)
        mirror = credits[credits["is_mirror"]]
        self.assertEqual(len(mirror), 1)
        row = mirror.iloc[0]
        self.assertEqual((row.player_id, row.team_id, row.group), ("7", "20", "defending"))
        self.assertAlmostEqual(row.vaep, 0.03)
        self.assertAlmostEqual(row.vaep_offensive, 0.01)     # -defensive_value
        self.assertAlmostEqual(row.vaep_defensive, 0.02)     # -offensive_value


    def test_player_totals_groups_and_exclusions(self):
        v = values()
        totals = player_team_stats.player_match_totals(v, RAW.iloc[:0]).set_index("player_id")
        p1 = totals.loc["p1"]
        self.assertAlmostEqual(p1.total_vaep, 0.52)
        self.assertAlmostEqual(p1.total_vaep_passing, 0.02)
        self.assertAlmostEqual(p1.total_vaep_shooting, 0.50)
        self.assertAlmostEqual(p1.total_vaep_non_goal, 0.02)
        self.assertEqual(p1.total_vaep_actions, 2)
        # aerial duel and the unpriced pass are not credited to p9
        p9 = totals.loc["p9"]
        self.assertAlmostEqual(p9.total_vaep, 0.04)
        self.assertEqual(p9.total_vaep_actions, 1)
        self.assertAlmostEqual(p9.total_vaep_defending, 0.04)


    def test_team_totals_include_aerials_and_against(self):
        team = player_team_stats.team_match_totals(values(), GAMES).set_index("team_id")
        self.assertAlmostEqual(team.loc["A", "total_vaep"], 0.49)
        self.assertAlmostEqual(team.loc["B", "total_vaep"], 0.05)          # aerial counts on the team row
        self.assertAlmostEqual(team.loc["A", "total_vaep_against"], 0.05)
        self.assertAlmostEqual(team.loc["B", "total_vaep_difference"], 0.05 - 0.49)
        self.assertAlmostEqual(team.loc["A", "total_vaep_dribbling"], -0.03)


if __name__ == '__main__':
    unittest.main()
