"""Synthetic event sequences with known answers. Team A = 1 attacks unless stated, team B = 2."""
import numpy as np
import pandas as pd
import pytest

from chance_origins import detect, match_stats
from chance_origins.event_data import add_turnover_flag
from chance_origins.involvement import build_tables

A, B = 1, 2


def ev(num, team, ptype, poss, **kw):
    """One event. poss = (possession_id, possession_team)."""
    row = {"match_id": 99, "period": "1H", "period_order": 1, "event_num": num, "ts": float(num),
           "team_id": team, "opponent_team_id": B if team == A else A, "player_id": kw.pop("player", 10 * team),
           "player_position": kw.pop("position", "CB"), "type_primary": ptype,
           "possession_id": poss[0], "possession_team_id": poss[1], "related_event_id": 0,
           "loc_x": 50.0, "loc_y": 50.0, "end_x": np.nan, "end_y": np.nan, "pass_accurate": None,
           "pass_recipient_id": None, "ground_duel_duel_type": None, "ground_duel_kept_possession": None,
           "ground_duel_progressed_with_ball": None, "ground_duel_stopped_progress": None,
           "ground_duel_recovered_possession": None, "ground_duel_opponent_id": None,
           "aerial_duel_opponent_id": None, "shot_xg": np.nan, "shot_is_goal": None, "shot_on_target": None,
           "is_shot_after_corner": False, "is_shot_after_free_kick": False, "is_shot_after_throw_in": False,
           "is_loss": False, "is_shot_assist": False}
    row.update(kw)
    return row


def frame(*rows):
    df = pd.DataFrame(rows)
    df["event_id"] = df.get("event_id", pd.Series(range(1, len(df) + 1)))
    df["event_id"] = df["event_id"].fillna(pd.Series(range(1, len(df) + 1))).astype("int64")
    return add_turnover_flag(df)


def chances_of(*rows):
    chances, chance_events = build_tables(frame(*rows))
    return chances, chance_events


P0, PA1, PA2, PB = (0, B), (1, A), (2, A), (3, B)


def test_corner_flag_walks_back_to_the_corner():
    ch, _ = chances_of(ev(1, B, "pass", P0), ev(2, A, "corner", PA1), ev(3, A, "pass", PA1),
                       ev(4, A, "shot", PA1, shot_xg=0.2, is_shot_after_corner=True))
    assert list(ch.origin_category) == ["corner"]
    assert ch.origin_type_primary.iloc[0] == "corner" and ch.is_set_piece.iloc[0]
    assert ch.origin_player_id.iloc[0] == 10


def test_goal_kick_is_goalkeeper_distribution():
    ch, _ = chances_of(ev(1, A, "goal_kick", PA1, position="GK"), ev(2, A, "pass", PA1),
                       ev(3, A, "shot", PA1, shot_xg=0.1))
    assert ch.origin_category.iloc[0] == "goalkeeper_distribution"


def test_interception_charges_the_passer_and_credits_the_interceptor():
    ch, _ = chances_of(ev(1, B, "pass", P0, player=20, pass_accurate=False, event_id=101),
                       ev(2, A, "interception", PA1, player=11, related_event_id=101, event_id=102),
                       ev(3, A, "pass", PA1, event_id=103), ev(4, A, "shot", PA1, shot_xg=0.1, event_id=104))
    row = ch.iloc[0]
    assert row.origin_category == "intercepted_pass" and row.origin_event_id == 101
    assert row.turnover and row.turnover_player_id == 20 and row.turnover_starter_id == 11
    assert row.origin_player_id is None or pd.isna(row.origin_player_id)   # origin is the opponent's pass


def test_interception_related_to_our_own_pass_falls_back_to_the_opponent_pass():
    # Wyscout links the interception to A's next pass (103); the lost pass is B's pass 101 (fix).
    ch, _ = chances_of(ev(1, B, "pass", P0, player=20, pass_accurate=False, event_id=101),
                       ev(2, A, "interception", PA1, player=11, related_event_id=103, event_id=102),
                       ev(3, A, "pass", PA1, event_id=103), ev(4, A, "shot", PA1, shot_xg=0.1, event_id=104))
    row = ch.iloc[0]
    assert row.origin_event_id == 101 and row.turnover_player_id == 20 and row.turnover_starter_id == 11


def test_won_duel_without_a_player_credits_the_next_attacker():
    ch, _ = chances_of(ev(1, B, "pass", P0), ev(2, A, "duel", PA1, player=None, ground_duel_opponent_id=21),
                       ev(3, A, "pass", PA1, player=14), ev(4, A, "shot", PA1, shot_xg=0.1))
    row = ch.iloc[0]
    assert row.origin_category == "tackle" and row.turnover_player_id == 21 and row.turnover_starter_id == 14


def test_won_duel_without_opponent_id_uses_the_other_duel_row():
    ch, _ = chances_of(ev(1, B, "pass", P0, pass_accurate=True),
                       ev(2, B, "duel", PA1, player=21), ev(2, A, "duel", PA1, player=12),
                       ev(3, A, "pass", PA1), ev(4, A, "shot", PA1, shot_xg=0.1))
    row = ch.iloc[0]
    assert row.turnover_player_id == 21 and row.turnover_starter_id == 12


def test_duel_pair_opening_a_possession_uses_the_attacking_row():
    # Both duel rows share event_num 2 and the possession; B's row comes first in event order (fix).
    ch, _ = chances_of(ev(1, B, "pass", P0, pass_accurate=True),
                       ev(2, B, "duel", PA1, player=21, ground_duel_duel_type="offensive_duel",
                          ground_duel_kept_possession=False, ground_duel_opponent_id=12),
                       ev(2, A, "duel", PA1, player=12, ground_duel_duel_type="defensive_duel",
                          ground_duel_recovered_possession=True, ground_duel_opponent_id=21),
                       ev(3, A, "pass", PA1), ev(4, A, "shot", PA1, shot_xg=0.1))
    row = ch.iloc[0]
    assert row.origin_category == "tackle" and row.origin_team_id == A
    assert row.turnover_player_id == 21 and row.turnover_starter_id == 12


def test_loose_ball_is_recovery_other():
    ch, _ = chances_of(ev(1, B, "clearance", P0), ev(2, A, "touch", PA1), ev(3, A, "shot", PA1, shot_xg=0.1))
    assert ch.origin_category.iloc[0] == "recovery_other" and not ch.turnover.iloc[0]


def test_rebound_folds_into_one_chance_and_keeps_the_best_shot():
    ch, ce = chances_of(ev(1, A, "goal_kick", PA1, position="GK"), ev(2, A, "pass", PA1),
                        ev(3, A, "shot", PA1, shot_xg=0.1, shot_is_goal=False, event_id=50),
                        ev(4, B, "shot_against", P0, position="GK"),
                        ev(5, A, "shot", PA2, shot_xg=0.3, shot_is_goal=np.bool_(True), event_id=60))
    assert len(ch) == 1
    row = ch.iloc[0]
    assert row.shot_event_id == 60 and row.root_shot_event_id == 50 and row.n_shots_in_chain == 2
    assert row.chance_goal and row.chance_xg == pytest.approx(0.3)
    assert row.origin_category == "goalkeeper_distribution"
    assert set(ce.loc[ce.is_shot, "event_id"]) == {50, 60}


def test_best_shot_key_handles_numpy_booleans():
    assert detect.shot_quality({"shot_is_goal": np.bool_(True), "shot_xg": 0.01}) > \
        detect.shot_quality({"shot_is_goal": np.bool_(False), "shot_xg": 0.9})


def test_penalty_and_its_rebound_are_dropped():
    ch, _ = chances_of(ev(1, A, "penalty", PA1), ev(2, B, "shot_against", P0), ev(3, A, "shot", PA2, shot_xg=0.3))
    assert ch.empty


def test_own_goal_credits_beneficiary_through_the_rebound_walk():
    # A wins the ball from B's pass, shoots from a lone-shot possession, then B scores an own goal.
    ch, _ = chances_of(ev(1, B, "pass", P0, player=20, pass_accurate=False), ev(2, A, "touch", PA1),
                       ev(3, A, "pass", PA1), ev(4, A, "shot", PA2, shot_xg=0.1),
                       ev(5, B, "own_goal", PB, event_id=77))
    og = ch[ch.is_own_goal].iloc[0]
    assert og.team_id == A and og.opponent_team_id == B and og.chance_goal
    assert og.origin_category == "intercepted_pass"   # stopping at the lone shot would give recovery_other
    assert pd.isna(og.chance_xg)


def test_chances_in_the_same_second_do_not_share_events():
    ch, ce = chances_of(ev(1, A, "pass", PA1), ev(2, A, "shot", PA1, shot_xg=0.1, event_id=20),
                        ev(2, B, "touch", PB, event_id=21), ev(3, B, "pass", PB),
                        ev(4, B, "shot", PB, shot_xg=0.1, event_id=40))
    first = ce[ce.shot_event_id == 20]
    assert 21 not in set(first.event_id)
    assert len(ch) == 2


def test_three_touches_in_one_chance_count_as_one_chance_involved():
    ch, ce = chances_of(ev(1, B, "clearance", P0), ev(2, A, "touch", PA1, player=7), ev(3, A, "pass", PA1, player=8),
                        ev(4, A, "pass", PA1, player=7), ev(5, A, "touch", PA1, player=7),
                        ev(6, A, "shot", PA1, player=9, shot_xg=0.25))
    stats = match_stats.player_stats(ch, ce).set_index("player_id")
    assert stats.loc[7, "total_chances_involved"] == 1
    assert stats.loc[7, "total_chance_touches"] == 3
    assert stats.loc[7, "total_chance_xg_involved"] == pytest.approx(0.25)
    assert stats.loc[7, "total_chances_started"] == 1   # first touch of the possession is the origin


def test_team_stats_for_and_against_mirror():
    ch, _ = chances_of(ev(1, A, "corner", PA1), ev(2, A, "shot", PA1, shot_xg=0.2, is_shot_after_corner=True))
    teams = match_stats.team_stats(ch).set_index("team_id")
    assert teams.loc[A, "total_chances"] == 1 and teams.loc[B, "total_chances_against"] == 1
    assert teams.loc[A, "total_set_piece_chances_xg"] == pytest.approx(0.2)
    assert teams.loc[A, "total_chances_corner"] == 1


def test_per90_matches_the_api_average_basis():
    stat_rows = pd.DataFrame({"match_id": [99, 99], "player_id": [7, 8],
                              "total_passes": [30.0, 0.0], "average_passes": [45.0, 0.0],
                              "total_minutes_tagged": [60.0, 45.0]})
    stats = pd.DataFrame({"match_id": [99], "player_id": [7], "total_chances_involved": [2.0]})
    out = match_stats.complete(stat_rows, stats, ["chances_involved"], "player").set_index("player_id")
    assert out.loc[7, "average_chances_involved"] == pytest.approx(2 / (30 / 45))   # exposure = 60 / 90
    assert out.loc[8, "total_chances_involved"] == 0                                 # no chance -> 0
    assert out.loc[8, "average_chances_involved"] == 0                               # minutes fallback
