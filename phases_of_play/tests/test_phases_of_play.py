"""Synthetic event sequences with known answers. Team A = 1, team B = 2. Every row is in its own team's attacking
frame (Wyscout convention), so a B row at x = 30 is at x = 70 in A's frame."""
import math

import pandas as pd

from phases_of_play import segment
from phases_of_play.config import MIRROR, PHASES

A, B = 1, 2


def ev(t, team, tp, pid, powner, x=50.0, y=50.0, ex=math.nan, ey=math.nan, tags=(), accurate=None, **kw):
    """One event at time t (s). pid / powner = Wyscout possession id and its team (None = no possession)."""
    row = {"match_id": 99, "period": "1H", "period_order": 1, "ts": float(t), "team_id": team,
           "type_primary": tp, "tags": list(tags), "loc_x": x, "loc_y": y, "end_x": ex, "end_y": ey,
           "pass_accurate": accurate, "ground_duel_kept_possession": None,
           "ground_duel_recovered_possession": None, "shot_xg": math.nan, "shot_is_goal": None,
           "possession_id": pid, "possession_team_id": powner, "possession_types": []}
    row.update(kw)
    return row


def p(t, team, pid, x, ex, y=50.0, ey=50.0, accurate=True, tags=(), tp="pass"):
    """A pass by `team` in possession `pid` owned by `team`."""
    return ev(t, team, tp, pid, team, x=x, y=y, ex=ex, ey=ey, accurate=accurate, tags=tags)


def run(*rows, smooth=False, **cfg):
    df = pd.DataFrame(rows)
    df["event_id"] = range(1, len(df) + 1)
    out = segment.label_events(df, cfg)
    return segment.smooth_labels(out, cfg) if smooth else out


def labels(out):
    return list(out["phase"])


def test_every_phase_has_a_mirror():
    assert set(MIRROR) == set(PHASES)
    assert MIRROR["finish"] == "low_block" and MIRROR["build_up"] == "defending_build_up"


def test_corner_is_dangerous_set_play_until_played_back_past_halfway():
    out = run(ev(0, A, "corner", 1, A, x=100, y=0, ex=90, ey=50, accurate=True),
              p(2, A, 1, 90, 75), p(4, A, 1, 75, 45), p(6, A, 1, 45, 40), p(9, A, 1, 40, 35), p(12, A, 1, 35, 30))
    assert labels(out)[:3] == ["set_play"] * 3
    assert out["rule"].iloc[0] == "set_play_dangerous"
    assert labels(out)[3] == "build_up"  # the attack played it back to x = 45: the set play is over


def test_dangerous_set_play_times_out_after_20_s():
    rows = [ev(0, A, "corner", 1, A, x=100, y=0, ex=90, ey=50, accurate=True)]
    rows += [p(3 * k, A, 1, 80, 82) for k in range(1, 9)]  # passes at 3..24 s, all in the final third
    out = run(*rows)
    assert all(l == "set_play" for l, t in zip(labels(out), out["ts"]) if t <= 20)
    assert all(l != "set_play" for l, t in zip(labels(out), out["ts"]) if t > 20)


def test_goal_kick_set_play_ends_at_first_reception():
    out = run(ev(0, A, "goal_kick", 1, A, x=5, ex=20, accurate=True),
              p(3, A, 1, 20, 30), p(6, A, 1, 30, 35), p(9, A, 1, 35, 40))
    assert labels(out) == ["set_play", "build_up", "build_up", "build_up"]
    assert out["rule"].iloc[0] == "set_play_restart"


def test_short_unsettled_possession_is_chaotic():
    out = run(ev(0, A, "pass", 1, A, x=40, ex=45, accurate=True),
              ev(1, A, "pass", 1, A, x=45, ex=50, accurate=False),
              ev(2, B, "pass", 2, B, x=50, ex=60, accurate=True), p(3, B, 2, 60, 62), p(4, B, 2, 62, 64),
              p(5, B, 2, 64, 63), p(9, B, 2, 63, 60))
    assert labels(out)[:2] == ["chaotic", "chaotic"]
    assert out["rule"].iloc[0] == "unsettled"


def test_finish_needs_the_ball_held_in_the_final_third_for_one_second():
    out = run(p(0, A, 1, 40, 50), p(3, A, 1, 50, 60), p(6, A, 1, 60, 75),  # pass into the final third at 6 s
              p(8, A, 1, 75, 80), p(10, A, 1, 80, 55), p(12, A, 1, 55, 50))   # back out of the final third
    assert labels(out) == ["build_up", "build_up", "build_up", "finish", "finish", "build_up"]


def test_transition_after_a_regain():
    out = run(p(0, B, 1, 40, 50), p(3, B, 1, 50, 60), p(6, B, 1, 60, 65), p(9, B, 1, 65, 70),
              ev(10, A, "interception", 2, A, x=35, tags=["recovery"]),
              p(11, A, 2, 35, 60), ev(13, A, "touch", 2, A, x=60, ex=75), p(15, A, 2, 75, 85),
              ev(16, A, "shot", 2, A, x=88, shot_xg=0.2))
    lab = out[out["team_id"] == A]
    assert set(lab["phase"]) == {"transition"}
    assert lab["regain_half"].iloc[0] == "own"


def test_slow_regain_is_not_a_transition():
    out = run(p(0, B, 1, 40, 50), p(3, B, 1, 50, 60), p(6, B, 1, 60, 65), p(9, B, 1, 65, 70),
              ev(10, A, "interception", 2, A, x=35, tags=["recovery"]),
              p(11, A, 2, 35, 38), p(15, A, 2, 38, 36), p(19, A, 2, 36, 40), p(23, A, 2, 40, 42))
    assert "transition" not in set(out.loc[out["team_id"] == A, "phase"])


def test_unsettled_long_ball_is_direct_including_the_lead_up():
    out = run(p(0, B, 1, 40, 50), p(3, B, 1, 50, 60), p(6, B, 1, 60, 65), p(9, B, 1, 65, 70),
              ev(10, A, "duel", 2, A, x=20, tags=["recovery"]),
              p(11, A, 2, 20, 15), p(13, A, 2, 15, 55),            # 40 units = 42 m forward from own half
              ev(15, A, "duel", 2, A, x=55, tags=["aerial_duel"]), ev(15.1, B, "duel", 2, A, x=45))
    lab = out[out["team_id"] == A]
    assert list(lab["phase"]) == ["direct"] * 4
    assert out["phase"].iloc[-1] == "direct" and out["side"].iloc[-1] == "out"
    assert out["phase_out"].iloc[-1] == "defending_direct"


def test_long_ball_after_a_settled_possession_stays_build_up():
    out = run(p(0, A, 1, 20, 25), p(2, A, 1, 25, 22), p(4, A, 1, 22, 18), p(6, A, 1, 18, 60), p(9, A, 1, 60, 62),
              p(12, A, 1, 62, 58))
    assert out["rule"].iloc[3] == "long_ball_after_settled"
    assert set(labels(out)) == {"build_up"}


def test_direct_ends_when_the_team_settles_again():
    out = run(p(0, A, 1, 20, 62), p(2, A, 1, 62, 60), p(3, A, 1, 60, 58), p(4, A, 1, 58, 60), p(5, A, 1, 60, 61),
              p(7, A, 1, 61, 62))
    assert labels(out)[:4] == ["direct"] * 4   # 3 completed passes after the long ball by the 4th pass
    assert labels(out)[4:] == ["build_up", "build_up"]


def test_finish_takes_over_from_direct():
    out = run(p(0, A, 1, 30, 75), ev(1.5, A, "touch", 1, A, x=76, ex=80), p(2, A, 1, 80, 90))  # pass into the box
    assert labels(out) == ["direct", "finish", "finish"]
    assert out["rule"].iloc[1] == "finish_after_direct"


def test_disruption_keeps_the_attacks_finish():
    out = run(p(0, A, 1, 50, 70), p(3, A, 1, 70, 80), p(5, A, 1, 80, 82), p(7, A, 1, 82, 85),
              ev(8, B, "clearance", 2, B, x=15),                    # B's short possession (x=85 in A's frame)
              ev(9, A, "interception", 3, A, x=80, tags=["recovery"]), p(10, A, 3, 80, 90))
    assert labels(out)[4] == "finish" and bool(out["is_disruption"].iloc[4])
    assert out["side"].iloc[4] == "out" and out["phase_out"].iloc[4] == "low_block"
    assert labels(out)[5:] == ["finish", "finish"]
    assert out["chain_index"].nunique() == 1


def test_clearance_starting_a_block_takes_the_attacking_phase():
    out = run(p(0, A, 1, 50, 70), p(3, A, 1, 70, 80), p(5, A, 1, 80, 82), p(7, A, 1, 82, 85),
              ev(8, B, "clearance", 2, B, x=15), p(9, B, 2, 40, 45), p(14, B, 2, 45, 50), p(18, B, 2, 50, 52))
    assert labels(out)[4] == "finish"
    assert out["team_in_possession_id"].iloc[4] == A and out["side"].iloc[4] == "out"
    assert out["rule"].iloc[4] == "clearance"


def test_rows_without_possession_are_chaotic_and_shot_against_copies_the_shot():
    out = run(ev(0, A, "duel", None, None, x=50), ev(0.2, B, "duel", None, None, x=50),
              p(1, A, 1, 50, 70), p(4, A, 1, 70, 80), p(6, A, 1, 80, 85),
              ev(8, A, "shot", 1, A, x=88, shot_xg=0.3, tags=["goal"], shot_is_goal=True),
              ev(8, B, "shot_against", None, None, x=2))
    assert labels(out)[:2] == ["chaotic", "chaotic"]
    assert out["team_in_possession_id"].isna().iloc[0]
    assert labels(out)[-1] == labels(out)[-2] == "finish"
    assert out["side"].iloc[-1] == "out"


def test_foul_takes_the_phase_it_stopped():
    out = run(p(0, A, 1, 40, 50), p(3, A, 1, 50, 60), p(6, A, 1, 60, 62), p(8, A, 1, 62, 60),
              ev(9, B, "infraction", None, None, x=40, tags=["foul"]))
    assert labels(out)[-1] == "build_up" and out["side"].iloc[-1] == "out"


def test_phase_table_durations_and_possession_outcomes():
    out = run(p(0, A, 1, 40, 50), p(3, A, 1, 50, 60), p(6, A, 1, 60, 75), p(8, A, 1, 75, 85),
              ev(10, A, "shot", 1, A, x=88, shot_xg=0.25), ev(12, B, "game_interruption", None, None))
    ph = segment.build_phases(out)
    assert list(ph["phase"]) == ["build_up", "finish"]
    assert ph["duration_s"].tolist() == [8.0, 4.0]          # finish ends at the ball-out row, not at the shot
    assert ph["possession_led_to_shot"].all() and ph["possession_xg"].tolist() == [0.25, 0.25]
    assert ph["phase_out"].tolist() == ["defending_build_up", "low_block"]
    assert ph["next_phase"].iloc[0] == "finish"


def test_smoothing_merges_a_one_event_flicker():
    rows = [p(0, A, 1, 40, 50), p(3, A, 1, 50, 60), p(6, A, 1, 60, 90), p(8, A, 1, 90, 60),   # 1 finish row (box)
            p(11, A, 1, 60, 55), p(14, A, 1, 55, 50)]
    raw = run(*rows)
    assert labels(raw) == ["build_up", "build_up", "build_up", "finish", "build_up", "build_up"]
    sm = run(*rows, smooth=True)
    assert set(labels(sm)) == {"build_up"} and int(sm["smoothed"].sum()) == 1
    assert sm["phase_index"].nunique() == 1


def test_long_ball_after_a_slow_restart_is_direct():
    # short free kick, then a 38 m ball 5.1 s later: only 1 pass before it, so not settled (time ignored)
    out = run(ev(0, A, "free_kick", 1, A, x=27, ex=23, accurate=True), p(5.1, A, 1, 23, 58))
    assert labels(out) == ["set_play", "direct"]
    old = run(ev(0, A, "free_kick", 1, A, x=27, ex=23, accurate=True), p(5.1, A, 1, 23, 58),
              direct_lookback_uses_time=True)
    assert labels(old) == ["set_play", "build_up"]


def test_brief_final_third_visit_stays_build_up():
    # one touch in the final third, then straight back out: not finish
    out = run(p(0, A, 1, 40, 50), p(3, A, 1, 50, 60), p(6, A, 1, 60, 75), p(8, A, 1, 75, 55), p(11, A, 1, 55, 50))
    assert set(labels(out)) == {"build_up"}
    old = run(p(0, A, 1, 40, 50), p(3, A, 1, 50, 60), p(6, A, 1, 60, 75), p(8, A, 1, 75, 55), p(11, A, 1, 55, 50),
              finish_rule="held")
    assert labels(old)[3] == "finish"


def test_a_short_visit_into_the_box_is_finish():
    out = run(p(0, A, 1, 40, 50), p(3, A, 1, 50, 60), p(6, A, 1, 60, 70), p(7, A, 1, 70, 90), p(8, A, 1, 90, 60))
    assert labels(out) == ["build_up", "build_up", "build_up", "finish", "finish"]



def test_final_labels_smooths_by_default_and_can_switch_off():
    rows = [p(0, A, 1, 40, 50), p(3, A, 1, 50, 60), p(6, A, 1, 60, 90), p(8, A, 1, 90, 60),
            p(11, A, 1, 60, 55), p(14, A, 1, 55, 50)]
    df = pd.DataFrame(rows)
    df["event_id"] = range(1, len(df) + 1)
    assert set(labels(segment.final_labels(df))) == {"build_up"}
    assert "finish" in labels(segment.final_labels(df, {"smoothing": False}))


def test_goal_kick_outside_any_possession_is_the_kickers_set_play():
    # Wyscout left the goal kick and the header battle outside any possession; B wins it and keeps the ball
    rows = [ev(0, A, "goal_kick", None, None, x=5, ex=60, accurate=True),
            ev(3, A, "duel", None, None, x=60, tags=("aerial_duel",)),
            ev(3, B, "duel", None, None, x=40, tags=("aerial_duel",)),
            p(4, B, 7, 42, 60), p(5, B, 7, 60, 75)]
    out = run(*rows)
    assert labels(out)[:3] == ["set_play"] * 3
    assert list(out["team_in_possession_id"][:3]) == [A] * 3
    assert list(out["side"][:3]) == ["in", "in", "out"]


def test_fast_build_phases_matches_reference():
    rows = [p(0, A, 1, 40, 50), p(3, A, 1, 50, 60), p(6, A, 1, 60, 90), p(8, A, 1, 90, 60),
            ev(9, B, "interception", 2, B, x=40, tags=("recovery",)), p(10, B, 2, 40, 60), p(12, B, 2, 60, 75),
            ev(13, A, "game_interruption", None, None), ev(20, A, "throw_in", 3, A, x=30, ex=40, accurate=True),
            p(22, A, 3, 40, 45)]
    for smooth in (False, True):
        out = run(*rows, smooth=smooth)
        pd.testing.assert_frame_equal(segment.build_phases(out), segment.build_phases_v1(out), check_dtype=False)
