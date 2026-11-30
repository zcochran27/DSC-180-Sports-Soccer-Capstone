import numpy as np
import pandas as pd
import pytest

from possession_team_strength_adjustment.rating_history import FixedEloConfig, attach_history, prematch_history


def fixtures():
    return pd.DataFrame({"match_id": [1, 2, 3, 4], "date_utc": ["2023-09-01", "2023-09-01", "2023-09-08", "2024-09-01"],
                         "year": [2023, 2023, 2023, 2024], "home_team_id": [10, 10, 10, 10],
                         "away_team_id": [20, 30, 20, 20], "home_score": [1., 0., 2., 1.],
                         "away_score": [0., 0., 0., 0.], "gender": ["female"] * 4})


def test_same_timestamp_uses_prior_ratings_and_game_counts():
    history, provenance = prematch_history(fixtures())
    assert history.home_team_elo.iloc[:2].tolist() == [1500, 1500]
    assert history.home_prior_matches.tolist() == [0, 0, 2, 3]
    assert provenance["parameter_selection"] == "declared_defaults_no_result_tuning"
    # Both deltas use the same 60-point home advantage, not the first game's updated rating.
    expected_score = 1 / (1 + 10 ** (-60 / 400))
    expected_rating = 1500 + 20 * ((1 - expected_score) + (0.5 - expected_score))
    assert history.home_team_elo.iloc[2] == pytest.approx(expected_rating)


def test_current_future_results_cannot_change_earlier_ratings():
    frame = fixtures()
    original, _ = prematch_history(frame)
    frame.loc[2:, "away_score"] = 9
    changed, _ = prematch_history(frame)
    pd.testing.assert_frame_equal(original.iloc[:3], changed.iloc[:3])
    assert changed.home_team_elo.iloc[3] != original.home_team_elo.iloc[3]


def test_simultaneous_update_is_independent_of_input_order():
    frame = fixtures()
    a, _ = prematch_history(frame)
    b, _ = prematch_history(frame.iloc[::-1])
    pd.testing.assert_frame_equal(a, b)


def test_invalid_scores_leave_a_visible_incomplete_history():
    frame = fixtures()
    frame.loc[0, "home_score"] = np.nan
    history, provenance = prematch_history(frame)
    assert not history.score_update_valid.iloc[0]
    assert history.home_prior_matches.iloc[2] == 1
    assert not history.home_history_complete.iloc[2]
    assert history.home_history_complete.iloc[1]  # no same-time result information
    assert provenance["invalid_scores"] == 1


def test_away_player_receives_opponent_history_correctly():
    history, _ = prematch_history(fixtures())
    raw = pd.DataFrame({"match_id": [3], "team_id": [20], "own_elo": [9999], "opp_elo": [-9999]})
    joined = attach_history(raw, history)
    assert joined.own_elo.iloc[0] == history.away_team_elo.iloc[2]
    assert joined.opp_elo.iloc[0] == history.home_team_elo.iloc[2]
    assert joined.own_elo_prior_matches.iloc[0] == 1
    assert joined.opp_elo_prior_matches.iloc[0] == 2


def test_rating_history_rejects_duplicate_or_nonchronological_season_labels():
    frame = fixtures()
    with pytest.raises(ValueError, match="unique matches"):
        prematch_history(pd.concat([frame, frame.iloc[[0]]]))
    frame.loc[3, "year"] = 2022
    with pytest.raises(ValueError, match="backwards"):
        prematch_history(frame)


def test_explicit_neutral_flag_removes_rating_home_advantage():
    frame = fixtures().iloc[[0]].assign(is_neutral=True)
    later = fixtures().iloc[[2]].copy()
    both = pd.concat([frame, later], ignore_index=True)
    history, _ = prematch_history(both)
    assert history.home_team_elo.iloc[1] == pytest.approx(1510)


def test_missing_source_season_does_not_skip_annual_carry():
    frame=fixtures().iloc[[0,3]].copy()
    frame['year']=[2017,2019]
    frame['date_utc']=['2017-09-01','2019-09-01']
    history,_=prematch_history(frame)
    first_delta=20*(1-1/(1+10**(-60/400)))
    assert history.home_team_elo.iloc[1]==pytest.approx(1500+0.75**2*first_delta)
