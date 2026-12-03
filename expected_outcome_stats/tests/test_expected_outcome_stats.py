import numpy as np
import pandas as pd
import pytest

from expected_outcome_stats import stats, store


def _totals(scope="player", **values):
    stems = stats.PLAYER_STEMS if scope == "player" else stats.TEAM_STEMS
    row = {f"total_{s}": 0.0 for s in stems}
    row.update({f"total_{k}": v for k, v in values.items()})
    return pd.DataFrame([row])


def test_percents_known_values():
    t = _totals(xpass_passes=40, xpass_completed=30, xpass_expected_completed=32, xpass_risky_passes=8,
                xpass_risky_completed=3, xpass_risky_expected_completed=2.5,
                xduel_def_duels=10, xduel_def_won=7, xduel_def_expected_won=6, xduel_def_beaten=3,
                xduel_def_expected_beaten=4)
    p = stats.percents(t).iloc[0]
    assert p["percent_xpass_completion"] == pytest.approx(75)
    assert p["percent_xpass_expected_completion"] == pytest.approx(80)
    assert p["percent_xpass_completion_above_expected"] == pytest.approx(-5)
    assert p["percent_xpass_mean_risk"] == pytest.approx(20)
    assert p["percent_xpass_risky_share"] == pytest.approx(20)
    assert p["percent_xpass_risky_completion_above_expected"] == pytest.approx(100 * (3 - 2.5) / 8)
    assert p["percent_xduel_def_won_above_expected"] == pytest.approx(10)
    assert p["percent_xduel_def_beaten_above_expected"] == pytest.approx(-10)
    assert np.isnan(p["percent_xduel_att_beat"])                  # no attacking duels -> NULL, not 0
    assert set(stats.PLAYER_PERCENTS) == {c[len("percent_"):] for c in p.index}


def test_team_percents_include_against():
    t = _totals("team", xpass_passes=10, xpass_completed=8, xpass_passes_against=20, xpass_completed_against=10,
                xpass_expected_completed_against=12)
    p = stats.percents(t, "team").iloc[0]
    assert p["percent_xpass_completion_against"] == pytest.approx(50)
    assert p["percent_xpass_completion_above_expected_against"] == pytest.approx(-10)
    assert set(stats.TEAM_PERCENTS) == {c[len("percent_"):] for c in p.index}


def test_complete_fills_every_row_and_per_90():
    rows = pd.DataFrame({"match_id": [1, 1], "player_id": [10, 11], "total_passes": [45.0, 9.0],
                         "average_passes": [45.0, 18.0]})          # exposures 1.0 and 0.5
    totals = _totals(xpass_passes=40, xpass_expected_completed=30).assign(match_id=1, player_id=10)
    out = store.complete(rows, totals, "player")
    assert list(out.columns) == ["match_id", "player_id"] + store.stat_columns("player")
    assert out.loc[0, "average_xpass_passes"] == pytest.approx(40)
    assert out.loc[1, "total_xpass_passes"] == 0                   # player without scored passes -> 0
    assert pd.isna(out.loc[1, "percent_xpass_completion"])
