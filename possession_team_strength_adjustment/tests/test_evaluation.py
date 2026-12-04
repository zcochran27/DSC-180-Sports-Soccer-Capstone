import numpy as np
import pandas as pd
import pytest

from possession_team_strength_adjustment import evaluation as ev
from synthetic import rate_recovery, simulate_history


def _with_seasons(frame):
    frame = frame.copy()
    frame["player_season"] = frame.player_id.astype(str) + "_" + frame.year.astype(str)
    frame["main_group"] = frame["group"]
    return frame


def test_prediction_scores_zero_counts_and_known_calibration():
    result = ev.score_predictions([0, 2], [1, 1])
    assert result["mae"] == 1 and result["total_calibration"] == 1
    assert result["poisson_deviance"] == pytest.approx(2 * np.log(2))
    for mean in [[0, 1], [np.nan, 1], [-1, 1]]:
        with pytest.raises(ValueError):
            ev.score_predictions([0, 2], mean)


def test_raw_and_model_are_scored_on_identical_cohort():
    rows = pd.DataFrame({"minutes": [90] * 4, "interceptions": [0, 1, np.nan, 2]})
    predictions = {"a": pd.Series([1., 1, 1, 1]), "b": pd.Series([1., np.nan, 1, 1])}
    assert ev.common_cohort(rows, "interceptions", predictions).tolist() == [True, False, False, True]
    assert ev.score_table(rows, "interceptions", predictions).n_rows.tolist() == [2, 2]
    with pytest.raises(ValueError, match="exactly match"):
        ev.common_cohort(rows, "interceptions", {"a": predictions["a"].iloc[::-1]})


def test_block_bootstrap_is_paired_and_reproducible():
    rows = pd.DataFrame({"team_season": np.repeat(["a", "b", "c"], 3), "minutes": 90, "interceptions": [1.0] * 9})
    baseline, candidate = pd.Series([3.0] * 9), pd.Series([1.0] * 9)
    a = ev.block_bootstrap_difference(rows, "interceptions", baseline, candidate, "team_season", n_boot=50)
    b = ev.block_bootstrap_difference(rows, "interceptions", baseline, candidate, "team_season", n_boot=50)
    assert a == b and a["n_blocks"] == 3 and a["difference"] < 0 and a["ci_upper"] < 0


def test_profile_predictor_uses_history_only_and_cold_starts_on_population():
    history, _ = simulate_history(n_players=16, matches_per_season=6, seed=77)
    train, future = history[history.year.eq(2023)], history[history.year.eq(2024)].copy()
    context = ev.fit_shared_context(train, "interceptions")
    raw = ev.fit_profile_predictor(train, "interceptions", train.interceptions, context)
    predicted = raw.predict_mean(future)
    pd.testing.assert_series_equal(predicted, raw.predict_mean(future.assign(interceptions=10000)))
    assert np.isfinite(predicted).all()
    with pytest.raises(ValueError, match="Every eligible"):
        ev.fit_profile_predictor(train, "interceptions", train.interceptions.where(train.index != train.index[0]),
                                 context)
    future["player_id"] += 10000
    assert raw.predict_mean(future).gt(0).all()


def test_heldout_predictions_never_use_the_target_games():
    history, _ = simulate_history(n_players=16, matches_per_season=8, years=(2023,), seed=5)
    rows = _with_seasons(history)
    context = ev.fit_shared_context(rows.assign(player_id=rows.player_season), "interceptions")
    first = ev.heldout_predictions(rows, "interceptions", {"raw": rows.interceptions}, context)["raw"]
    order = rows.sort_values(["player_season", "date_utc", "match_id"]).groupby("player_season").cumcount()
    odd = (order.reindex(rows.index) % 2).eq(1)
    changed = rows.interceptions.where(~odd, rows.interceptions + 5)     # change only the odd games
    second = ev.heldout_predictions(rows, "interceptions", {"raw": changed}, context)["raw"]
    pd.testing.assert_series_equal(first[odd], second[odd])             # odd games are predicted from even ones
    assert np.isfinite(first).all()


def test_consistency_metrics_raw_is_its_own_reference():
    history, _ = simulate_history(n_players=24, matches_per_season=12, years=(2023,), seed=9)
    rows = _with_seasons(history)
    counts = {"raw": rows.interceptions, "same": rows.interceptions.copy()}
    table = ev.consistency_metrics(rows, counts, "interceptions").set_index("method")
    assert table.loc["raw", "mass_ratio"] == 1 and table.loc["raw", "rank_corr_with_raw"] == pytest.approx(1)
    assert table.loc["same", "share_less_variable_than_raw"] == 0
    assert table.loc["raw", "split_half_r"] == pytest.approx(table.loc["same", "split_half_r"])


def test_simulation_has_known_zero_effect_and_nontrivial_opportunities():
    history, truth = simulate_history(n_players=16, matches_per_season=4, context_effect=False, seed=4)
    assert truth["coefficients"] == [0] * 5 and history.true_factor.eq(1).all()
    assert history.minutes.nunique() > 1 and history.interceptions.eq(0).any()
    recovered = rate_recovery(history.true_reference_rate, history.true_reference_rate)
    assert recovered["rmse"] == 0 and recovered["rank_correlation"] == 1


def test_fixed_possession_adjust_scales_by_the_exposure_share():
    rows = pd.DataFrame({"interceptions": [4.0, 4.0], "passes": [30.0, 30.0], "goals": [1.0, 1.0],
                         "q_own": [0.75, 0.25], "q_opp": [0.25, 0.75], "minutes": [90.0, 90.0]})
    np.testing.assert_allclose(ev.fixed_possession_adjust(rows, "interceptions"), [8.0, 4.0 * 0.5 / 0.75])
    np.testing.assert_allclose(ev.fixed_possession_adjust(rows, "passes"), [20.0, 60.0])
    np.testing.assert_allclose(ev.fixed_possession_adjust(rows, "goals"), [1.0, 1.0])   # no exposure


def test_per90_by_possession_pools_minutes():
    rows = pd.DataFrame({"q_own": [0.2, 0.25, 0.8], "minutes": [90.0, 45.0, 90.0]})
    table = ev.per90_by_possession(rows, {"raw": pd.Series([3.0, 0.0, 1.0])}, "x")
    assert table.per90.round(6).tolist() == [2.0, 1.0]
