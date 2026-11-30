import numpy as np
import pandas as pd
import pytest

from possession_team_strength_adjustment import poisson_rate_model as prm
from synthetic import simulate_history


@pytest.fixture(scope="module")
def panel():
    frame, _ = simulate_history(n_players=24, matches_per_season=14, years=(2022, 2023, 2024, 2025), seed=45)
    return frame


@pytest.mark.parametrize("basis", ["exponent", "spline"])
def test_fit_predicts_counts_preserves_zeros_and_reference_game_gets_factor_one(panel, basis):
    train, future = panel[panel.year.lt(2024)], panel[panel.year.eq(2024)].copy()
    fitted = prm.fit(train, "interceptions", config=prm.Config(possession_basis=basis))
    assert all(bool(group) for group in fitted.groups.values())
    predicted = prm.predict_mean(future, "interceptions", fitted)
    assert np.isfinite(predicted).all() and predicted.gt(0).all()
    # predictions never read the outcome
    pd.testing.assert_series_equal(predicted, prm.predict_mean(future.assign(interceptions=9999), "interceptions", fitted))
    reference = future.assign(q_own=0.5, q_opp=0.5, opp_elo=fitted.transform.elo_center, venue_c=0.)
    factors = prm.adjustment_factors(reference, "interceptions", fitted)
    assert factors.supported.all() and factors.factor.eq(1).all()
    adjusted = prm.adjust(future, "interceptions", fitted)
    assert adjusted[future.interceptions.eq(0)].eq(0).all()


def test_exponent_is_a_single_bounded_stat_specific_coefficient():
    rng = np.random.default_rng(11)
    n = 6000
    p = rng.uniform(0.15, 0.85, n)
    frame = pd.DataFrame({"player_id": np.arange(n) % 32, "match_id": np.arange(n), "team_id": 1, "group": "CB",
                          "minutes": 90., "q_own": p, "q_opp": 1 - p, "own_elo": 1500., "opp_elo": 1500.,
                          "venue_c": 0., "interceptions": rng.poisson(3 * ((1 - p) / 0.5) ** 0.4)})
    fitted = prm.fit(frame, "interceptions")
    assert fitted.transform.names == ["log_exposure", "opponent_strength", "venue"]
    assert fitted.transform.exposure == "opponent"
    assert fitted.groups["CB"].coefficients[0] == pytest.approx(0.4, abs=0.07)
    upper = prm.fit(frame.assign(interceptions=rng.poisson(3 * ((1 - p) / 0.5) ** 2)), "interceptions")
    assert upper.groups["CB"].coefficients[0] <= 1
    attacking = prm.fit(frame.assign(passes=rng.poisson(20 * (p / 0.5) ** 0.6)), "passes")
    assert attacking.transform.exposure == "own"
    assert attacking.groups["CB"].coefficients[0] == pytest.approx(0.6, abs=0.07)
    with pytest.raises(ValueError, match="no justified exposure"):
        prm.fit(frame.assign(recoveries=1.0), "recoveries", config=prm.Config(possession_basis="exponent"))


def test_own_elo_is_ignored(panel):
    train = panel[panel.year.lt(2024)]
    fitted = prm.fit(train, "interceptions")
    assert "own_strength" not in fitted.transform.names
    shuffled = train.assign(own_elo=np.random.default_rng(0).permutation(train.own_elo.to_numpy()))
    pd.testing.assert_series_equal(prm.adjustment_factors(train, "interceptions", fitted).factor,
                                   prm.adjustment_factors(shuffled, "interceptions", fitted).factor)


def test_training_only_transform_and_save_load_round_trip(panel, tmp_path):
    train, future = panel[panel.year.lt(2024)], panel[panel.year.eq(2024)]
    fitted = prm.fit(train, "interceptions", config=prm.Config(possession_basis="spline"))
    before = (fitted.transform.knots.copy(), fitted.transform.elo_center)
    prm.predict_mean(future.assign(q_own=0.9, q_opp=0.1, opp_elo=2000), "interceptions", fitted)
    assert before == (fitted.transform.knots, fitted.transform.elo_center)
    path = tmp_path / "model.json"
    prm.save_fit(fitted, path)
    loaded = prm.load_fit(path)
    pd.testing.assert_series_equal(prm.predict_mean(future, "interceptions", fitted),
                                   prm.predict_mean(future, "interceptions", loaded))
    pd.testing.assert_frame_equal(prm.adjustment_factors(future, "interceptions", fitted),
                                  prm.adjustment_factors(future, "interceptions", loaded))


def test_tuning_picks_lowest_validation_deviance_without_refitting_on_validation(panel):
    train, validation = panel[panel.year.lt(2024)], panel[panel.year.eq(2024)]
    tuned = prm.fit(train, "interceptions", validation_df=validation)
    scores = tuned.selection["scores"]
    assert tuned.selection["chosen_candidate"] == min(scores, key=lambda r: r["poisson_deviance"])["candidate"]
    refit = prm.fit_model(train, "interceptions", tuned.config)
    for group in tuned.groups:
        np.testing.assert_allclose(tuned.groups[group].coefficients, refit.groups[group].coefficients)
    with pytest.raises(ValueError, match="OR"):
        prm.fit(train, "interceptions", config=prm.Config(), validation_df=validation)


def test_sparse_groups_invalid_context_and_missing_outcomes_fall_back_to_raw(panel):
    train = panel[panel.year.lt(2024)]
    fitted = prm.fit(train, "interceptions", config=prm.Config(min_events=1e9))
    diagnostic = prm.adjustment_factors(train, "interceptions", fitted)
    assert diagnostic.factor.eq(1).all() and diagnostic.fallback_reason.eq("insufficient_events").all()
    pd.testing.assert_series_equal(prm.adjust(train, "interceptions", fitted), train.interceptions, check_names=False)
    fitted = prm.fit(train, "interceptions")
    invalid = train.iloc[:3].copy()
    invalid.loc[invalid.index[0], "q_own"] = np.nan
    invalid.loc[invalid.index[1], "interceptions"] = np.nan
    diagnostic = prm.adjustment_factors(invalid, "interceptions", fitted)
    assert diagnostic.fallback_reason.iloc[0] == "invalid_context" and diagnostic.factor.iloc[0] == 1
    assert np.isnan(prm.adjust(invalid, "interceptions", fitted).iloc[1])
    outside = train.iloc[:1].assign(opp_elo=train.opp_elo.max() + 500)
    assert prm.adjustment_factors(outside, "interceptions", fitted).fallback_reason.iloc[0] == "outside_training_range"


def test_factors_are_clipped_to_bounds(panel):
    train = panel[panel.year.lt(2024)]
    fitted = prm.fit(train, "interceptions", config=prm.Config(factor_bounds=(0.99, 1.01)))
    factors = prm.adjustment_factors(train, "interceptions", fitted)
    assert factors.factor.between(0.99, 1.01).all() and factors.clipped.any()
