"""Tests on made-up matches where we know each team's true strength.

Run with:  python -m pytest ratings
"""
import numpy as np
import pandas as pd

from ratings import base
from ratings.models import elo


def make_fake_matches(n_teams=24, seasons=3, seed=0):
    """Play a random schedule where team `t` has true strength skill[t]. Returns (matches, skill)."""
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, 0.45, n_teams)

    rows = []
    match_id = 0
    for year in range(2020, 2020 + seasons):
        season_start = pd.Timestamp(f"{year}-08-20")
        for week in range(14):
            order = rng.permutation(n_teams)
            for home, away in zip(order[::2], order[1::2]):
                # Stronger teams score more and concede less; the home team gets a small boost.
                home_rate = np.exp(0.5 + skill[home] - 0.5 * skill[away])
                away_rate = np.exp(0.25 + skill[away] - 0.5 * skill[home])
                rows.append((match_id, year, season_start + pd.Timedelta(days=7 * week), home, away,
                             rng.poisson(home_rate), rng.poisson(away_rate), np.nan, np.nan))
                match_id += 1

    columns = ["match_id", "year", "date", "home", "away", "hg", "ag", "hxg", "axg"]
    return pd.DataFrame(rows, columns=columns), skill


def correlation_with_true_skill(model, matches, skill):
    """Run the model, then see how closely its team ratings follow the true skill."""
    base.walk_forward(model, matches)
    estimated = [model["ratings"].get(team, 1500.0) for team in range(len(skill))]
    return np.corrcoef(estimated, skill)[0, 1]


def test_models_recover_strength():
    matches, skill = make_fake_matches()
    models = [elo.new_model(mov="sqrt"), elo.new_model(mov="none")]
    for model in models:
        assert correlation_with_true_skill(model, matches, skill) > 0.6, model["name"]


def test_first_gap_uses_only_home_advantage():
    """Before any match is played, the gap should just be the home advantage (no look-ahead)."""
    matches, _ = make_fake_matches(seasons=1)
    predictions = base.walk_forward(elo.new_model(), matches)
    assert predictions["gap"].iloc[0] == elo.new_model()["hfa"]


def test_probabilities_sum_to_one_and_rise_with_gap():
    matches, _ = make_fake_matches(seasons=2)
    predictions = base.walk_forward(elo.new_model(), matches)
    mapper = base.fit_outcome_mapper(predictions["gap"], predictions["hg"], predictions["ag"])

    probs = base.outcome_probs(mapper, np.array([-200.0, 0.0, 200.0]))
    assert np.allclose(probs.sum(axis=1), 1)
    assert probs[0, 0] < probs[1, 0] < probs[2, 0]  # P(home win) rises with the gap
    assert mapper["slope"] > 0
