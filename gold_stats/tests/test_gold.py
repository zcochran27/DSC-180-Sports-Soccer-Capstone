"""Known-truth checks for the VAEP linear model and the gold-table helpers."""
import numpy as np
import pandas as pd

from gold_stats import gold_table, stat_list as sl, vaep_linear
from low_minute_player_analysis import rate_rebuild


def _synthetic(n=6000, effect_opp=-0.05, effect_q=0.4, seed=0):
    """VAEP per 90 = 0.3 + effect_q * (q - 0.5) + effect_opp * (opp_elo - 1500) / 100 + noise (one group)."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.3, 0.7, n)
    opp = rng.normal(1500, 80, n)
    minutes = rng.uniform(45, 90, n)
    rate = 0.3 + effect_q * (q - 0.5) + effect_opp * (opp - 1500) / 100 + rng.normal(0, 0.05, n)
    return pd.DataFrame({
        "match_id": np.arange(n) // 2, "player_id": np.arange(n) % 300, "team_id": np.arange(n) % 40,
        "group": "Wingers", "minutes": minutes, "q_own": q, "opp_elo": opp,
        "own_elo": rng.normal(1500, 80, n), "venue_c": rng.choice([-0.5, 0.5], n),
        "vaep": rate * minutes / 90})


def test_linear_model_removes_known_context():
    rows = _synthetic()
    fitted = vaep_linear.fit(rows, "vaep", 1e-4)
    adjusted = vaep_linear.adjust(rows, "vaep", fitted)
    rate = 90 * adjusted / rows.minutes
    # after adjustment the per 90 no longer moves with opponent Elo or possession
    assert abs(np.corrcoef(rate, rows.opp_elo)[0, 1]) < 0.03
    assert abs(np.corrcoef(rate, rows.q_own)[0, 1]) < 0.03
    # the adjusted mean is the reference-game rate (opponent at the Elo centre, 50% possession)
    center = fitted.transform.elo_center
    expected = 0.3 - 0.05 * (center - 1500) / 100
    assert abs(rate.mean() - expected) < 0.01


def test_reference_game_is_unchanged():
    rows = _synthetic()
    fitted = vaep_linear.fit(rows, "vaep", 1e-4)
    ref = rows.head(5).copy()
    ref["q_own"], ref["opp_elo"], ref["venue_c"] = 0.5, fitted.transform.elo_center, 0.0
    assert np.allclose(vaep_linear.adjust(ref, "vaep", fitted), ref["vaep"])


def test_negative_values_are_kept_and_missing_stays_missing():
    rows = _synthetic()
    fitted = vaep_linear.fit(rows, "vaep", 1e-4)
    rows.loc[:4, "vaep"] = -0.5
    rows.loc[5, "vaep"] = np.nan
    adjusted = vaep_linear.adjust(rows, "vaep", fitted)
    assert (adjusted[:5] < 0).all() and np.isnan(adjusted[5])


def test_combined_and_rates():
    p90 = pd.DataFrame({s: [1.0] for s in sl.ALL_STEMS})
    p90["xpass_completed"], p90["xpass_expected_completed"], p90["xpass_passes"] = 40.0, 38.0, 50.0
    full = gold_table.add_combined(p90)
    assert full["xpass_completed_above_expected"].iloc[0] == 2.0
    rates = rate_rebuild.rebuild_rates(full, sl.RATES, pd.Series([900.0]))
    assert np.isclose(rates["percent_xpass_completion_above_expected"].iloc[0], 4.0)
    # a denominator below the minimum gives NaN (1 shot per 90 over 90 minutes < 5 shots)
    assert np.isnan(rate_rebuild.rebuild_rates(full, sl.RATES, pd.Series([90.0]))["xg_per_shot"].iloc[0])
