import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from possession_team_strength_adjustment import accuracy_model as acm, poisson_rate_model as prm
from possession_team_strength_adjustment import within_season as ws
from synthetic import simulate_history

TRUE_OPP = -0.3       # log-odds of success per +100 opponent Elo


def _with_passes(frame, seed=0):
    rng = np.random.default_rng(seed)
    frame = frame.copy()
    frame["passes"] = (frame.interceptions * 3 + rng.poisson(25, len(frame))).astype(float)
    p = expit(1.3 + TRUE_OPP * (frame.opp_elo - 1500) / 100)
    frame["successful_passes"] = rng.binomial(frame.passes.astype(int), p).astype(float)
    return frame


@pytest.fixture(scope="module")
def panel():
    frame, _ = simulate_history(n_players=40, matches_per_season=14, years=(2022, 2023, 2024), seed=21,
                                schedule="rotating")
    return _with_passes(frame)


@pytest.fixture(scope="module")
def fitted(panel):
    return acm.fit(panel, "successful_passes", "passes", config=prm.Config(possession_basis="spline"))


def test_recovers_the_opponent_effect_on_accuracy(fitted):
    names = fitted.transform.names
    i = names.index("opponent_strength")
    for group in fitted.groups.values():
        assert group
        physical = group.coefficients[i] / fitted.transform.scales[i]
        assert physical == pytest.approx(TRUE_OPP, abs=0.08)


def test_adjusted_accuracy_stays_in_0_1_keeps_0_and_100_percent_and_respects_the_odds_bound(panel, fitted):
    rows = panel.copy()
    rows.loc[rows.index[:5], "successful_passes"] = 0.0
    rows.loc[rows.index[5:10], "successful_passes"] = rows.loc[rows.index[5:10], "passes"]
    adjusted = acm.adjust_accuracy(rows, "successful_passes", "passes", fitted)
    raw = rows.successful_passes / rows.passes
    assert adjusted.between(0, 1).all()
    np.testing.assert_allclose(adjusted.iloc[:10], raw.iloc[:10])
    odds = (adjusted / (1 - adjusted)) / (raw / (1 - raw))
    inside = raw.gt(0) & raw.lt(1)
    assert odds[inside].between(0.5 - 1e-9, 2 + 1e-9).all()
    # strong opponents lower raw accuracy, so their games are adjusted up (and weak ones down)
    strong = rows.opp_elo > rows.opp_elo.quantile(0.8)
    weak = rows.opp_elo < rows.opp_elo.quantile(0.2)
    assert odds[inside & strong].mean() > 1 > odds[inside & weak].mean()


def test_reference_game_is_unchanged_and_bad_rows_are_nan(panel, fitted):
    reference = panel.assign(q_own=0.5, q_opp=0.5, opp_elo=fitted.transform.elo_center, venue_c=0.)
    adjusted = acm.adjust_accuracy(reference, "successful_passes", "passes", fitted)
    np.testing.assert_allclose(adjusted, reference.successful_passes / reference.passes)
    broken = panel.iloc[:3].assign(successful_passes=[5.0, 1.0, 2.0], passes=[3.0, 0.0, np.nan])
    assert acm.adjust_accuracy(broken, "successful_passes", "passes", fitted).isna().all()


def test_save_and_load_round_trip(tmp_path, panel, fitted):
    path = tmp_path / "accuracy_model.json"
    acm.save_fit(fitted, path)
    again = acm.load_fit(path)
    assert again.whole == "passes"
    pd.testing.assert_series_equal(acm.adjust_accuracy(panel, "successful_passes", "passes", fitted),
                                   acm.adjust_accuracy(panel, "successful_passes", "passes", again))


def test_group_without_failures_gets_no_model(panel):
    rows = panel.assign(successful_passes=panel.passes)
    model = acm.fit(rows, "successful_passes", "passes", config=prm.Config(possession_basis="spline"))
    assert all(g.reason == "no_successes_or_no_failures" for g in model.groups.values())


def test_end_to_end_parts_never_exceed_wholes_and_wholes_keep_their_count_model(tmp_path):
    frame, _ = simulate_history(n_players=48, matches_per_season=10, years=(2022, 2023), seed=8,
                                schedule="rotating")
    frame = _with_passes(frame, seed=1)
    rng = np.random.default_rng(2)
    frame["shots"] = rng.poisson(1.5, len(frame)).astype(float) + frame.interceptions
    frame["shots_on_target"] = rng.binomial(frame.shots.astype(int), 0.45).astype(float)
    frame["goals"] = rng.binomial(frame.shots_on_target.astype(int), 0.3).astype(float)
    broken = frame.index[frame.shots_on_target.eq(0)][:3]
    frame.loc[broken, "goals"] = 1.0                    # raw goals > shots on target
    stats = ["passes", "successful_passes", "shots", "shots_on_target", "goals"]
    count_root, accuracy_root, table_path = tmp_path / "count", tmp_path / "accuracy", tmp_path / "adjusted.parquet"
    ws.run_count_models(frame, "female", stats=stats, output_root=count_root, n_boot=20)
    ws.run_accuracy_models(frame, "female", stats=stats, count_root=count_root, accuracy_root=accuracy_root,
                           n_boot=20, output_path=table_path)
    adjusted = pd.read_parquet(table_path)
    # wholes come straight from their count model
    rows = frame[frame.year.between(*ws.YEARS)]
    for whole in ["passes", "shots"]:
        expected = prm.adjust(rows, whole, prm.load_fit(count_root / "female" / whole / "poisson_rate_model.json"))
        np.testing.assert_allclose(adjusted[f"{whole}_adj"], expected.where(rows[whole].notna()).fillna(rows[whole]))
    ok = adjusted.goals_adj.notna()
    assert adjusted.loc[broken, "goals_adj"].isna().all() and ok.sum() == len(adjusted) - len(broken)
    assert (adjusted.successful_passes_adj <= adjusted.passes_adj + 1e-9).all()
    assert (adjusted.shots_on_target_adj <= adjusted.shots_adj + 1e-9).all()
    assert (adjusted.goals_adj[ok] <= adjusted.shots_on_target_adj[ok] + 1e-9).all()
    assert adjusted.successful_passes_acc_adj.dropna().between(0, 1).all()
    assert adjusted.failed_passes_adj.ge(0).all()
    np.testing.assert_allclose(adjusted.failed_passes_adj,
                               adjusted.passes_adj * (1 - adjusted.successful_passes_acc_adj.fillna(0)),
                               rtol=1e-6, atol=1e-6)
    assert adjusted.loc[adjusted.in_cohort, "minutes"].ge(ws.MIN_MINUTES).all()
    cohort = json.loads((accuracy_root / "female" / "cohort.json").read_text())
    assert cohort["min_minutes"] == 45
    report = json.loads((accuracy_root / "female" / "successful_passes" / "report.json").read_text())
    assert report["evaluated"] and report["status"] == "adjusted"
    assert report["chosen_config"]["factor_bounds"][1] == float("inf")          # odds ratio not clipped
    tables = ws.summarize_accuracy("female", accuracy_root)
    assert {"successful_passes", "shots_on_target", "goals"} <= set(tables["status"].index)
    assert set(tables["accuracy_checks"].method) == {"raw", "adjusted"}
    assert "gain_pct" in tables["accuracy_heldout"]


def test_uncapped_odds_ratio_is_not_clipped(panel):
    small = prm.Config(possession_basis="spline", factor_bounds=(0.99, 1.01))
    capped = acm.fit(panel, "successful_passes", "passes", config=small, odds_bounds=None)
    free = acm.fit(panel, "successful_passes", "passes", config=small)
    assert free.config.factor_bounds == acm.UNCAPPED
    r_capped, r_free = acm.odds_factors(panel, capped), acm.odds_factors(panel, free)
    assert r_capped.factor.between(0.99, 1.01).all()
    assert (r_free.factor.lt(0.99) | r_free.factor.gt(1.01)).any() and not r_free.clipped.any()
    adjusted = acm.adjust_accuracy(panel, "successful_passes", "passes", free)
    assert adjusted.dropna().between(0, 1).all()
