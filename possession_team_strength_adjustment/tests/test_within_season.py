import json

import numpy as np
import pandas as pd

from possession_team_strength_adjustment import stats, within_season as ws
from synthetic import simulate_history


def _table():
    frame, _ = simulate_history(n_players=40, matches_per_season=10, years=(2022, 2023), seed=3)
    # player 0 keeps only 6 games in 2022, so that player-season must be left out
    short = frame[(frame.player_id == 0) & (frame.year == 2022)].index[6:]
    return frame.drop(short)


def test_cohort_keeps_only_player_seasons_with_enough_games():
    cohort = ws.build_cohort(_table(), min_games=7, years=(2022, 2023))
    games = cohort.groupby("player_season").match_id.nunique()
    assert games.min() >= 7 and "0_2022" not in games.index and "0_2023" in games.index
    assert cohort.groupby("player_season").main_group.nunique().eq(1).all()


def test_split_keeps_team_seasons_and_player_seasons_whole_and_is_reproducible():
    cohort = ws.build_cohort(_table(), min_games=7, years=(2022, 2023))
    shares = {"fit": 0.5, "validation": 0.25, "test": 0.25}
    parts = ws.split_player_seasons(cohort, shares=shares)
    check = ws.check_split(parts)
    assert not check["team_or_player_season_overlap"]
    assert sum(check["rows"].values()) == len(cohort)
    again = ws.split_player_seasons(cohort, shares=shares)
    for name in parts:
        pd.testing.assert_frame_equal(parts[name], again[name])


def test_validation_choice_needs_a_one_percent_gain():
    scores = pd.DataFrame({"method": ["raw", "poisson_rate"], "poisson_deviance": [1.0, 0.995]})
    assert ws.select_method(scores) == "raw"
    scores.loc[1, "poisson_deviance"] = 0.98
    assert ws.select_method(scores) == "poisson_rate"


def test_combined_formulas_only_use_known_stats():
    for name, terms in stats.COMBINED.items():
        assert all(stat in stats.STATS for _, stat in terms), name
    frame = pd.DataFrame({"passes": [10.0], "successful_passes": [7.0]})
    assert stats.combine(frame, "failed_passes").iloc[0] == 3


def test_end_to_end_base_stats_adjusted_table_and_combined_stats(tmp_path):
    frame, _ = simulate_history(n_players=48, matches_per_season=10, years=(2022, 2023), seed=8,
                                schedule="rotating")
    rng = np.random.default_rng(0)
    frame["passes"] = frame.interceptions * 4 + rng.poisson(20, len(frame))
    frame["successful_passes"] = rng.binomial(frame.passes.astype(int), 0.8).astype(float)
    frame["pressing_duels_won"] = 0.0
    base = ["passes", "successful_passes", "pressing_duels_won"]
    count_root, table_path = tmp_path / "count", tmp_path / "adjusted.parquet"
    ws.run_count_models(frame, "female", stats=base, output_root=count_root, n_boot=20)
    ws.run_accuracy_models(frame, "female", stats=base, count_root=count_root, accuracy_root=tmp_path / "accuracy",
                           n_boot=20, output_path=table_path)
    root = count_root / "female"
    skipped = json.loads((root / "pressing_duels_won" / "report.json").read_text())
    assert skipped["status"].startswith("not adjusted")
    adjusted = pd.read_parquet(table_path)
    assert len(adjusted) == len(frame) and adjusted.in_cohort.any()
    np.testing.assert_allclose(adjusted.failed_passes_adj, adjusted.passes_adj - adjusted.successful_passes_adj,
                               rtol=1e-5, atol=1e-4)
    # parts never exceed their whole, so the rebuilt difference is never negative
    assert (adjusted.successful_passes_adj <= adjusted.passes_adj + 1e-9).all()
    assert adjusted.failed_passes_adj.ge(0).all()
    np.testing.assert_allclose(adjusted.pressing_duels_won_adj, adjusted.pressing_duels_won)
    assert (root / "failed_passes" / "report.json").exists()
    heldout, consistency, status = ws.summarize("female", count_root)
    assert status.loc["failed_passes", "kind"] == "combined"
    assert {"passes", "failed_passes"} <= set(heldout.index)
    checks, by_possession = ws.compare_fixed_possession(frame, "female", stats=["passes"], adjusted=adjusted)
    assert set(checks.method) == {"raw", "fixed_50_50", "adjusted"}
    assert set(by_possession.method) == {"raw", "fixed_50_50", "adjusted"} and by_possession.per90.gt(0).all()


def test_cohort_min_minutes_drops_short_games_and_counts_only_long_games():
    table = _table()
    table.loc[table.index[::3], "minutes"] = 30.0
    cohort = ws.build_cohort(table, min_games=7, years=(2022, 2023), min_minutes=45)
    assert cohort.minutes.ge(45).all()
    long_games = table[table.minutes >= 45].groupby(["player_id", "year"]).match_id.nunique()
    assert cohort.groupby(["player_id", "year"]).ngroups == int((long_games >= 7).sum())
    # 45 minutes is the default; a lower threshold keeps at least as many rows
    assert len(ws.build_cohort(table, min_games=7, years=(2022, 2023))) == len(cohort)
    assert len(ws.build_cohort(table, min_games=7, years=(2022, 2023), min_minutes=15)) >= len(cohort)
