"""Hand-built passes with known answers + a small synthetic model run."""
import numpy as np
import pandas as pd
import pytest

from pass_completion_prediction import config, model, pass_data, player_stats


def raw_passes():
    base = {"match_id": 1, "season_id": 1, "year": 2024, "player_id": 10, "team_id": 1, "opponent_team_id": 2,
            "position": "CB", "period_order": 1, "is_home": True, "x": 30.0, "y": 50.0, "end_x": 50.0,
            "end_y": 50.0, "pass_length": 21.0, "pass_angle": 0.0, "pass_height": None, "pass_accurate": True}
    base.update({t: False for t in config.TAGS})
    rows = [dict(base, event_id=1, ts=10.0),
            dict(base, event_id=2, ts=20.0, pass_height="blocked", pass_accurate=False),
            dict(base, event_id=3, ts=30.0, end_x=0.0, end_y=0.0),                 # zero end -> dropped
            dict(base, event_id=4, ts=40.0, position="xx"),                         # unknown position -> dropped
            dict(base, event_id=5, ts=50.0, position="GK", cross=True)]             # goalkeeper kept
    return pd.DataFrame(rows)


def test_clean_passes():
    df, drops = pass_data.clean_passes(raw_passes())
    assert list(df.event_id) == [1, 2, 5]
    assert drops["no_or_zero_end_location"] == 1 and drops["no_or_unknown_position"] == 1
    assert list(df.height.astype(str)) == ["ground", "high", "ground"]      # blocked -> high, NULL -> ground
    assert list(df.complete) == [1, 0, 1]
    assert df.loc[df.event_id.eq(5), "cross"].item() == 1


def test_features_passer_view():
    passes, _ = pass_data.clean_passes(raw_passes())
    events = pd.DataFrame({
        "match_id": 1, "event_id": [100, 1, 2, 5], "period_order": 1, "ts": [5.0, 10.0, 20.0, 50.0],
        "team_id": [2, 1, 1, 1], "is_home": [False, True, True, True], "loc_x": [80.0, 30.0, 30.0, 30.0],
        "loc_y": [50.0, 50.0, 50.0, 50.0], "phase": ["build_up", "build_up", "build_up", "finish"],
        "team_in_possession_id": [2, 1, 1, 1]})
    out = pass_data.add_features(passes, events)
    first = out.loc[out.event_id.eq(1)].iloc[0]
    assert first["phase_before"] == "build_up_opp"           # event 100: the opponent had the ball
    assert first["n_events_30s"] == 1
    # opponent event at its own x 80 = home-frame x 20; pass from x 30 -> +10 toward the opponent goal (x 1.05)
    assert first["delta_x_30s"] == pytest.approx(10 * 1.05)
    assert out.loc[out.event_id.eq(2), "phase_before"].item() == "build_up_own"


def synthetic_passes(n=8000, n_matches=80, seed=0):
    rng = np.random.default_rng(seed)
    x, length = rng.uniform(0, 100, n), rng.gamma(2, 10, n)
    p = 1 / (1 + np.exp(-(2.5 - 0.06 * length - 0.01 * x)))
    df = pd.DataFrame({"match_id": rng.integers(0, n_matches, n), "season_id": 1, "year": 2024,
                       "event_id": np.arange(n), "player_id": rng.integers(0, 40, n), "team_id": rng.integers(1, 3, n),
                       "x": x, "y": rng.uniform(0, 100, n), "end_x": x + length * 0.5, "end_y": rng.uniform(0, 100, n),
                       "pass_length": length, "pass_angle": rng.uniform(-180, 180, n),
                       "height": pd.Categorical(rng.choice(config.HEIGHTS, n), categories=config.HEIGHTS),
                       "phase_before": pd.Categorical(rng.choice(config.PHASE_BEFORE_LEVELS, n),
                                                      categories=config.PHASE_BEFORE_LEVELS),
                       "dist_30s": rng.gamma(2, 20, n), "dist_ratio_30v60": rng.uniform(0, 1, n),
                       "delta_x_30s": rng.normal(0, 15, n), "complete": (rng.uniform(size=n) < p).astype(np.int8)})
    for tag in config.TAGS:
        df[tag] = rng.integers(0, 2, n).astype(np.int8)
    return df


FAST = {"n_estimators": 60, "num_leaves": 7, "min_child_samples": 20, "n_jobs": 1}


def test_cross_fit_and_player_sums():
    passes = synthetic_passes()
    oof, models = model.cross_fit(passes, n_folds=3, lgbm_params=FAST)
    assert oof["p_complete"].between(0, 1).all()
    assert (oof.groupby(passes["match_id"])["fold"].nunique() == 1).all()
    table = player_stats.pass_expected(passes, oof, tags=config.TAGS)
    pm = player_stats.player_match(table)
    assert pm["passes"].sum() == len(passes)
    assert pm["x_completed"].sum() == pytest.approx(oof["p_complete"].sum())
    assert pm["completed_above_expected"].sum() == pytest.approx(passes["complete"].sum() - oof["p_complete"].sum())
    season = player_stats.player_season(pm)
    assert season["passes"].sum() == len(passes)
    assert season["completion_pct"].between(0, 1).all()
