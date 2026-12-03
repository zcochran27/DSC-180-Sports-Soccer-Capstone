"""Hand-built event sequences with known answers + small synthetic model runs. Team 1 = home, team 2 = away;
every event location is in its own team's attacking frame (Wyscout convention)."""
import numpy as np
import pandas as pd
import pytest

from duel_outcome_prediction import config, model, phase_features, player_stats, sop


def events_frame(rows):
    cols = ["match_id", "event_id", "period_order", "ts", "team_id", "is_home", "loc_x", "loc_y", "phase",
            "team_in_possession_id"]
    return pd.DataFrame(rows, columns=cols)


EVENTS = events_frame([
    (1, 1, 1, 0.0, 1, True, 10, 50, "build_up", 1),
    (1, 2, 1, 20.0, 1, True, 30, 50, "build_up", 1),
    (1, 3, 1, 40.0, 2, False, 40, 50, "transition", 2),
    (1, 4, 1, 50.0, 1, True, 70, 50, "transition", 1),     # attacker row of the duel (same instant)
    (1, 5, 1, 50.0, 2, False, 30, 50, "transition", 2),    # defender row of the duel
    (1, 6, 1, 2690.0, 1, True, 50, 50, "chaotic", None),   # first-half stoppage
    (1, 7, 2, 2700.0, 2, False, 50, 50, "set_play", 2),    # second-half kick-off = second duel
])

DUELS = pd.DataFrame({
    "match_id": [1, 1], "period_order": [1, 2], "ts": [50.0, 2700.0],
    "x_raw": [30.0, 50.0], "y_raw": [50.0, 50.0], "def_is_home": [False, False],
    "def_team_id": [2, 2], "att_team_id": [1, 1],
})


def test_sop_known_values():
    f = sop.sop_features(EVENTS, DUELS).iloc[0]
    assert f["n_events_30s"] == 2 and f["n_events_60s"] == 3              # duel rows themselves are excluded
    assert f["dist_30s"] == pytest.approx(31.5 + 10.5)
    assert f["dist_60s"] == pytest.approx(21 + 31.5 + 10.5)
    # away defender: the ball went from fixed x 30 -> 70, toward the away goal -> negative
    assert f["delta_x_30s"] == pytest.approx(-42.0)
    assert f["delta_x_60s"] == pytest.approx(-63.0)
    assert f["n_events_ratio_30v60"] == pytest.approx((2 / 30) / (3 / 60))
    assert f["dist_ratio_30v60"] == pytest.approx(42 / 63)
    assert f["delta_x_diff_30v60"] == pytest.approx(21.0)


def test_sop_period_boundary_and_empty_window():
    f = sop.sop_features(EVENTS, DUELS).iloc[1]
    assert f["n_events_30s"] == 0 and f["n_events_60s"] == 0               # stoppage event is in the 1st half
    assert f["dist_30s"] == 0 and f["delta_x_30s"] == 0
    assert np.isnan(f["dist_ratio_30v60"]) and np.isnan(f["n_events_ratio_30v60"])


def test_phase_before_skips_the_duel_rows():
    labels = list(phase_features.phase_before(EVENTS, DUELS))
    assert labels[0] == "transition_def"     # event 3 (team 2 = defender had the ball), not the duel rows at 50 s
    assert labels[1] == "none"               # nothing earlier in the second half
    assert set(labels) <= set(config.PHASE_BEFORE_LEVELS)


def test_phase_before_no_team():
    ev = EVENTS.copy()
    duel = DUELS.iloc[[0]].assign(ts=2695.0)
    assert list(phase_features.phase_before(ev, duel)) == ["chaotic_none"]


def synthetic_duels(n=6000, n_matches=60, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 120, n)
    y = rng.uniform(0, 80, n)
    phase = rng.choice(config.PHASE_BEFORE_LEVELS, n)
    logits = np.c_[0.02 * x, 1.5 * np.isin(phase, ["transition_def", "direct_def"]), np.zeros(n)]
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    outcome = np.array([rng.choice(config.CLASSES, p=row) for row in p])
    duels = pd.DataFrame({
        "match_id": rng.integers(0, n_matches, n), "season_id": 1, "year": 2024,
        "def_event_id": np.arange(n), "att_event_id": np.arange(n) + n,
        "def_player_id": rng.integers(0, 30, n), "def_team_id": 2,
        "att_player_id": rng.integers(100, 130, n).astype(float), "att_team_id": 1,
        "group": "Center Backs", "att_group": "Wingers",
        "att_duel_type": rng.choice(["dribble", "offensive_duel"], n),
        "x": x, "y": y, "phase_before": pd.Categorical(phase, categories=config.PHASE_BEFORE_LEVELS),
        "dist_30s": rng.gamma(2, 20, n), "dist_ratio_30v60": rng.uniform(0, 1, n),
        "delta_x_30s": rng.normal(0, 15, n), "outcome": outcome,
    })
    return duels


FAST = {"n_estimators": 50, "num_leaves": 7, "min_child_samples": 20, "n_jobs": 1}


def test_predictions_symmetric_and_sum_to_one():
    duels = synthetic_duels()
    m = model.DuelOutcomeModel(lgbm_params=FAST).fit(duels)
    p = m.predict_proba(duels)
    mirrored = m.predict_proba(duels.assign(y=80 - duels["y"]))
    assert np.allclose(p.sum(axis=1), 1)
    assert np.allclose(p, mirrored)


def test_cross_fit_folds_share_no_matches():
    duels = synthetic_duels()
    oof, models = model.cross_fit(duels, n_folds=3, lgbm_params=FAST)
    assert len(models) == 3 and oof[model.PROB_COLUMNS].notna().all().all()
    assert (oof.groupby(duels["match_id"])["fold"].nunique() == 1).all()


def test_player_match_sums_match_duel_table():
    duels = synthetic_duels()
    rng = np.random.default_rng(1)
    probs = rng.dirichlet([1, 1, 1], len(duels))
    oof = pd.DataFrame(probs, columns=model.PROB_COLUMNS).assign(fold=0)
    table = player_stats.duel_expected(duels, oof)
    pm = player_stats.player_match(table)
    defenders = pm.loc[pm.team_id.eq(2)]
    attackers = pm.loc[pm.team_id.eq(1)]
    assert defenders["def_duels"].sum() == len(duels)
    assert defenders["x_recovered"].sum() == pytest.approx(probs[:, 1].sum())
    assert defenders["recovered"].sum() == (duels.outcome == "recovered").sum()
    assert attackers["att_duels"].sum() == len(duels)
    assert attackers["x_beat"].sum() == pytest.approx(probs[:, 0].sum())
    assert (attackers["dribble_duels"] + attackers["offduel_duels"]).sum() == len(duels)
    assert pm["beaten_above_expected"].sum() == pytest.approx((duels.outcome == "beat").sum() - probs[:, 0].sum())
    season = player_stats.player_season(pm)
    assert season["def_duels"].sum() == len(duels)
