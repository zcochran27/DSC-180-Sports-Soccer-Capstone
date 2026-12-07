"""Tests for the dashboard data export. The *_export tests read the files written by python -m dashboard.export
and are skipped when they are missing."""
import json

import numpy as np
import pandas as pd
import pytest

from dashboard import export, players, similarity
from dashboard import stat_groups as sg

DATA = export.OUT_DIR


def test_stat_config_is_consistent():
    sg.check()


def test_stat_names_are_gold_columns():
    # every stat is a final_ column the gold table writes (gold_stats/stat_list.py)
    from gold_stats import stat_list as sl
    stems = set(sl.ALL_STEMS) | set(sl.COMBINED)
    names = {f"{s}_p90" for s in stems} | {r["name"] for r in sl.RATES}
    missing = [s for s in sg.gold_inputs() if s not in names]
    assert not missing, missing


def test_percentile_of_ranks_and_ties():
    pool = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    p = players.percentile_of(pool, np.array([0.0, 2.0, 5.0, np.nan]))
    assert p[0] == 0 and p[2] == 100 and np.isnan(p[3])
    assert p[1] == pytest.approx(37.5)          # half of the tie counted


def test_lower_is_better_is_flipped():
    rows = pd.DataFrame({"gender": "female", "group": "Center Backs", "year": 2024, "minutes": 1000,
                         "percent_loss_rate_per_touch": [1.0, 2.0, 3.0], "vaep_p90": [1.0, 2.0, 3.0]})
    out = players.add_percentiles(rows, ["percent_loss_rate_per_touch", "vaep_p90"])
    assert out["pct_percent_loss_rate_per_touch"].iloc[0] > out["pct_percent_loss_rate_per_touch"].iloc[2]  # lowest = best
    assert out["pct_vaep_p90"].iloc[2] > out["pct_vaep_p90"].iloc[0]


def test_pool_excludes_2026_and_low_minutes():
    rows = pd.DataFrame({"gender": "male", "group": "Wingers", "year": [2026, 2024, 2024],
                         "minutes": [2000, 300, 1200], "vaep_p90": [9.0, 9.0, 1.0]})
    out = players.add_percentiles(rows, ["vaep_p90"])
    # only the 2024 / 1,200-minute row is in the pool, so the 9.0 rows sit above all of it
    assert out["pct_vaep_p90"].iloc[0] == 100


def test_category_score_is_weighted_mean():
    rows = pd.DataFrame({"group": ["Wingers", "Wingers", "GK"], "pct_a": [80.0, 80.0, 10.0],
                         "pct_b": [20.0, np.nan, 10.0]})
    weights = {"Wingers": {"Finishing": {"a": {"weight": 0.75}, "b": {"weight": 0.25}}}}
    out = players.add_category_scores(rows, weights)
    assert out[sg.score_column("Finishing")].iloc[0] == 65           # 0.75 x 80 + 0.25 x 20
    assert out[sg.score_column("Finishing")].iloc[1] == 80           # b missing: a carries the whole weight
    assert np.isnan(out[sg.score_column("Finishing")].iloc[2])       # keepers have no Finishing index


def test_tier_zero_stats_are_not_in_the_index():
    assert "percent_shots_on_target" not in sg.in_index("Center Backs", "Finishing")
    assert "percent_shots_on_target" in sg.CATEGORY_STATS["Center Backs"]["Finishing"]   # still on the profile

def test_derived_ratio_and_minimum():
    rows = pd.DataFrame({"minutes": [900.0, 90.0], "shots_on_target_p90": [1.0, 1.0], "shots_p90": [2.0, 2.0],
                         "successful_dribbles_p90": 1.0, "dribbles_p90": 2.0, "xpass_risky_passes_p90": 1.0,
                         "xpass_passes_p90": 4.0,
                         **{c: 1.0 for d in sg.DERIVED.values() for c in d["num"] + d["den"]
                            if c not in ("shots_on_target_p90", "shots_p90")}})
    out = players.add_derived(rows)
    assert out["percent_shots_on_target"].iloc[0] == 50          # 20 shots, 10 on target
    assert np.isnan(out["percent_shots_on_target"].iloc[1])       # 2 shots: below the 5-shot minimum
    shares = [f"percent_passing_share_{p}" for p in sg.PASS_PHASES]
    assert out[shares].iloc[0].sum() == pytest.approx(100)


def test_risk_score_is_100_minus_expected_success():
    rows = pd.DataFrame({"minutes": [900.0], **{c: 1.0 for d in sg.DERIVED.values() for c in d["num"] + d["den"]}})
    rows["xduel_dribbles_p90"], rows["xduel_dribble_expected_beat_p90"] = 2.0, 1.5     # 75% expected to beat
    out = players.add_derived(rows)
    assert out["percent_xduel_dribble_risk"].iloc[0] == pytest.approx(25)


def test_style_stats_are_not_scored():
    stats = sg.CATEGORY_STATS["Central Midfielders"]["Buildup"]
    assert "percent_xpass_mean_risk" in stats and "percent_xpass_mean_risk" not in sg.scored(stats)


def test_similarity_to_self_is_100():
    Z = np.random.default_rng(1).normal(size=(5, 4))
    s = similarity.similarity(Z, 2, d99_value=3.0)
    assert s[2] == 100 and (s >= 0).all() and (s <= 100).all()


def test_clean_conference():
    assert players.clean_conference("NCAA D1 Big Ten (W)") == "Big Ten"
    assert players.clean_conference(None) is None


def _load(name):
    path = DATA / name
    if not path.exists():
        pytest.skip(f"{name} not exported")
    return json.loads(path.read_text(encoding="utf-8"))


def test_players_export():
    meta = _load("meta.json")
    for g, n2026 in (("female", 6854), ("male", 4384)):
        p = _load(f"players_{g}.json")
        df = pd.DataFrame(p["rows"], columns=p["cols"])
        assert (df["year"] == meta["focus_year"]).sum() == n2026
        pct = df[[c for c in df.columns if c.startswith(("pct_", "score_", "raw_pct_", "raw_score_"))]].stack().dropna()
        assert {f"raw_{s}" for s in sg.STATS} <= set(df.columns)
        assert df[f"raw_{sg.score_column('Buildup')}"].notna().mean() > 0.95
        # raw and adjusted differ (the adjustment does something) but rank players similarly
        a, r = df["np_xg_p90"], df["raw_np_xg_p90"]
        assert (a != r).mean() > 0.5 and a.corr(r, method="spearman") > 0.7
        assert pct.between(0, 100).all()
        out = df[df["group"] != "GK"]
        assert out[sg.score_column("Buildup")].notna().mean() > 0.95
        assert df.loc[df["group"] == "GK", sg.score_column("Finishing")].isna().all()
        assert not df[["name", "team"]].isna().any().any()


def test_opponent_strength_export():
    for g in ("female", "male"):
        p = _load(f"players_{g}.json")
        df = pd.DataFrame(p["rows"], columns=p["cols"])
        assert df["opp_pct"].notna().all() and df["opp_pct"].between(0, 100).all()
        # a percentile of D1 teams: player-seasons spread across the scale, centred near the middle
        assert 35 < df["opp_pct"].median() < 65 and df["opp_pct"].quantile(0.9) - df["opp_pct"].quantile(0.1) > 30
        # teams in the same conference and season face similar schedules: opponent strength varies more between
        # conferences than within them
        within = df.groupby(["year", "conference"])["opp_pct"].std().mean()
        assert within < df["opp_pct"].std()


def test_events_export():
    e = _load("events_female_central-midfielders.json")
    share = np.array(e["share"], dtype=float)
    types = [c["type"] for c in e["clusters"]]
    n = np.array(e["n"])
    for k, t in enumerate(e["types"]):
        cols = [i for i, x in enumerate(types) if x == t]
        has = n[:, k] > 0
        assert np.allclose(share[has][:, cols].sum(axis=1), 1, atol=1e-3)
    assert set(e["arch_avg"]) == {"offense", "defense", "passing"}


def test_similarity_export_neighbours_share_archetypes():
    s = _load("similarity_female_center-backs.json")
    p = _load("players_female.json")
    df = pd.DataFrame(p["rows"], columns=p["cols"])
    df["key"] = df["player_id"].astype(int).astype(str) + "_" + df["year"].astype(int).astype(str)
    lab = df.set_index("key")["defense_archetype_id"]
    Z = np.array(s["defense"])
    keys = s["keys"]
    same = []
    for i in range(0, len(keys), max(1, len(keys) // 200)):
        sim = similarity.similarity(Z, i, s["d99"]["defense"])
        sim[i] = -1
        j = int(np.argmax(sim))
        if keys[i] in lab.index and keys[j] in lab.index:
            same.append(lab[keys[i]] == lab[keys[j]])
    assert np.mean(same) > 0.6          # the nearest player is usually in the same archetype


def test_archetype_panels_export():
    for g in ("female", "male"):
        for grp in ("center-backs", "wingers"):
            a = _load(f"archetypes_{g}_{grp}.json")
            assert set(a) == {"offense", "defense", "passing"}
            assert all(len(panel["archetypes"]) >= 2 for panel in a.values())
