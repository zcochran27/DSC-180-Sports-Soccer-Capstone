import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from player_archetypes import archetypes, features, player_data

GROUP = "Center Backs"


def toy_definitions():
    rows = []
    sizes = {"shot": 2, "pass": 6, "aerial_duel": 2, "defensive_duel": 3, "offensive_duel": 2}
    for event_type, k in sizes.items():
        for c in range(k):
            rows.append({"event_type": event_type, "position_group": GROUP, "cluster_number": c})
    out = pd.DataFrame(rows)
    out.insert(0, "cluster_id", np.arange(1, len(out) + 1))
    return out


def toy_data():
    """Two players, three matches. Player 1 plays match 2 half at CB, half (by events) at CM."""
    defs = toy_definitions()
    cid = lambda t, c: int(defs[(defs.event_type == t) & (defs.cluster_number == c)].cluster_id.iloc[0])
    cm_id = 999
    defs = pd.concat([defs, pd.DataFrame([{"cluster_id": cm_id, "event_type": "pass",
                                           "position_group": "Central Midfielders", "cluster_number": 0}])])
    counts = pd.DataFrame([
        # gender, player, year, match, cluster, n
        ("female", 1, 2023, 1, cid("pass", 0), 30), ("female", 1, 2023, 1, cid("shot", 1), 10),
        ("female", 1, 2023, 2, cid("pass", 1), 20), ("female", 1, 2023, 2, cm_id, 20),
        ("female", 2, 2023, 1, cid("pass", 2), 40), ("female", 2, 2023, 1, cid("defensive_duel", 2), 2),
        ("female", 2, 2023, 3, cid("aerial_duel", 0), 8),
    ], columns=["gender", "player_id", "year", "match_id", "cluster_id", "n"])
    minutes = pd.DataFrame({"player_id": [1, 1, 2, 2], "match_id": [1, 2, 1, 3], "minutes": [90.0, 90, 60, 90]})
    players = pd.DataFrame({"player_id": [1, 2], "name": ["A", "B"]})
    return {"cluster_counts": counts, "cluster_definitions": defs, "minutes": minutes, "players": players}


def test_minutes_split_by_event_share_and_sums_to_match_minutes():
    data = toy_data()
    p = player_data.build_profiles(data, min_minutes=0)
    rows = p["all_rows"].set_index(["player_id", "group"])
    assert rows.loc[(1, GROUP), "minutes"] == 90 + 45
    assert rows.loc[(1, "Central Midfielders"), "minutes"] == 45
    assert p["all_rows"]["minutes"].sum() == data["minutes"]["minutes"].sum()


def test_minimum_minutes_filter():
    p = player_data.build_profiles(toy_data(), min_minutes=140)
    assert set(zip(p["rows"].player_id, p["rows"].group)) == {(2, GROUP)}
    assert set(p["counts"].player_id) == {2}


def test_shares_sum_to_one_and_few_events_get_group_mean():
    data = toy_data()
    p = player_data.build_profiles(data, min_minutes=0)
    X, blocks, rows, few = features.feature_table(p, data["cluster_definitions"], "female", GROUP)
    for event_type in features.EVENT_TYPES:
        assert np.allclose(X[blocks[event_type]].sum(axis=1), 1)
    # player 2 has 2 defensive duels (< 5) -> the mean of the players with enough (player 1 has none -> uniform)
    assert few["defensive_duel"].all()
    assert np.allclose(X[blocks["defensive_duel"]].iloc[0], 1 / 3)
    # player 1: 50 CB passes (30 in cluster 0, 20 in cluster 1)
    assert np.allclose(X.loc[rows.player_id == 1, "pass:z0s0"], 0.6)


def test_per90_volume():
    data = toy_data()
    p = player_data.build_profiles(data, min_minutes=0)
    X, _, rows, _ = features.feature_table(p, data["cluster_definitions"], "female", GROUP)
    assert np.isclose(X.loc[rows.player_id == 1, "volume:pass"].iloc[0], 50 / 135 * 90)


def test_column_names_round_trip():
    for event_type, number in [("pass", 7), ("shot", 3), ("defensive_duel", 15)]:
        assert features.column_cluster(features.cluster_column(event_type, number)) == (event_type, number)


def test_kmeans_recovers_planted_clusters():
    X, truth = make_blobs(n_samples=600, centers=4, n_features=8, cluster_std=1.0, random_state=1)
    _, labels, soft = archetypes.fit_labels(X, 4)
    assert adjusted_rand_score(truth, labels) > 0.9
    assert np.allclose(soft.sum(axis=1), 1)
    assert (np.argmax(soft, axis=1) == labels).mean() > 0.95
    assert list(np.bincount(labels)) == sorted(np.bincount(labels), reverse=True)


def test_sweep_columns():
    X, _ = make_blobs(n_samples=300, centers=3, n_features=4, random_state=2)
    table = archetypes.sweep_k(X, ks=[2, 3, 4])
    assert {"k", "inertia", "silhouette", "stability", "min_share"} <= set(table.columns)
    assert archetypes.suggest_k(table) in (2, 3, 4)


def test_position_weights_rows_sum_to_one():
    for group in player_data.GROUPS:
        assert np.isclose(sum(features.POSITION_WEIGHTS[group].values()), 1)


def test_hand_picked_k_above_cap_is_refused():
    table = pd.DataFrame({"gender": ["female"] * 3, "group": [GROUP] * 3, "k": [2, 3, 4],
                          "inertia": [3.0, 2.0, 1.5], "stability": [0.9, 0.9, 0.9]})
    assert archetypes.chosen_k(table, ("x", GROUP), "female", GROUP, {("x", GROUP): 8}) == 8
    try:
        archetypes.chosen_k(table, ("x", GROUP), "female", GROUP, {("x", GROUP): 9})
        raise AssertionError("K = 9 should be refused")
    except ValueError:
        pass
    assert max(archetypes.KS) == 8


def test_pass_style_tags_cover_every_pass_cluster_and_directions_sum_to_100():
    from player_archetypes import cluster_dictionary as cd
    allowed = {"prog", "back", "side", "flank", "central", "switch", "cross"}
    for group in player_data.GROUPS:
        tags = cd.PASS_STYLE[group]
        assert len(tags) == 12
        for words in tags.values():
            w = set(words.split())
            assert w <= allowed and len(w & {"prog", "back", "side"}) == 1 and len(w & {"flank", "central"}) == 1
    cols = [f"pass:z{z}s{s}" for z in range(4) for s in range(3)]
    X = pd.DataFrame(np.random.default_rng(0).dirichlet(np.ones(12), 40), columns=cols)
    by, avg, diff = cd.style_summary(X, np.repeat([0, 1], 20), "Wingers")
    assert np.allclose(by[["progressive", "backward", "sideways"]].sum(axis=1), 100, atol=0.2)


def test_dimension_column_shares_center_backs():
    from player_archetypes import dimensions as dm
    blocks = {"volume": [], "defensive_duel": [f"def_duel:c{i}" for i in range(16)],
              "aerial_def": [f"aerial:c{i}" for i in range(3)],
              "offensive_duel": [f"off_duel:c{i}" for i in range(16)], "shot": ["shot:c0", "shot:c1"]}
    f = dm.SHOT_AERIAL_FACTOR
    d = dm.column_shares(blocks, "Center Backs", "defense")
    assert np.isclose(sum(d.values()), 1)
    assert np.isclose(d["volume:def_duel"], 0.2 * 0.25 / 0.45)                       # volume: no factor
    assert np.isclose(sum(d[c] for c in blocks["aerial_def"]), 0.8 * 0.20 * f / (0.20 * f + 0.25))
    o = dm.column_shares(blocks, "Center Backs", "offense")
    assert np.isclose(sum(o.values()), 1)
    assert np.isclose(o["volume:aerial_off"], 0.2 * 0.20 / 0.40)
    assert np.isclose(sum(o[c] for c in blocks["shot"]), 0.8 * 0.15 * f / (0.15 * f + 0.05))


def test_dimension_aerial_split_adds_up():
    from player_archetypes import dimensions as dm
    data = player_data.load_all()
    p = player_data.build_profiles(data)
    X, b, rows = dm.feature_table(p, data["cluster_definitions"], data["cluster_locations"], "female", GROUP,
                                  "offense")
    Xd, bd, _ = dm.feature_table(p, data["cluster_definitions"], data["cluster_locations"], "female", GROUP,
                                 "defense")
    total = rows["n_aerial_duel"].to_numpy() / rows["minutes"].to_numpy() * 90
    assert np.allclose(X["volume:aerial_off"] + Xd["volume:aerial_def"], total)
    assert np.allclose(Xd[bd["aerial_def"]].sum(axis=1), 1)


def test_passing_matrix_is_pass_volume_and_pass_clusters():
    from player_archetypes import dimensions as dm
    data = toy_data()
    p = player_data.build_profiles(data, min_minutes=0)
    Z, X, blocks, rows = dm.build_matrix(p, data["cluster_definitions"], None, "female", GROUP, "passing")
    assert list(X.columns) == ["volume:pass"] + [features.cluster_column("pass", i) for i in range(6)]
    assert Z.shape == X.shape and len(rows) == len(X)


# ---------- labelling new rows with the fitted archetypes (assign.py) ----------

def test_build_profiles_keeps_fit_years_by_default():
    data = toy_data()
    late = data["cluster_counts"].iloc[[0]].assign(year=2026, match_id=50)
    data["cluster_counts"] = pd.concat([data["cluster_counts"], late], ignore_index=True)
    data["minutes"] = pd.concat([data["minutes"], pd.DataFrame({"player_id": [1], "match_id": [50],
                                                                "minutes": [90.0]})])
    fit = player_data.build_profiles(data, min_minutes=0)
    every = player_data.build_profiles(data, min_minutes=0, years=None)
    assert 2026 not in set(fit["rows"]["year"]) and 2026 in set(every["rows"]["year"])


def test_share_block_fill_replaces_few_event_rows_only():
    data = toy_data()
    p = player_data.build_profiles(data, min_minutes=0)
    rows = player_data.group_rows(p, "female", GROUP)
    defs = data["cluster_definitions"]
    plain, few = features.share_block(rows, p["counts"], defs, GROUP, "defensive_duel")
    filled, few2 = features.share_block(rows, p["counts"], defs, GROUP, "defensive_duel", fill=[0.5, 0.25, 0.25])
    assert few.equals(few2) if hasattr(few, "equals") else (few == few2).all()
    assert np.allclose(filled.to_numpy()[few], [0.5, 0.25, 0.25])
    assert np.allclose(filled.to_numpy()[~few], plain.to_numpy()[~few])


def test_memberships_with_fit_temperature_match_default():
    X, _ = make_blobs(n_samples=300, centers=3, random_state=0)
    model, _, soft = archetypes.fit_labels(X, 3)
    temp = archetypes.membership_temp(model, X)
    again = archetypes.memberships(model, X, temp)
    assert np.allclose(np.sort(soft, axis=1), np.sort(again, axis=1))


def test_merge_joins_archetypes_and_sums_memberships():
    final = archetypes.merge_map(4, {2: 0})
    assert final.tolist() == [0, 1, 0, 2]
    labels = np.array([0, 1, 2, 3, 2])
    soft = np.array([[.4, .1, .3, .2], [.1, .6, .2, .1], [.2, .1, .6, .1], [.1, .1, .1, .7], [.25, .25, .3, .2]])
    merged, msoft = archetypes.apply_merge(labels, soft, final)
    assert merged.tolist() == [0, 1, 0, 2, 0]
    assert np.allclose(msoft[:, 0], soft[:, 0] + soft[:, 2]) and np.allclose(msoft.sum(axis=1), 1)
    assert archetypes.merge_map(3, {}).tolist() == [0, 1, 2]
