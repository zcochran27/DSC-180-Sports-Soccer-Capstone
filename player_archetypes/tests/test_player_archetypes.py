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
    X, blocks, rows, few = features.feature_table(p, data["cluster_definitions"], "female", GROUP, "shares")
    assert np.allclose(X[blocks["volume"]].sum(axis=1), 1)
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
    X, _, rows, _ = features.feature_table(p, data["cluster_definitions"], "female", GROUP, "per90")
    assert np.isclose(X.loc[rows.player_id == 1, "volume:pass"].iloc[0], 50 / 135 * 90)


def test_standardize_and_block_weights():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(3, 2, size=(500, 6)), columns=list("abcdef"))
    X["f"] = 1.0                                         # no spread -> 0
    blocks = {"one": ["a"], "four": ["b", "c", "d", "e"], "const": ["f"]}
    Z = features.standardize(X, blocks)
    assert np.allclose(Z[list("abcde")].mean(), 0) and np.allclose(Z[list("abcde")].std(ddof=0), 1)
    assert np.allclose(Z["f"], 0)
    W = features.standardize(X, blocks, "bw")
    # every block 1/3 of the weight: column variance = (1/3) / columns in block
    assert np.allclose(W["a"].var(ddof=0), 1 / 3) and np.allclose(W[["b", "c", "d", "e"]].var(ddof=0), 1 / 12)
    old_style = features.standardize(X, blocks, True)
    assert np.allclose(old_style, W)


def test_volume_weighting_gives_volume_half_the_variance():
    rng = np.random.default_rng(1)
    blocks = {"volume": [f"v{i}" for i in range(5)]}
    for t, p in zip(features.EVENT_TYPES, [2, 12, 3, 16, 16]):
        blocks[t] = [f"{t}{i}" for i in range(p)]
    cols = [c for b in blocks.values() for c in b]
    X = pd.DataFrame(rng.normal(size=(400, len(cols))), columns=cols)
    var = features.standardize(X, blocks, "vw").var(ddof=0)
    total = var.sum()
    assert np.isclose(var[blocks["volume"]].sum() / total, 0.5)
    for t in features.EVENT_TYPES:
        assert np.isclose(var[blocks[t]].sum() / total, 0.1)


def test_bw_labels_equal_plain_block_division():
    """'bw' is the old 1/sqrt(columns) weighting up to one common factor, so K-means labels are the same."""
    X, _ = make_blobs(n_samples=400, centers=3, n_features=6, random_state=5)
    X = pd.DataFrame(X, columns=list("abcdef"))
    blocks = {"one": ["a"], "two": ["b", "c"], "three": ["d", "e", "f"]}
    Z = (X - X.mean()) / X.std(ddof=0)
    old = Z.copy()
    for cols in blocks.values():
        old[cols] = old[cols] / np.sqrt(len(cols))
    new = features.standardize(X, blocks, "bw")
    assert np.allclose(new.to_numpy(), old.to_numpy() * np.sqrt(1 / 3))
    assert adjusted_rand_score(archetypes.fit_labels(old.to_numpy(), 3)[1],
                               archetypes.fit_labels(new.to_numpy(), 3)[1]) == 1.0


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


def test_membership_matrix_blocks_and_position_weights():
    rng = np.random.default_rng(4)
    sub = {t: {"labels": rng.integers(0, 3, 50), "k": 3, "soft": rng.dirichlet(np.ones(3), 50)}
           for t in features.EVENT_TYPES}
    M = archetypes.membership_matrix(sub)
    assert M.shape == (50, 15) and np.allclose(M.sum(axis=1), len(features.EVENT_TYPES))
    w = features.POSITION_WEIGHTS["Center Backs"]
    W = archetypes.membership_matrix(sub, w)
    total = W.var(axis=0).sum()
    for j, t in enumerate(features.EVENT_TYPES):
        block = slice(3 * j, 3 * j + 3)
        assert np.allclose(W[:, block].mean(axis=0), 0)
        assert np.isclose(W[:, block].var(axis=0).sum() / total, w[t])


def test_position_weights_rows_sum_to_one():
    for group in player_data.GROUPS:
        assert np.isclose(sum(features.POSITION_WEIGHTS[group].values()), 1)


def toy_blocks():
    blocks = {"volume": [f"volume:{features.SHORT[t]}" for t in features.EVENT_TYPES]}
    for t, p in zip(features.EVENT_TYPES, [2, 12, 3, 16, 16]):
        blocks[t] = [features.cluster_column(t, i) for i in range(p)]
    cols = [c for b in blocks.values() for c in b]
    X = pd.DataFrame(np.random.default_rng(1).normal(size=(400, len(cols))), columns=cols)
    return X, blocks


def test_vw20_volume_share():
    X, blocks = toy_blocks()
    var = features.standardize(X, blocks, "vw20", features.POSITION_WEIGHTS["Center Backs"]).var(ddof=0)
    share = var / var.sum()
    assert np.isclose(share[blocks["volume"]].sum(), 0.2)
    assert np.isclose(share[blocks["pass"]].sum(), 0.35 * 0.8)


def test_vw33_pw_variance_shares_center_backs():
    X, blocks = toy_blocks()
    w = features.POSITION_WEIGHTS["Center Backs"]
    var = features.standardize(X, blocks, "vw33", w).var(ddof=0)
    share = var / var.sum()
    assert np.isclose(share[blocks["volume"]].sum(), 1 / 3)
    assert np.isclose(share["volume:pass"], 0.35 / 3)
    assert np.isclose(share[blocks["pass"]].sum(), 0.35 * 2 / 3)
    assert np.isclose(share[blocks["offensive_duel"]].sum(), 0.05 * 2 / 3)


def test_raw_pw_keeps_volume_share_by_column_count():
    X, blocks = toy_blocks()
    w = features.POSITION_WEIGHTS["Wingers"]
    var = features.standardize(X, blocks, "raw", w).var(ddof=0)
    share = var / var.sum()
    v = 5 / X.shape[1]
    assert np.isclose(share[blocks["volume"]].sum(), v)
    assert np.isclose(share[blocks["offensive_duel"]].sum(), (1 - v) * 0.25)


def test_unweighted_tags_unchanged():
    X, blocks = toy_blocks()
    vw = features.standardize(X, blocks, "vw").var(ddof=0)
    assert np.isclose(vw[blocks["volume"]].sum() / vw.sum(), 0.5)
    assert np.allclose(features.standardize(X, blocks, "raw"), (X - X.mean()) / X.std(ddof=0))
    assert len(features.TAGS) == 20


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


def test_interpretability_scores():
    Z = pd.DataFrame({"volume:shot": [2.0, 2.0, -2.0, -2.0], "pass:z0s0": [0.1, 0.1, -0.1, -0.1],
                      "shot:c0": [0.0, 0.0, 0.0, 0.0]})
    out = archetypes.interpretability(Z, np.array([0, 0, 1, 1]))
    assert np.isclose(out["top3_z"], (2 + 0.1 + 0) / 3)
    assert out["weak_archetypes"] == 0 and out["k"] == 2
    assert np.isclose(out["volume_in_top3"], 1 / 3)
    assert archetypes.interpretability(Z, np.zeros(4, dtype=int)) is None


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
