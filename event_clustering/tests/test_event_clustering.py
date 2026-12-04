import numpy as np
import pandas as pd

from event_clustering import event_data, features, k_selection, side_handling, side_checks


def toy_passes():
    return pd.DataFrame({
        "position": ["RB", "LB", "RB", "CF", "RW"],
        "group": ["Outside Backs", "Outside Backs", "Outside Backs", "Center Forwards", "Wingers"],
        "x": [40.0, 40.0, 30.0, 60.0, 70.0], "y": [85.0, 15.0, 40.0, 80.0, 90.0],
        "end_x": [60.0, 60.0, 30.0, 70.0, 90.0], "end_y": [70.0, 30.0, 60.0, 90.0, 50.0],
        "pass_length": [25.0, 25.0, 14.0, 15.0, 45.0], "pass_angle": [-37.0, 37.0, 90.0, 45.0, -180.0],
        "is_high": [0, 0, 1, 0, 1],
    })


def test_flip_angle_keeps_180():
    assert list(side_handling.flip_angle([0, 90, -90, 180, -179])) == [0, -90, 90, 180, 179]


def test_mirror_role_flips_right_sided_flank_players_only():
    out = side_handling.mirror_role(toy_passes())
    # RB pass forward and toward the middle (y down) becomes the LB's mirror image
    assert out.loc[0, ["y", "end_y", "pass_angle"]].tolist() == [15.0, 30.0, 37.0]
    assert out.loc[0, ["y", "end_y", "pass_angle"]].tolist() == out.loc[1, ["y", "end_y", "pass_angle"]].tolist()
    assert out.loc[3, "y"] == 80.0                       # CF untouched
    assert out.loc[4, "pass_angle"] == 180.0             # -180 -> 180
    assert out["mirrored"].tolist() == [True, False, True, False, True]


def test_fold_uses_location_not_position():
    out = side_handling.fold(toy_passes())
    assert out["mirrored"].tolist() == [True, False, False, False, True]
    assert (out.loc[out["group"] != "Center Forwards", "y"] <= 50).all()


def test_height_and_zero_end_cleaning():
    raw = toy_passes().drop(columns=["group", "is_high"])
    raw["pass_height"] = [None, "high", "low", "blocked", None]
    extra = pd.DataFrame([
        {"position": "GK", "x": 5, "y": 50, "end_x": 30, "end_y": 50, "pass_length": 10, "pass_angle": 0},
        {"position": "LB", "x": 40, "y": 10, "end_x": 0, "end_y": 0, "pass_length": 10, "pass_angle": 0}])  # end (0,0)
    raw = pd.concat([raw, extra], ignore_index=True)
    clean, drops = event_data.clean_events(raw, "pass")
    assert drops["goalkeeper"] == 1 and drops["no_or_zero_end_location"] == 1 and drops["kept"] == 5
    assert clean["is_high"].tolist() == [0, 1, 0, 1, 0]


def test_pass_feature_scaling():
    X, info = features.build_features(toy_passes(), "pass", {"direction": 2.0})
    assert info["names"] == ["x", "y", "pass_length", "angle_sin", "angle_cos", "is_high"]
    assert np.allclose(X[:, [0, 1, 2, 5]].std(axis=0), 1.0, atol=1e-5)
    assert np.isclose(X[:, 3].var() + X[:, 4].var(), 4.0, atol=1e-4)


def test_elbow_and_side_nmi():
    ks = range(2, 9)
    assert k_selection.elbow(ks, [100, 40, 20, 15, 12, 10, 9]) in (3, 4)
    df = toy_passes()
    assert side_checks.side_nmi(df, np.array([0, 1, 0, 2, 0])) > side_checks.side_nmi(df, np.array([0, 0, 0, 1, 0]))


def test_nested_pass_zones_three_shapes_per_zone():
    from event_clustering import pass_zones
    rng = np.random.default_rng(0)
    X_zone = np.vstack([rng.normal(c, 0.1, size=(300, 2)) for c in [(0, 0), (3, 0), (0, 3), (3, 3)]])
    X_shape = rng.normal(size=(len(X_zone), 4))
    fit = pass_zones.fit_nested(X_zone, X_shape, k_zone=4, method="kmeans")
    assert len(np.unique(fit["zone"])) == 4
    for z in range(4):
        assert set(np.unique(fit["shape"][fit["zone"] == z])) == {0, 1, 2}
    zone, shape = pass_zones.predict_nested(fit, X_zone, X_shape)
    assert (zone == fit["zone"]).all() and (shape == fit["shape"]).all()


def test_mirror_copy_doubles_central_groups_only():
    df = toy_passes()
    out = side_handling.apply_side(df, "mirror_role", "mirror_copy")
    assert len(out) == len(df) + 1                       # only the CF row gets a copy
    copy = out[out["is_copy"]].iloc[0]
    assert (copy["y"], copy["end_y"], copy["pass_angle"]) == (20.0, 10.0, -45.0)
    real = out[~out["is_copy"]]
    assert sorted(real["y"]) == sorted(side_handling.mirror_role(df)["y"])   # real rows unchanged
    assert (side_handling.apply_side(df, "raw")["is_copy"] == False).all()


def test_cluster_definitions_ids_and_pass_numbers():
    from event_clustering import export_clusters
    groups = export_clusters.GROUPS
    point_fits = {(et, g): ({"k": 3}, None, None) for et in ["shot", "aerial_duel"] for g in groups}
    pass_fits = {g: ({"k_zone": 4}, None, None, None) for g in groups}
    d = export_clusters.cluster_definitions(point_fits, pass_fits)
    assert d["cluster_id"].tolist() == list(range(1, len(d) + 1))
    assert not d.duplicated(["event_type", "position_group", "cluster_number"]).any()
    passes = d[d["event_type"] == "pass"]
    assert (passes["cluster_number"] == passes["pass_zone"] * 3 + passes["pass_shape"]).all()
    assert len(passes) == 4 * 3 * len(groups)
    assert len(d[d["event_type"] == "defensive_duel"]) == 16 * len(groups)


def toy_label_events():
    return pd.DataFrame({
        "position": ["RCB", "LCB", "CB", "RDMF", "RAMF", "CF", "RB", "RCMF3"],
        "group": ["Center Backs", "Center Backs", "Center Backs", "Central Midfielders",
                  "Attacking Midfielders", "Center Forwards", "Outside Backs", "Central Midfielders"],
        "x": [30.0] * 8, "y": [70.0] * 8, "end_x": [50.0] * 8, "end_y": [60.0] * 8,
        "pass_length": [20.0] * 8, "pass_angle": [-30.0] * 8, "is_high": [0] * 8,
    })


def test_label_side_all_sided_mirrors_right_central_positions_only():
    df = side_handling.apply_side(toy_label_events(), "mirror_role")      # RB mirrored here (fit rule)
    out = side_handling.label_side(df, "all_sided")
    mirrored_here = out["mirrored_at_label"].tolist()
    assert mirrored_here == [True, False, False, True, True, False, False, True]
    assert out.loc[0, ["y", "end_y", "pass_angle"]].tolist() == [30.0, 40.0, 30.0]
    assert out.loc[[1, 2, 5], "y"].tolist() == [70.0, 70.0, 70.0]       # LCB, CB, CF untouched
    assert out.loc[6, "y"] == 30.0 and out.loc[6, "mirrored"]           # RB: mirrored once (by mirror_role)


def test_label_side_flank_only_is_a_no_op():
    df = side_handling.apply_side(toy_label_events(), "mirror_role")
    out = side_handling.label_side(df, "flank_only")
    assert out[["y", "end_y", "pass_angle"]].equals(df[["y", "end_y", "pass_angle"]])
    assert out["mirrored"].tolist() == df["mirrored"].tolist()


def test_years_suffix_keeps_default_cache_names():
    from event_clustering import event_data
    assert event_data.years_suffix(event_data.YEARS) == ""
    assert event_data.years_suffix((2026, 2026)) == "_2026"
    assert event_data.cache_path("female", "pass").name == "female_pass.parquet"
    assert event_data.cache_path("female", "pass", (2026, 2026)).name == "female_pass_2026.parquet"
