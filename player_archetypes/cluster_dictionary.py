"""What every event cluster means: a plain-words definition, a sample of its events and its "typical" event.

Clusters come from event_clustering (wyscout.event_clusters / cluster_definitions):
    pass                       zone (where the pass starts) x shape (direction + length + height, 3 per zone)
    shot, aerial_duel          start location (x, y)
    defensive / offensive duel location zones (outcome-aware, left/right split)

Coordinates are the Wyscout 0-100 pitch, attacking left to right, y = 0 is the LEFT touchline. Every right-sided
position (RIGHT_SIDED) is mirrored onto the left, exactly like the cluster assignment, so "left" here means the
player's own side for sided players (left back / right back, left CB / right CB, ...). Positions with no side
(CB of a back three, DMF, AMF, CF) are not mirrored.

    con = common.connect()                                  # only needed the first time (results/data cache)
    samples, shapes = cluster_dictionary.load(con)
    table = cluster_dictionary.describe_clusters(definitions, shapes, locations, "female", "Center Backs")
    typical = cluster_dictionary.typical_events(samples)    # one event per gender x cluster
"""
import numpy as np
import pandas as pd

from event_clustering.side_handling import FLANK_GROUPS
from player_archetypes import features, player_data as pdm

N_SAMPLE = 200          # events kept per gender x cluster for the pictures

_MIRROR = f"upper(e.player_position) IN ({pdm._RIGHT})"

SAMPLES_SQL = f"""
    SELECT c.gender, ec.cluster_id, e.event_id,
           e.loc_x AS x, CASE WHEN {_MIRROR} THEN 100 - e.loc_y ELSE e.loc_y END AS y,
           e.pass_end_location_x AS end_x,
           CASE WHEN {_MIRROR} THEN 100 - e.pass_end_location_y ELSE e.pass_end_location_y END AS end_y,
           e.pass_length AS length, coalesce(e.pass_height IN ('high', 'blocked'), false) AS high
    FROM wyscout.event_clusters ec
    JOIN wyscout.events e ON e.event_id = ec.event_id
    {pdm._SEASON_JOIN}
    QUALIFY row_number() OVER (PARTITION BY c.gender, ec.cluster_id ORDER BY hash(e.event_id)) <= {N_SAMPLE}
"""

# Pass shape summary per gender x cluster. dx, dy in metres (pitch 105 x 68); dy > 0 = towards the right touchline.
SHAPES_SQL = f"""
    WITH ev AS (
        SELECT c.gender, ec.cluster_id,
               (e.pass_end_location_x - e.loc_x) * 1.05 AS dx,
               (CASE WHEN {_MIRROR} THEN -1 ELSE 1 END) * (e.pass_end_location_y - e.loc_y) * 0.68 AS dy,
               e.pass_length AS length, coalesce(e.pass_height IN ('high', 'blocked'), false) AS high
        FROM wyscout.event_clusters ec
        JOIN wyscout.events e ON e.event_id = ec.event_id
        {pdm._SEASON_JOIN}
          AND ec.event_type = 'pass'
    )
    SELECT gender, cluster_id, count(*) AS n, avg(length) AS length, avg(high::INT) AS high,
           avg((dx > abs(dy))::INT) AS forward, avg((-dx > abs(dy))::INT) AS backward,
           avg((dy >= abs(dx))::INT) AS to_right, avg((-dy >= abs(dx))::INT) AS to_left
    FROM ev GROUP BY ALL
"""

QUERIES = {"cluster_samples": SAMPLES_SQL, "cluster_shapes": SHAPES_SQL}


def load(con=None, refresh=False):
    """(samples, shapes) from the results/data parquet cache (queried once with con)."""
    out = []
    for name, sql in QUERIES.items():
        path = pdm.cache_path(name)
        if path.exists() and not refresh:
            out.append(pd.read_parquet(path))
            continue
        df = con.execute(sql).df()
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        out.append(df)
    return tuple(out)


# ---------- plain words ----------

def place(x, y):
    """Where a point is, in words, e.g. 'own half, left half-space' (left = player's own side when sided)."""
    band = ("own box" if x < 16 else "own third" if x < 100 / 3 else "own half" if x < 50
            else "opponent half" if x < 200 / 3 else "final third" if x < 84 else "opponent box")
    lane = ("left touchline" if y < 19 else "left half-space" if y < 37 else "centre" if y <= 63
            else "right half-space" if y <= 81 else "right touchline")
    return f"{band}, {lane}"


def aerial_place(x, y):
    """Aerial duel location (user wording 2026-11-21): own third -> own box, final third -> opposition's box."""
    text = place(x, y)
    for old, new in [("own third", "own box"), ("final third", "opposition's box"),
                     ("opponent box", "opposition's box")]:
        text = text.replace(old, new)
    return text


# Hand-written definitions from looking at the cluster pictures (user, 2026-11-21, women's pictures).
# Key: (position group, column). They replace the automatic text in the "definition" column; the automatic
# text stays in "auto_definition". Left = the player's own touchline (right-sided players are mirrored).
LABELS = {
    ("Outside Backs", "pass:z0s0"): "opponent half: switches and crosses, some in the air",
    ("Outside Backs", "pass:z0s1"): "attacking half: balls down the line",
    ("Outside Backs", "pass:z0s2"): "attacking half: passes back and wide",
    ("Outside Backs", "pass:z1s0"): "own half (touchline): balls down the line",
    ("Outside Backs", "pass:z1s1"): "own half (touchline): passes inside into the middle",
    ("Outside Backs", "pass:z1s2"): "own half (touchline): long balls down the line or to the centre",
    ("Outside Backs", "pass:z2s0"): "own half (inside channel): diagonal long balls inside",
    ("Outside Backs", "pass:z2s1"): "own half (inside channel): long balls down the line",
    ("Outside Backs", "pass:z2s2"): "own half (inside channel): short passes around the back, inside / to the "
                                    "other side",
    ("Outside Backs", "pass:z3s0"): "middle of the field: short ground switches to the opposite flank",
    ("Outside Backs", "pass:z3s1"): "middle of the field: long balls down the centre",
    ("Outside Backs", "pass:z3s2"): "middle of the field: passes backward",
    # Center backs: strong side = the player's own side (left after mirroring), weak side = the other side.
    ("Center Backs", "pass:z0s0"): "strong side: wide, direct long balls down the line",
    ("Center Backs", "pass:z0s1"): "strong side: ground switches across to the other center back",
    ("Center Backs", "pass:z0s2"): "strong side: short passes to the outside back",
    ("Center Backs", "pass:z1s0"): "weak side: long balls down the weak side, in the air",
    ("Center Backs", "pass:z1s1"): "weak side: ground passes to the other center back",
    ("Center Backs", "pass:z1s2"): "weak side: passes to the weak-side outside back",
    ("Center Backs", "pass:z2s0"): "weak side, higher up: long forward balls",
    ("Center Backs", "pass:z2s1"): "central: passes from the weak side to the strong side",
    ("Center Backs", "pass:z2s2"): "weak side, higher up: passes to the weak-side winger",
    ("Center Backs", "pass:z3s0"): "strong side, central field: passes to the strikers in the attacking half",
    ("Center Backs", "pass:z3s1"): "strong side, central field: switches to the weak-side center back",
    ("Center Backs", "pass:z3s2"): "strong side, central field: passes to the strong-side winger / into the "
                                   "attacking half",
    ("Attacking Midfielders", "pass:z0s0"): "right flank: crosses and switches to the left side",
    ("Attacking Midfielders", "pass:z0s1"): "right flank: passes to the right winger / right half-space",
    ("Attacking Midfielders", "pass:z0s2"): "right channel: passes backward",
    ("Attacking Midfielders", "pass:z1s0"): "left flank: crosses and switches to the right side",
    ("Attacking Midfielders", "pass:z1s1"): "left flank: passes down the line to the left winger / left channel",
    ("Attacking Midfielders", "pass:z1s2"): "left channel: passes backward",
    ("Attacking Midfielders", "pass:z2s0"): "own half, left channel: forward progressive passes",
    ("Attacking Midfielders", "pass:z2s1"): "own half, left channel: backward passes",
    ("Attacking Midfielders", "pass:z2s2"): "own half, left channel: passes to the left back / left flank",
    ("Attacking Midfielders", "pass:z3s0"): "right channel: forward progressive passes down the right flank",
    ("Attacking Midfielders", "pass:z3s1"): "right channel: switches into the central zone",
    ("Attacking Midfielders", "pass:z3s2"): "right channel: backward passes",
    # Wingers: side independent (user) - own flank = the winger's side, weak side = the other side.
    ("Wingers", "pass:z0s0"): "attacking half, own flank: switches to the weak side",
    ("Wingers", "pass:z0s1"): "attacking half, own flank: passes backward",
    ("Wingers", "pass:z0s2"): "attacking half, own flank: passes down the line",
    ("Wingers", "pass:z1s0"): "own half, own flank: forward progressive passes",
    ("Wingers", "pass:z1s1"): "own half, own flank: switches from wide to central",
    ("Wingers", "pass:z1s2"): "own half, wide channel: passes backward",
    ("Wingers", "pass:z2s0"): "deep in the opponent half, wide: crosses into the box",
    ("Wingers", "pass:z2s1"): "deep in the opponent half, wide: passes backward",
    ("Wingers", "pass:z2s2"): "deep in the opponent half, wide channel: forward progressive passes",
    ("Wingers", "pass:z3s0"): "weak side: ground passes to the opposite winger",
    ("Wingers", "pass:z3s1"): "weak side: passes into the central channel",
    ("Wingers", "pass:z3s2"): "weak side: passes dropping the ball back",
    ("Center Forwards", "pass:z0s0"): "right side, final third: crosses into the box and switches to the left",
    ("Center Forwards", "pass:z0s1"): "right channel: balls out wide",
    ("Center Forwards", "pass:z0s2"): "right channel: passes backward",
    ("Center Forwards", "pass:z1s0"): "left side, final third: switches to the right, incl. crosses into the box",
    ("Center Forwards", "pass:z1s1"): "left channel: passes out wide to the winger in the opponent half",
    ("Center Forwards", "pass:z1s2"): "deep left / wide channel: passes backward",
    ("Center Forwards", "pass:z2s0"): "central: passes backward",
    ("Center Forwards", "pass:z2s1"): "central: passes out / forward to the right",
    ("Center Forwards", "pass:z2s2"): "central: forward passes out to the left",
    ("Center Forwards", "pass:z3s0"): "own half, right channel: passes down the line",
    ("Center Forwards", "pass:z3s1"): "own half, right channel: passes into the middle",
    ("Center Forwards", "pass:z3s2"): "own half, right channel: passes backward",
}


def side_words(text):
    """Left / right -> strong / weak side (user, 2026-11-21), for groups where every player is sided and
    mirrored onto the left: strong side = the player's own flank, weak side = the other flank."""
    for old, new in [("across to the left", "across to the strong side"),
                     ("across to the right", "across to the weak side"),
                     ("left side", "strong side"), ("right side", "weak side"),
                     ("left ", "strong-side "), ("right ", "weak-side ")]:
        text = text.replace(old, new)
    return text


# Duel zones (user, 2026-11-27): the same 16 frozen zones for every group, so one set of definitions.
# Defensive duels as given; offensive duels = the same zone with left / right and defending / attacking flipped
# and "pressing" -> "building out of the back" (offensive duels sit in the defender's frame). The corners of the
# box (c5 / c6) are hard areas to defend = key zones. Outside backs / wingers get strong / weak side (side_words).
DUEL_LABELS = {
    "def_duel:c0": "zone 14: central, top of own box",
    "def_duel:c1": "left flank, defending",
    "def_duel:c2": "right flank, defending",
    "def_duel:c3": "left wide, middle of the field",
    "def_duel:c4": "right wide, middle of the field",
    "def_duel:c5": "left corner of own box (key zone, hard to defend)",
    "def_duel:c6": "right corner of own box (key zone, hard to defend)",
    "def_duel:c7": "central high pressing",
    "def_duel:c8": "left high pressing",
    "def_duel:c9": "right high pressing",
    "def_duel:c10": "left channel, defending",
    "def_duel:c11": "right channel, defending",
    "def_duel:c12": "inside own box",
    "def_duel:c13": "middle of the field, central",
    "def_duel:c14": "left goal line, own box",
    "def_duel:c15": "right goal line, own box",
    "off_duel:c0": "zone 14: central, top of the opponent's box",
    "off_duel:c1": "right flank, attacking",
    "off_duel:c2": "left flank, attacking",
    "off_duel:c3": "right wide, middle of the field",
    "off_duel:c4": "left wide, middle of the field",
    "off_duel:c5": "right corner of the opponent's box (key zone)",
    "off_duel:c6": "left corner of the opponent's box (key zone)",
    "off_duel:c7": "central, building out of the back",
    "off_duel:c8": "right side, building out of the back",
    "off_duel:c9": "left side, building out of the back",
    "off_duel:c10": "right channel, attacking",
    "off_duel:c11": "left channel, attacking",
    "off_duel:c12": "inside the opponent's box",
    "off_duel:c13": "middle of the field, central",
    "off_duel:c14": "right goal line, opponent's box",
    "off_duel:c15": "left goal line, opponent's box",
}


# Pass style of every pass cluster, read off the definitions above (user, 2026-11-21: describe the archetypes by
# backward vs progressive passing, flank vs central, switches and crosses - using OUR pass clusters, no new
# features). Words per cluster: direction (prog / back / side), lane (flank / central), and optional switch / cross.
# Central Midfielders have no hand definitions yet: their tags come from the measured direction (>= 60%) and
# the zone's start lane, and should be checked.
PASS_STYLE = {
    "Outside Backs": {
        "z0s0": "side flank switch cross", "z0s1": "prog flank", "z0s2": "back flank",
        "z1s0": "prog flank", "z1s1": "side flank", "z1s2": "prog flank",
        "z2s0": "prog central", "z2s1": "prog central", "z2s2": "side central",
        "z3s0": "side central switch", "z3s1": "prog central", "z3s2": "back central"},
    "Center Backs": {
        "z0s0": "prog flank", "z0s1": "side flank switch", "z0s2": "side flank",
        "z1s0": "prog central", "z1s1": "side central", "z1s2": "side central",
        "z2s0": "prog central", "z2s1": "side central", "z2s2": "prog central",
        "z3s0": "prog flank", "z3s1": "side flank switch", "z3s2": "prog flank"},
    "Attacking Midfielders": {
        "z0s0": "side flank switch cross", "z0s1": "prog flank", "z0s2": "back flank",
        "z1s0": "side flank switch cross", "z1s1": "prog flank", "z1s2": "back flank",
        "z2s0": "prog flank", "z2s1": "back flank", "z2s2": "side flank",
        "z3s0": "prog flank", "z3s1": "side flank switch", "z3s2": "back flank"},
    "Wingers": {
        "z0s0": "side flank switch", "z0s1": "back flank", "z0s2": "prog flank",
        "z1s0": "prog flank", "z1s1": "side flank switch", "z1s2": "back flank",
        "z2s0": "side flank cross", "z2s1": "back flank", "z2s2": "prog flank",
        "z3s0": "side central switch", "z3s1": "side central", "z3s2": "back central"},
    "Center Forwards": {
        "z0s0": "side flank switch cross", "z0s1": "side flank", "z0s2": "back flank",
        "z1s0": "side flank switch cross", "z1s1": "side flank", "z1s2": "back flank",
        "z2s0": "back central", "z2s1": "side central", "z2s2": "prog central",
        "z3s0": "prog flank", "z3s1": "side flank", "z3s2": "back flank"},
    "Central Midfielders": {            # automatic, to be checked
        "z0s0": "prog central", "z0s1": "side central", "z0s2": "side central",
        "z1s0": "prog flank", "z1s1": "side flank", "z1s2": "back flank",
        "z2s0": "prog flank", "z2s1": "side flank", "z2s2": "side flank",
        "z3s0": "prog flank", "z3s1": "side flank", "z3s2": "back flank"},
}
STYLE_NAMES = {"prog": "progressive", "back": "backward", "side": "sideways", "switch": "switch", "cross": "cross",
               "flank": "from flank"}


def style_summary(X, labels, group):
    """Pass style per archetype from the existing pass-cluster shares in X (feature_table columns 'pass:zXsY'):
    % of the archetype's passes that are progressive / backward / sideways / switches / crosses / from the flank,
    the group average, and the difference in percentage points. Nothing new is clustered."""
    cols = [c for c in X.columns if c.startswith("pass:")]
    tags = {c: PASS_STYLE[group][c.split(":")[1]].split() for c in cols}
    per_row = pd.DataFrame({name: X[[c for c in cols if key in tags[c]]].sum(axis=1)
                            for key, name in STYLE_NAMES.items()})
    by_arch = per_row.groupby(np.asarray(labels)).mean() * 100
    by_arch.insert(0, "share", pd.Series(np.asarray(labels)).value_counts(normalize=True).sort_index() * 100)
    avg = per_row.mean() * 100
    diff = by_arch[list(STYLE_NAMES.values())] - avg
    return by_arch.round(1), avg.round(1), diff.round(1)


def shot_place(x, y):
    """Shot location in words: distance to goal (m) and side."""
    dist = np.hypot((100 - x) * 1.05, (50 - y) * 0.68)
    where = ("six-yard box" if x > 94 and 37 < y < 63 else "inside the box" if x > 84 and 19 < y < 81
             else "edge of the box" if x > 78 else "long range")
    side = "central" if 40 <= y <= 60 else ("left side" if y < 40 else "right side")
    return f"{where}, {side} (~{dist:.0f} m from goal)"


def pass_direction(row):
    """Main direction of a pass cluster (share of its passes in brackets)."""
    shares = {"forward": row["forward"], "backward": row["backward"],
              "across to the right": row["to_right"], "across to the left": row["to_left"]}
    ranked = sorted(shares.items(), key=lambda kv: -kv[1])
    (d1, s1), (d2, s2) = ranked[:2]
    return f"{d1} ({s1:.0%})" if s1 >= 0.6 else f"{d1} ({s1:.0%}) / {d2} ({s2:.0%})"


def pass_length_word(m):
    return "short" if m < 15 else ("medium" if m < 25 else "long")


def describe_clusters(definitions, shapes, locations, gender, group):
    """One row per cluster of this gender x group: column name (as in features), event type, share of that
    type's events, and a plain-words definition (hand-written LABELS where set, else automatic;
    auto_definition always holds the automatic text with the measured length / direction / height)."""
    d = definitions[definitions["position_group"] == group]
    loc = locations[locations["gender"] == gender].set_index("cluster_id")
    shp = shapes[shapes["gender"] == gender].set_index("cluster_id")
    rows = []
    for _, r in d.iterrows():
        if r["cluster_id"] not in loc.index:
            continue
        l = loc.loc[r["cluster_id"]]
        et = r["event_type"]
        if et == "pass":
            s = shp.loc[r["cluster_id"]]
            text = (f"zone {r['pass_zone']} ({place(l['x'], l['y'])}) -> {pass_length_word(s['length'])} "
                    f"{s['length']:.0f} m pass, {pass_direction(s)}, {s['high']:.0%} in the air")
        elif et == "shot":
            text = shot_place(l["x"], l["y"])
        elif et == "aerial_duel":
            text = aerial_place(l["x"], l["y"])
        else:
            text = place(l["x"], l["y"])
        if group in FLANK_GROUPS:
            text = side_words(text)
        column = features.cluster_column(et, int(r["cluster_number"]))
        label = LABELS.get((group, column), DUEL_LABELS.get(column))
        if label is not None and group in FLANK_GROUPS:
            label = side_words(label)
        rows.append({"column": column, "event_type": et,
                     "cluster_id": int(r["cluster_id"]), "n_events": int(l["n_events"]),
                     "x": l["x"], "y": l["y"], "end_x": l["end_x"], "end_y": l["end_y"],
                     "definition": text if label is None else label, "auto_definition": text,
                     "hand_label": label is not None})
    out = pd.DataFrame(rows)
    out.insert(2, "share_of_type", out["n_events"] / out.groupby("event_type")["n_events"].transform("sum"))
    return out


def typical_events(samples):
    """The sampled event closest to its cluster's mean (start, and end for passes) per gender x cluster."""
    cols = ["x", "y", "end_x", "end_y"]
    s = samples.copy()
    use = s[cols].notna().all(axis=1)
    pts = np.where(use.to_numpy()[:, None], s[cols].to_numpy(dtype=float), np.c_[s[["x", "y"]], s[["x", "y"]]])
    means = pd.DataFrame(pts, index=s.index).groupby([s["gender"], s["cluster_id"]]).transform("mean")
    s["dist"] = np.linalg.norm(pts - means.to_numpy(), axis=1)
    return s.loc[s.groupby(["gender", "cluster_id"])["dist"].idxmin()].drop(columns="dist")
