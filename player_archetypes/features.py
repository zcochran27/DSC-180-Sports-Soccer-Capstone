"""Raw features per player-season-group row (one table per gender x position group).

Blocks of features:
    volume           events of each type per 90 minutes in the group (5 columns)
    <event type>     % of the player's events of that type in each cluster of the group
                     (shots / aerial duels: hand-picked K, passes: zone x shape = 12, duels: 16 saved zones)
Few events of a type: rows with < MIN_TYPE_EVENTS of a type get the group mean for that type's cluster shares
(0 after z-scoring), so a CB with 2 shots is not called a 'long-range shooter'. The volume column still says
they rarely do it.

Position weights (user, 2026-11-20): how much each event type counts for each position group. dimensions.py
rescales them inside each dimension.

    group                  pass  def duel  off duel  aerial  shot
    Outside Backs          .35   .20       .20       .10     .15
    Center Backs           .35   .25       .05       .20     .15
    Central Midfielders    .40   .20       .20       .10     .10
    Attacking Midfielders  .40   .20       .20       .05     .15
    Wingers                .30   .15       .25       .10     .20
    Center Forwards        .25   .15       .25       .10     .25

    X, blocks, rows, few = features.feature_table(profiles, definitions, "female", "Center Backs")
    Z, X, blocks, rows = features.event_type_matrix(profiles, definitions, "female", "Center Backs", "pass")
"""
import numpy as np
import pandas as pd

from player_archetypes import player_data

EVENT_TYPES = player_data.EVENT_TYPES
MIN_TYPE_EVENTS = 5
POSITION_WEIGHTS = {
    "Outside Backs":         {"pass": .35, "defensive_duel": .20, "offensive_duel": .20, "aerial_duel": .10, "shot": .15},
    "Center Backs":          {"pass": .35, "defensive_duel": .25, "offensive_duel": .05, "aerial_duel": .20, "shot": .15},
    "Central Midfielders":   {"pass": .40, "defensive_duel": .20, "offensive_duel": .20, "aerial_duel": .10, "shot": .10},
    "Attacking Midfielders": {"pass": .40, "defensive_duel": .20, "offensive_duel": .20, "aerial_duel": .05, "shot": .15},
    "Wingers":               {"pass": .30, "defensive_duel": .15, "offensive_duel": .25, "aerial_duel": .10, "shot": .20},
    "Center Forwards":       {"pass": .25, "defensive_duel": .15, "offensive_duel": .25, "aerial_duel": .10, "shot": .25},
}
for _group, _w in POSITION_WEIGHTS.items():
    assert set(_w) == set(EVENT_TYPES) and abs(sum(_w.values()) - 1) < 1e-9, _group
SHORT = {"shot": "shot", "pass": "pass", "aerial_duel": "aerial", "defensive_duel": "def_duel",
         "offensive_duel": "off_duel"}


def cluster_numbers(definitions, group, event_type):
    d = definitions[(definitions["position_group"] == group) & (definitions["event_type"] == event_type)]
    return sorted(int(c) for c in d["cluster_number"])


def cluster_column(event_type, number):
    """Column name of one cluster share, e.g. 'pass:z1s2', 'shot:c3'."""
    if event_type == "pass":
        return f"pass:z{number // 3}s{number % 3}"
    return f"{SHORT[event_type]}:c{number}"


def column_cluster(column):
    """(event_type, cluster_number) back from a cluster column name."""
    short, rest = column.split(":")
    event_type = {v: k for k, v in SHORT.items()}[short]
    if event_type == "pass":
        z, s = rest[1:].split("s")
        return event_type, int(z) * 3 + int(s)
    return event_type, int(rest[1:])


def volume_block(rows):
    """Events of each type per 90 minutes."""
    n = rows[[f"n_{t}" for t in EVENT_TYPES]].to_numpy(dtype=float)
    values = n / rows["minutes"].to_numpy()[:, None] * 90
    return pd.DataFrame(values, columns=[f"volume:{SHORT[t]}" for t in EVENT_TYPES])


def share_block(rows, counts, definitions, group, event_type, min_events=MIN_TYPE_EVENTS, fill=None):
    """Cluster shares of one event type for the given rows. Returns (table, mask of rows given the mean).
    fill: shares to give the few-event rows (default: the mean of the other rows given here). Pass the FIT
    rows' means (fill_means) when labelling new rows with a fitted model."""
    keys = ["gender", "player_id", "year", "group"]
    numbers = cluster_numbers(definitions, group, event_type)
    c = counts[(counts["group"] == group) & (counts["event_type"] == event_type)]
    wide = c.pivot_table(index=keys, columns="cluster_number", values="n", aggfunc="sum", fill_value=0)
    wide = wide.reindex(columns=numbers, fill_value=0)
    wide = rows[keys].merge(wide.reset_index(), how="left", on=keys)[numbers].fillna(0).to_numpy(dtype=float)
    total = wide.sum(axis=1)
    few = total < min_events
    shares = np.divide(wide, total[:, None], out=np.zeros_like(wide), where=total[:, None] > 0)
    if fill is not None:
        shares[few] = np.asarray(fill, dtype=float)
    elif (~few).any():
        shares[few] = shares[~few].mean(axis=0)
    else:
        shares[:] = 1.0 / len(numbers)
    return pd.DataFrame(shares, columns=[cluster_column(event_type, n) for n in numbers]), few


def feature_table(profiles, definitions, gender, group, rows=None, fills=None):
    """Raw (unscaled) features of one gender x group. Returns (X, blocks, rows, few) where blocks maps block
    name -> columns and few maps event type -> rows that got the mean shares.
    rows: other rows than the kept profile rows (e.g. low-minute or 2026 rows, assign.py); fills: event type ->
    shares for few-event rows (fill_means of the fit rows). Defaults = the behaviour used for fitting."""
    rows = player_data.group_rows(profiles, gender, group) if rows is None else rows.reset_index(drop=True)
    parts, blocks, few = [volume_block(rows)], {}, {}
    blocks["volume"] = list(parts[0].columns)
    for event_type in EVENT_TYPES:
        fill = None if fills is None else fills.get(event_type)
        table, mask = share_block(rows, profiles["counts"], definitions, group, event_type, fill=fill)
        parts.append(table)
        blocks[event_type] = list(table.columns)
        few[event_type] = mask
    return pd.concat(parts, axis=1), blocks, rows, few


def fill_means(X, blocks, few):
    """event type -> mean cluster shares of the rows with enough events (what few-event rows get), from the
    output of feature_table on the FIT rows."""
    out = {}
    for event_type in EVENT_TYPES:
        part = X[blocks[event_type]].to_numpy()
        ok = ~few[event_type]
        out[event_type] = part[ok].mean(axis=0) if ok.any() else np.full(part.shape[1], 1.0 / part.shape[1])
    return out


def standardize(X):
    """Z-score every column (a column with no spread becomes 0)."""
    sd = X.std(axis=0, ddof=0).replace(0, 1.0)
    return (X - X.mean(axis=0)) / sd


def event_type_matrix(profiles, definitions, gender, group, event_type, rows=None, fills=None):
    """One event type only = its per-90 volume column + its cluster shares, z-scored (used for passing).
    rows / fills: see feature_table (the z-scoring is still over the rows given; assign.py rescales itself)."""
    X, blocks, rows, _ = feature_table(profiles, definitions, gender, group, rows, fills)
    cols = [f"volume:{SHORT[event_type]}"] + blocks[event_type]
    X = X[cols]
    return standardize(X).to_numpy(), X, {"volume": cols[:1], event_type: cols[1:]}, rows
