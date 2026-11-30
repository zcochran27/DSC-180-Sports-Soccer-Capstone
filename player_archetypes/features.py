"""Feature sets for the archetypes (one matrix per gender x position group).

Blocks of features per player-season-group row:
    volume           one column per event type (5)
                       kind "shares": % of the player's clustered events that are this event type
                       kind "per90":  events of this type per 90 minutes in the group
    <event type>     % of the player's events of that type in each cluster of the group
                     (shots / aerial duels: hand-picked K, passes: zone x shape = 12, duels: 16 saved zones)
Few events of a type: rows with < MIN_TYPE_EVENTS of a type get the group mean for that type's cluster shares
(0 after z-scoring), so a CB with 2 shots is not called a 'long-range shooter'. The volume column still says
they rarely do it.

Normalization (user choice 2026-11-20): every column z-scored within gender x group, then a weighting (all kept
as versions). Each column is multiplied by sqrt(its target share of the total variance):
    raw   no weights: a block counts by its number of columns (duels 16 + 16 dominate)
    bw    block weights: every block 1/6 (same as dividing by sqrt(columns))
    vw    volume weighted (user choice): volume block 1/2, each event type's cluster shares 1/10
    vw33  volume weighted with volume 1/3, each event type's cluster shares 2/15
    vw20  volume 1/5, each event type's cluster shares 4/25 (user: let the pass clusters come in more)
Position weights (suffix _pw, user choice 2026-11-20): every feature of an event type gets that type's weight
for the position group (POSITION_WEIGHTS). The volume block keeps its total share V (raw: 5 / columns) and the
volume column of type t gets V * w_t; the cluster blocks keep their total 1 - V and the block of type t gets
(1 - V) * w_t, split evenly over its columns.

    group                  pass  def duel  off duel  aerial  shot
    Outside Backs          .35   .20       .20       .10     .15
    Center Backs           .35   .25       .05       .20     .15
    Central Midfielders    .40   .20       .20       .10     .10
    Attacking Midfielders  .40   .20       .20       .05     .15
    Wingers                .30   .15       .25       .10     .20
    Center Forwards        .25   .15       .25       .10     .25

Feature-set tags: {shares, per90} _ {raw, bw, vw, vw33, vw20} [_pw], e.g. per90_vw20_pw (20 tags).

    Z, X, blocks, rows = features.build_matrix(profiles, definitions, "female", "Center Backs", "per90_vw20_pw")
    Z, X, blocks, rows = features.event_type_matrix(profiles, definitions, "female", "Center Backs", "pass")
"""
import numpy as np
import pandas as pd

from player_archetypes import player_data

EVENT_TYPES = player_data.EVENT_TYPES
MIN_TYPE_EVENTS = 5
WEIGHTINGS = ["raw", "bw", "vw", "vw33", "vw20"]
VOLUME_SHARE = {"vw": 1 / 2, "vw33": 1 / 3, "vw20": 1 / 5}
TAGS = {f"{kind}_{w}{'_pw' if pw else ''}": (kind, w, pw)
        for kind in ["shares", "per90"] for w in WEIGHTINGS for pw in (False, True)}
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
SUB_KIND = "per90"          # volume column used by the per-event-type (version C) matrices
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


def volume_block(rows, kind):
    n = rows[[f"n_{t}" for t in EVENT_TYPES]].to_numpy(dtype=float)
    if kind == "shares":
        values = n / n.sum(axis=1, keepdims=True)
    elif kind == "per90":
        values = n / rows["minutes"].to_numpy()[:, None] * 90
    else:
        raise ValueError("kind must be 'shares' or 'per90'")
    return pd.DataFrame(values, columns=[f"volume:{SHORT[t]}" for t in EVENT_TYPES])


def share_block(rows, counts, definitions, group, event_type, min_events=MIN_TYPE_EVENTS):
    """Cluster shares of one event type for the given rows. Returns (table, mask of rows given the mean)."""
    keys = ["gender", "player_id", "year", "group"]
    numbers = cluster_numbers(definitions, group, event_type)
    c = counts[(counts["group"] == group) & (counts["event_type"] == event_type)]
    wide = c.pivot_table(index=keys, columns="cluster_number", values="n", aggfunc="sum", fill_value=0)
    wide = wide.reindex(columns=numbers, fill_value=0)
    wide = rows[keys].merge(wide.reset_index(), how="left", on=keys)[numbers].fillna(0).to_numpy(dtype=float)
    total = wide.sum(axis=1)
    few = total < min_events
    shares = np.divide(wide, total[:, None], out=np.zeros_like(wide), where=total[:, None] > 0)
    if (~few).any():
        shares[few] = shares[~few].mean(axis=0)
    else:
        shares[:] = 1.0 / len(numbers)
    return pd.DataFrame(shares, columns=[cluster_column(event_type, n) for n in numbers]), few


def feature_table(profiles, definitions, gender, group, kind):
    """Raw (unscaled) features of one gender x group. Returns (X, blocks, rows, few) where blocks maps block
    name -> columns and few maps event type -> rows that got the mean shares."""
    rows = player_data.group_rows(profiles, gender, group)
    parts, blocks, few = [volume_block(rows, kind)], {}, {}
    blocks["volume"] = list(parts[0].columns)
    for event_type in EVENT_TYPES:
        table, mask = share_block(rows, profiles["counts"], definitions, group, event_type)
        parts.append(table)
        blocks[event_type] = list(table.columns)
        few[event_type] = mask
    return pd.concat(parts, axis=1), blocks, rows, few


def block_shares(blocks, weighting):
    """Share of the total variance each block gets (None for 'raw' = by column count)."""
    if weighting == "raw":
        return None
    if weighting == "bw":
        return {b: 1 / len(blocks) for b in blocks}
    if weighting in VOLUME_SHARE:
        v = VOLUME_SHARE[weighting]
        rest = [b for b in blocks if b != "volume"]
        return {b: v if b == "volume" else (1 - v) / len(rest) for b in blocks}
    raise ValueError(f"weighting must be one of {WEIGHTINGS}")


def column_shares(blocks, weighting, position_weights=None):
    """Target share of the total variance per column ({column: share}); None = leave plain z-scores."""
    shares = block_shares(blocks, weighting)
    if position_weights is None:
        if shares is None:
            return None
        return {c: shares[b] / len(cols) for b, cols in blocks.items() for c in cols}
    n_cols = sum(len(cols) for cols in blocks.values())
    volume = len(blocks["volume"]) / n_cols if shares is None else shares["volume"]
    out = {}
    for col in blocks["volume"]:
        out[col] = volume * position_weights[{v: k for k, v in SHORT.items()}[col.split(":")[1]]]
    for block, cols in blocks.items():
        if block != "volume":
            out.update({c: (1 - volume) * position_weights[block] / len(cols) for c in cols})
    return out


def standardize(X, blocks=None, weighting="raw", position_weights=None):
    """Z-score every column (a column with no spread becomes 0), then weight (see module docstring).
    weighting may also be True / False (old call style: True = 'bw'). position_weights = {event_type: w}."""
    if weighting is True or weighting is False:
        weighting = "bw" if weighting else "raw"
    sd = X.std(axis=0, ddof=0).replace(0, 1.0)
    Z = (X - X.mean(axis=0)) / sd
    shares = column_shares(blocks, weighting, position_weights) if blocks is not None else None
    if shares:
        for col, share in shares.items():
            Z[col] = Z[col] * np.sqrt(share)
    return Z


def build_matrix(profiles, definitions, gender, group, tag):
    """Z (numpy, ready to cluster), X (raw DataFrame), blocks, rows for one feature-set tag."""
    kind, weighting, pw = TAGS[tag]
    X, blocks, rows, _ = feature_table(profiles, definitions, gender, group, kind)
    Z = standardize(X, blocks, weighting, POSITION_WEIGHTS[group] if pw else None)
    return Z.to_numpy(), X, blocks, rows


def event_type_matrix(profiles, definitions, gender, group, event_type, kind=SUB_KIND):
    """Version C: one event type only = its volume column + its cluster shares, z-scored."""
    X, blocks, rows, _ = feature_table(profiles, definitions, gender, group, kind)
    cols = [f"volume:{SHORT[event_type]}"] + blocks[event_type]
    X = X[cols]
    return standardize(X).to_numpy(), X, {"volume": cols[:1], event_type: cols[1:]}, rows
