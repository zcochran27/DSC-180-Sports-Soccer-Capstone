"""Label our duels with the saved duel zones (zone_meta.json) and plot them. No fitting.

The zones are the 16 frozen polygons in zone_meta.json, read by reading_zone_meta.py (user choice 2026-11-20:
saved zones only, the refit was dropped). duel_zones.py is kept as the record of how they were built.
Every gender and position group is described with the same zones. Offensive duels are flipped into the
defender's frame, (x, y) -> (120 - x, 80 - y), so one map covers both duel types.

Side handling (shares per position group only): right-sided outside backs and wingers (RB, RWB, RB5, RW, RWF) and,
with side_handling.LABEL_SIDE = 'all_sided' (default), right-sided central positions are mirrored left-right, the same mirror_role rule as the other event clusterings, so their duels are counted as if
they played on the left. Every duel keeps its unmirrored zone too ("zone"), which the zone descriptions use.

    duels = duel_runs.label_duels("female")                # columns zone and zone_side
    duel_runs.plot_zone_map(duel_runs.saved_zones()["Z"], "saved zones")
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Arc, Rectangle

from event_clustering import side_handling
from event_clustering.duel_clustering import duel_data, duel_zones, reading_zone_meta

PX, PY = duel_zones.PITCH_X, duel_zones.PITCH_Y
DUEL_NAMES = {"defensive_duel": "defensive duels", "offensive_duel": "offensive duels"}


# --------------------------------------------------------------------------- zones

def saved_meta():
    return json.loads(reading_zone_meta.ZONE_META_PATH.read_text())


def saved_zones():
    """The frozen zone_meta.json zones as a raster dict {"Z", "res", "n_zones"}."""
    return reading_zone_meta.load_frozen_zones()


def label_duels(gender, label_side=None, years=None):
    """All duels of one gender in the defender's frame (def_x, def_y) with their saved zone:
        zone       where the duel happened (no mirroring)
        zone_side  after side handling: right-sided outside backs / wingers mirrored (mirrored = True), and
                   with label_side 'all_sided' (side_handling.LABEL_SIDE, default) also right-sided central
                   positions (RCB, RCB3, RCMF, RCMF3, RDMF, RAMF); every other duel the same as zone
    Mirroring the player's own y (y -> 80 - y) is the same as def_y -> 80 - def_y for both duel types.
    years: None = event_data.YEARS (2021-2025); e.g. (2026, 2026) labels other seasons with the same zones."""
    loaded = duel_data.load_duels(gender) if years is None else duel_data.load_duels(gender, years=years)
    duels = duel_zones.flip_to_defender_frame(loaded)
    pos = duels["position"].astype(str)
    duels["mirrored"] = duels["group"].isin(side_handling.FLANK_GROUPS) & pos.isin(side_handling.RIGHT_SIDE)
    if (label_side or side_handling.LABEL_SIDE) == "all_sided":
        duels["mirrored"] |= side_handling.central_right(duels)
    side_y = np.where(duels["mirrored"], PY - duels["def_y"], duels["def_y"])
    zones = saved_zones()
    duels["zone"] = reading_zone_meta.classify_frozen(zones, duels["def_x"], duels["def_y"])
    duels["zone_side"] = reading_zone_meta.classify_frozen(zones, duels["def_x"], side_y)
    return duels


# --------------------------------------------------------------------------- tables

def zone_summary(duels, zone_col="zone"):
    """One row per zone: duels of each type, share of all duels, mean location (defender frame), and the
    outcome mix (pooled over everyone): defensive beat / recovered / stopped, offensive kept / progressed."""
    d = duels
    is_def = d[duel_zones.COL_TYPE] == "defensive_duel"
    out = d.groupby(zone_col).agg(def_x=("def_x", "mean"), def_y=("def_y", "mean"), duels=("def_x", "size"))
    out["defensive"] = d[is_def].groupby(zone_col).size()
    out["offensive"] = d[~is_def].groupby(zone_col).size()
    labels = pd.Series(duel_zones.defensive_outcome(d[is_def]), index=d.index[is_def])
    for name in duel_zones.CLASS_NAMES:
        out[f"def_{name}"] = (labels == name).groupby(d.loc[is_def, zone_col]).mean()
    off = d[~is_def]
    out["off_kept"] = off.groupby(zone_col)["groundDuel_keptPossession"].mean()
    out["off_progressed"] = off.groupby(zone_col)["groundDuel_progressedWithBall"].mean()
    out["share"] = out["duels"] / out["duels"].sum()
    return out.round(3)


def group_shares(duels, zone_col="zone_side"):
    """Share of each position group's duels in each zone, per duel type. Long table:
    duel_type, group, zone, duels, share (shares sum to 1 within duel_type x group)."""
    t = (duels.groupby([duel_zones.COL_TYPE, "group", zone_col], observed=True).size()
         .rename("duels").reset_index().rename(columns={duel_zones.COL_TYPE: "duel_type", zone_col: "zone"}))
    t["share"] = t["duels"] / t.groupby(["duel_type", "group"])["duels"].transform("sum")
    return t


# --------------------------------------------------------------------------- plots

def zone_colors(n):
    """zone_meta's colours (one per zone)."""
    return list(saved_meta()["colors"])[:n]


def draw_pitch(ax, lw=0.8, color="#444444"):
    """120 x 80 pitch, own goal on the left, y = 0 at the TOP (same orientation as the other notebooks)."""
    ax.add_patch(Rectangle((0, 0), PX, PY, fill=False, ec=color, lw=lw))
    ax.plot([PX / 2, PX / 2], [0, PY], color=color, lw=lw)
    for x0, s in ((0, 1), (PX, -1)):
        ax.add_patch(Rectangle((x0, 18), 18 * s, 44, fill=False, ec=color, lw=lw))
        ax.add_patch(Rectangle((x0, 30), 6 * s, 20, fill=False, ec=color, lw=lw))
    ax.add_patch(Arc((PX / 2, PY / 2), 20, 20, ec=color, lw=lw))
    ax.set_xlim(-2, PX + 2); ax.set_ylim(PY + 2, -2); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def _extent():
    h = reading_zone_meta.RASTER_RES / 2
    return (-h, PX + h, -h, PY + h)


def _borders(ax, Z):
    edge = np.zeros(Z.shape, bool)
    edge[:, 1:] |= Z[:, 1:] != Z[:, :-1]
    edge[1:, :] |= Z[1:, :] != Z[:-1, :]
    ax.imshow(np.ma.masked_where(~edge, edge), cmap=ListedColormap(["black"]), origin="lower",
              extent=_extent(), interpolation="nearest", zorder=3)


def _centres(Z):
    gy, gx = np.indices(Z.shape) * reading_zone_meta.RASTER_RES
    return {int(z): (gx[Z == z].mean(), gy[Z == z].mean()) for z in np.unique(Z)}


def plot_zone_map(Z, title="", ax=None):
    """The zones in their colours with their numbers (defender's frame: own goal on the left)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.9))
    n = int(Z.max()) + 1
    ax.imshow(Z, cmap=ListedColormap(zone_colors(n)), vmin=-0.5, vmax=n - 0.5, origin="lower",
              extent=_extent(), interpolation="nearest", alpha=0.85)
    _borders(ax, Z)
    draw_pitch(ax)
    for z, (cx, cy) in _centres(Z).items():
        ax.text(cx, cy, str(z), ha="center", va="center", fontsize=8, weight="bold", zorder=4)
    ax.set_title(f"{title} ({len(np.unique(Z))} zones)", fontsize=9)
    return ax


def plot_share_map(Z, shares, title="", ax=None, attacker_view=False, vmax=None):
    """Each zone coloured by a share (dict zone -> 0..1) with the % written in it.
    attacker_view=True turns the map around (offensive duels: the attacker attacks to the right)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.9))
    if attacker_view:
        Z = Z[::-1, ::-1]
    values = np.vectorize(lambda z: shares.get(int(z), 0.0))(Z)
    im = ax.imshow(values, cmap="Blues", vmin=0, vmax=vmax or max(shares.values()), origin="lower",
                   extent=_extent(), interpolation="nearest")
    _borders(ax, Z)
    draw_pitch(ax)
    for z, (cx, cy) in _centres(Z).items():
        s = shares.get(z, 0.0)
        ax.text(cx, cy, f"{z}\n{s:.0%}", ha="center", va="center", fontsize=7, zorder=4,
                color="white" if s > 0.6 * (vmax or max(shares.values())) else "black")
    ax.set_title(title, fontsize=9)
    return im


def plot_group(shares, group, note=""):
    """2 x 2: rows = defensive / offensive duels, columns = women / men. Share of the group's duels per saved
    zone (shares = {gender: group_shares table}). Offensive duels are drawn from the attacker's view."""
    Z = saved_zones()["Z"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for col, gender in enumerate(shares):
        for row, duel_type in enumerate(["defensive_duel", "offensive_duel"]):
            part = shares[gender].query("duel_type == @duel_type and group == @group")
            sh = dict(zip(part["zone"].astype(int), part["share"]))
            view = "attacker's view" if duel_type == "offensive_duel" else "defender's view"
            plot_share_map(Z, sh, f"{gender} - {DUEL_NAMES[duel_type]} ({part['duels'].sum():,d}, {view})",
                           axes[row, col], attacker_view=duel_type == "offensive_duel")
    fig.suptitle(f"{group} - share of duels per zone{note}", fontsize=11)
    fig.tight_layout()
    return fig
