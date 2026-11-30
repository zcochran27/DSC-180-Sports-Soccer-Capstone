"""Pitch plots of clusters, plain matplotlib (Wyscout 0-100 coordinates, attacking left to right).

The pitch is drawn with y flipped so small y (the left side when attacking) is at the TOP, and stretched to a
105 x 68 m shape.

    plots.plot_clusters(df, labels, "shot", "Women - Wingers - shots - K-means K=6")
    plots.plot_pass_zones(df, zones, shapes, "...")          # nested pass clusters: zones x shapes
    plots.plot_side_by_side({"women": (df_w, l_w), "men": (df_m, l_m)}, "...")   # panels next to each other
    plots.plot_k_curves(table, suggested_k, "...")
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Ellipse, Rectangle

from event_clustering import methods

ASPECT = 0.68 / 1.05                  # 1 y-unit is 0.68 m, 1 x-unit is 1.05 m
LINE = "#9a9a9a"


def cluster_colors(n):
    base = list(plt.get_cmap("tab20").colors)
    base = base[0::2] + base[1::2]    # strong colours first
    if n > len(base):
        base += [plt.get_cmap("hsv")(i / (n - len(base))) for i in range(n - len(base))]
    return base[:n]


def draw_pitch(ax, lw=0.8):
    ax.add_patch(Rectangle((0, 0), 100, 100, fill=False, ec=LINE, lw=lw))
    ax.plot([50, 50], [0, 100], color=LINE, lw=lw)
    for x0, sign in ((0, 1), (100, -1)):
        ax.add_patch(Rectangle((x0, 19), 16 * sign, 62, fill=False, ec=LINE, lw=lw))
        ax.add_patch(Rectangle((x0, 37), 6 * sign, 26, fill=False, ec=LINE, lw=lw))
        ax.plot([x0, x0], [45, 55], color="#555555", lw=lw * 3)
        ax.add_patch(Arc((x0 + 11.5 * sign, 50), 17.4, 27, theta1=-53 if sign > 0 else 127,
                         theta2=53 if sign > 0 else 233, ec=LINE, lw=lw))
    ax.add_patch(Ellipse((50, 50), 17.4, 27, fill=False, ec=LINE, lw=lw))
    ax.set_xlim(-2, 102); ax.set_ylim(102, -2)          # y flipped: left side on top
    ax.set_aspect(ASPECT)
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    return ax


def _order(labels):
    """Cluster ids sorted by size (largest first), and the share of rows in each."""
    ids, counts = np.unique(labels, return_counts=True)
    order = sorted(zip(ids, counts), key=lambda t: -t[1])
    total = counts.sum()
    return [i for i, _ in order], {i: c / total for i, c in zip(ids, counts)}


def _ellipse(ax, xs, ys, color, n_sd=2.0):
    if len(xs) < 3:
        return
    cov = np.cov(np.vstack([xs, ys]))
    vals, vecs = np.linalg.eigh(cov)
    vals = np.clip(vals, 0, None)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    ax.add_patch(Ellipse((xs.mean(), ys.mean()), 2 * n_sd * np.sqrt(vals[1]), 2 * n_sd * np.sqrt(vals[0]),
                         angle=angle, fill=False, ec=color, lw=1.6))


def plot_points(df, labels, title="", ax=None, max_points=6000, ellipses=True, seed=0, colors=None):
    """Shots / duels: sampled events coloured by cluster, cluster number + share at the cluster mean,
    a 2-sd ellipse around each cluster (from the cluster's own events).
    colors = {cluster id: colour} to fix the colours (e.g. the same cluster the same colour in every panel)."""
    labels = np.asarray(labels)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5.6))
    draw_pitch(ax)
    ids, share = _order(labels)
    colors = colors or dict(zip(ids, cluster_colors(len(ids))))
    rows = methods.sample_rows(len(df), max_points, seed)
    x, y, lab = df["x"].to_numpy(), df["y"].to_numpy(), labels
    ax.scatter(x[rows], y[rows], c=[colors[l] for l in lab[rows]], s=3, alpha=0.45, lw=0)
    for i in ids:
        mask = lab == i
        if ellipses:
            _ellipse(ax, x[mask], y[mask], colors[i])
        ax.text(x[mask].mean(), y[mask].mean(), f"{i}\n{share[i]:.0%}", ha="center", va="center", fontsize=7,
                weight="bold", color="black", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=colors[i],
                                                        alpha=0.85))
    ax.set_title(title, fontsize=9)
    return ax


def draw_pass_arrows(ax, df, idx, rng, n_arrows=60):
    """One small pitch: thin arrows for a sample of the passes in rows idx (blue = ground, orange = high) and a
    thick black arrow from their mean start to their mean end. Returns the share of high passes."""
    draw_pitch(ax, lw=0.5)
    if len(idx) == 0:
        return np.nan
    x, y = df["x"].to_numpy(), df["y"].to_numpy()
    ex, ey = df["end_x"].to_numpy(), df["end_y"].to_numpy()
    high = df["is_high"].to_numpy()
    pick = rng.choice(idx, size=min(n_arrows, len(idx)), replace=False)
    colors = np.where(high[pick] == 1, "#e8820c", "#1f6fb4")
    ax.quiver(x[pick], y[pick], ex[pick] - x[pick], ey[pick] - y[pick], color=colors, alpha=0.4,
              angles="xy", scale_units="xy", scale=1, width=0.004, headwidth=4, headlength=5)
    mx, my = x[idx].mean(), y[idx].mean()
    ax.quiver([mx], [my], [ex[idx].mean() - mx], [ey[idx].mean() - my], color="black",
              angles="xy", scale_units="xy", scale=1, width=0.012, headwidth=3.5, headlength=4)
    return float(high[idx].mean())


def plot_pass_zones(df, zones, shapes, title="", n_arrows=60, seed=0):
    """Nested pass clusters: left column = where the zone is (its passes' start points), then one small pitch per
    shape in that zone. Rows = zones (largest first). Shares: zone = % of all passes, shape = % of the zone."""
    zones, shapes = np.asarray(zones), np.asarray(shapes)
    zone_ids, zone_share = _order(zones)
    n_shapes = int(shapes.max()) + 1
    fig, axes = plt.subplots(len(zone_ids), n_shapes + 1, figsize=(3.2 * (n_shapes + 1), 2.4 * len(zone_ids) + 0.5),
                             squeeze=False)
    rng = np.random.default_rng(seed)
    x, y = df["x"].to_numpy(), df["y"].to_numpy()
    colors = dict(zip(zone_ids, cluster_colors(len(zone_ids))))
    for row, z in zip(axes, zone_ids):
        in_zone = np.flatnonzero(zones == z)
        draw_pitch(row[0], lw=0.5)
        other = methods.sample_rows(len(df), 3000, seed)
        row[0].scatter(x[other], y[other], s=1, color="#d9d9d9", lw=0)
        show = rng.choice(in_zone, size=min(1500, len(in_zone)), replace=False)
        row[0].scatter(x[show], y[show], s=2, color=colors[z], lw=0)
        row[0].set_title(f"zone {z}: {zone_share[z]:.0%} of passes", fontsize=8, weight="bold")
        shape_ids, _ = _order(shapes[in_zone])
        for ax, s in zip(row[1:], shape_ids):
            idx = in_zone[shapes[in_zone] == s]
            high = draw_pass_arrows(ax, df, idx, rng, n_arrows)
            ax.set_title(f"z{z} s{s}  {len(idx) / len(in_zone):.0%} of zone  high {high:.0%}", fontsize=8)
        for ax in row[1 + len(shape_ids):]:
            ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_clusters(df, labels, event_type, title="", **kwargs):
    """Shots / duels: pitch scatter of the clusters (passes use plot_pass_zones)."""
    ax = plot_points(df, labels, title, **kwargs)
    return ax.figure


def plot_side_by_side(panels, title="", ellipses=True, colors=None):
    """Several cluster plots next to each other, e.g. women and men. panels = {panel title: (df, labels)}.
    colors = {cluster id: colour} keeps a cluster the same colour in every panel."""
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4.4), squeeze=False)
    for ax, (name, (df, labels)) in zip(axes.flat, panels.items()):
        k = len(np.unique(labels))
        plot_points(df, labels, f"{name} (K={k})", ax=ax, ellipses=ellipses, colors=colors)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_by_position(df, title="", max_points=6000, ax=None, seed=0):
    """Events coloured by their raw position label (to see left vs right players)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5.6))
    draw_pitch(ax)
    rows = methods.sample_rows(len(df), max_points, seed)
    sub = df.iloc[rows]
    positions = sorted(sub["position"].astype(str).unique())
    for pos, color in zip(positions, cluster_colors(len(positions))):
        part = sub[sub["position"].astype(str) == pos]
        ax.scatter(part["x"], part["y"], s=3, alpha=0.5, lw=0, color=color, label=pos)
    ax.legend(markerscale=4, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_title(title, fontsize=9)
    return ax


def plot_k_curves(table, suggested=None, title=""):
    """Every score against K, with the suggested K marked."""
    cols = [c for c in ["inertia", "silhouette", "calinski_harabasz", "davies_bouldin", "stability"]
            if c in table.columns]
    fig, axes = plt.subplots(1, len(cols), figsize=(3.0 * len(cols), 2.6))
    for ax, col in zip(np.atleast_1d(axes), cols):
        ax.plot(table["k"], table[col], marker="o", ms=3, color="#1f6fb4")
        if suggested is not None:
            ax.axvline(suggested, color="#d62728", ls="--", lw=1)
        ax.set_title(col, fontsize=9); ax.set_xlabel("K", fontsize=8); ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
