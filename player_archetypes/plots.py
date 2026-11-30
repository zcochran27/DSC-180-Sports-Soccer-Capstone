"""Plots for the archetypes: K sweeps, centroid heatmaps, pitch maps per archetype, version agreement.

Pitch maps use the Wyscout 0-100 pitch of event_clustering.plots (attacking left to right, left side on top);
each cluster is drawn at the average location of its events (every right-sided position mirrored, as when
events were assigned),
passes as an arrow from average start to average end. Size = the archetype's share of that event type in the
cluster, colour = archetype share minus the group's share (red = does it more than the group, blue = less).

    plots.plot_sweeps({"Women": table_w, "Men": table_m}, "Center Backs - per90_vw")
    plots.plot_centroid_heatmap(cz, blocks, "...")
    plots.plot_archetype_pitches(X, labels, definitions, locations, "female", "Center Backs", "...")
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from event_clustering import plots as event_plots
from player_archetypes import archetypes, features

COLOR = "#1f6fb4"
METRICS = ["elbow", "silhouette", "stability", "calinski_harabasz", "davies_bouldin", "min_share"]
TYPE_TITLES = {"shot": "Shots", "pass": "Passes", "aerial_duel": "Aerial duels",
               "defensive_duel": "Defensive duels", "offensive_duel": "Offensive duels"}


def plot_sweeps(panels, title=""):
    """panels = {row name: sweep table of one gender x group}. Suggested K dashed; 'elbow' = inertia scaled 0-1."""
    fig, axes = plt.subplots(len(panels), len(METRICS), figsize=(2.6 * len(METRICS), 2.3 * len(panels)),
                             squeeze=False)
    for r, (row_name, table) in enumerate(panels.items()):
        if table is None or table.empty:
            continue
        table = table.reset_index(drop=True)
        k_best = archetypes.suggest_k(table)
        for c, metric in enumerate(METRICS):
            ax = axes[r, c]
            y = table["inertia"] if metric == "elbow" else table[metric]
            if metric == "elbow":
                y = (y - y.min()) / max(np.ptp(y), 1e-12)
            ax.plot(table["k"], y, marker="o", ms=3, color=COLOR)
            ax.axvline(k_best, color="#d62728", ls="--", lw=0.8)
            ax.set_title(f"{row_name}: {metric}" if c == 0 else metric, fontsize=8)
            ax.tick_params(labelsize=7)
            if r == len(panels) - 1:
                ax.set_xlabel("K", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_centroid_heatmap(cz, blocks, title="", ax=None):
    """Archetype x feature mean z-scores (clipped to +-2), with lines between feature blocks."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(8, 0.17 * cz.shape[1]), 0.45 * len(cz) + 1.6))
    im = ax.imshow(cz.to_numpy(), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(cz.shape[1]))
    ax.set_xticklabels(cz.columns, rotation=90, fontsize=5)
    ax.set_yticks(range(len(cz)))
    ax.set_yticklabels([f"A{a}" for a in cz.index], fontsize=7)
    edge = 0
    for cols in list(blocks.values())[:-1]:
        edge += len(cols)
        ax.axvline(edge - 0.5, color="k", lw=0.6)
    ax.set_title(title, fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01).ax.tick_params(labelsize=6)
    ax.figure.tight_layout()
    return ax.figure


def _cluster_points(columns, definitions, locations, gender, group, event_type):
    """Average location (x, y, end_x, end_y) of each cluster column."""
    d = definitions[(definitions["position_group"] == group) & (definitions["event_type"] == event_type)]
    loc = locations[locations["gender"] == gender].set_index("cluster_id")
    by_number = d.set_index("cluster_number")["cluster_id"]
    ids = [by_number[features.column_cluster(c)[1]] for c in columns]
    return loc.loc[ids, ["x", "y", "end_x", "end_y"]].to_numpy()


def plot_archetype_pitches(X, labels, definitions, locations, gender, group, title="", archetype_names=None):
    """One row per archetype, one pitch per event type (see module docstring)."""
    arch = np.unique(labels)
    fig, axes = plt.subplots(len(arch), len(features.EVENT_TYPES),
                             figsize=(2.7 * len(features.EVENT_TYPES), 2.0 * len(arch)), squeeze=False)
    for j, event_type in enumerate(features.EVENT_TYPES):
        cols = [c for c in X.columns if c.startswith(features.SHORT[event_type] + ":")]
        points = _cluster_points(cols, definitions, locations, gender, group, event_type)
        base = X[cols].mean().to_numpy()
        means = np.vstack([X.loc[labels == a, cols].mean().to_numpy() for a in arch])
        lim = max(float(np.abs(means - base).max()), 1e-3)
        norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
        cmap = plt.get_cmap("RdBu_r")
        for i, a in enumerate(arch):
            ax = axes[i, j]
            event_plots.draw_pitch(ax, lw=0.5)
            diff = means[i] - base
            if event_type == "pass":
                for (x, y, ex, ey), share, dv in zip(points, means[i], diff):
                    ax.annotate("", xy=(ex, ey), xytext=(x, y),
                                arrowprops={"arrowstyle": "-|>", "color": cmap(norm(dv)),
                                            "lw": 0.5 + 12 * share, "mutation_scale": 6})
            else:
                ax.scatter(points[:, 0], points[:, 1], s=20 + 700 * means[i], c=diff, cmap=cmap, norm=norm,
                           edgecolors="k", linewidths=0.3, zorder=3)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(TYPE_TITLES[event_type], fontsize=8)
            if j == 0:
                name = archetype_names.get(a, "") if archetype_names else ""
                share = float(np.mean(labels == a))
                ax.set_ylabel(f"A{a} ({share:.0%}) {name}", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_sub_pitches(X, sub, definitions, locations, gender, group, title=""):
    """Version C: one column per event type, one row per sub-archetype of that type (blank below its K).
    X = the full raw feature table of this gender x group (features.feature_table)."""
    n_rows = max(s["k"] for s in sub.values())
    fig, axes = plt.subplots(n_rows, len(features.EVENT_TYPES),
                             figsize=(2.7 * len(features.EVENT_TYPES), 2.0 * n_rows), squeeze=False)
    cmap = plt.get_cmap("RdBu_r")
    for j, event_type in enumerate(features.EVENT_TYPES):
        labels = sub[event_type]["labels"]
        vol = f"volume:{features.SHORT[event_type]}"
        cols = [c for c in X.columns if c.startswith(features.SHORT[event_type] + ":")]
        points = _cluster_points(cols, definitions, locations, gender, group, event_type)
        base = X[cols].mean().to_numpy()
        means = np.vstack([X.loc[labels == a, cols].mean().to_numpy() for a in range(sub[event_type]["k"])])
        lim = max(float(np.abs(means - base).max()), 1e-3)
        norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
        for i in range(n_rows):
            ax = axes[i, j]
            if i >= sub[event_type]["k"]:
                ax.axis("off")
                continue
            event_plots.draw_pitch(ax, lw=0.5)
            diff = means[i] - base
            if event_type == "pass":
                for (x, y, ex, ey), share, dv in zip(points, means[i], diff):
                    ax.annotate("", xy=(ex, ey), xytext=(x, y),
                                arrowprops={"arrowstyle": "-|>", "color": cmap(norm(dv)),
                                            "lw": 0.5 + 12 * share, "mutation_scale": 6})
            else:
                ax.scatter(points[:, 0], points[:, 1], s=20 + 700 * means[i], c=diff, cmap=cmap, norm=norm,
                           edgecolors="k", linewidths=0.3, zorder=3)
            per90 = X.loc[labels == i, vol].mean()
            ax.set_title(f"{TYPE_TITLES[event_type]} {i}: {np.mean(labels == i):.0%}, {per90:.1f}/90",
                         fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_membership_profile(sub, labels, title=""):
    """Version C: for every overall archetype (rows), the share of its players in each sub-archetype."""
    cols, blocks = [], []
    for event_type in features.EVENT_TYPES:
        k = sub[event_type]["k"]
        cols += [f"{features.SHORT[event_type]}{c}" for c in range(k)]
        blocks.append(np.eye(k)[sub[event_type]["labels"]])
    M = np.hstack(blocks)
    arch = np.unique(labels)
    table = np.vstack([M[labels == a].mean(axis=0) for a in arch])
    fig, ax = plt.subplots(figsize=(0.32 * len(cols) + 2, 0.4 * len(arch) + 1.4))
    im = ax.imshow(table, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=6)
    ax.set_yticks(range(len(arch)))
    ax.set_yticklabels([f"A{a} ({np.mean(labels == a):.0%})" for a in arch], fontsize=6)
    edge = 0
    for event_type in features.EVENT_TYPES[:-1]:
        edge += sub[event_type]["k"]
        ax.axvline(edge - 0.5, color="k", lw=0.6)
    ax.set_title(title, fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01).ax.tick_params(labelsize=6)
    fig.tight_layout()
    return fig


def plot_volume(X, labels, title="", ax=None):
    """Mean volume columns per archetype as grouped bars."""
    cols = [c for c in X.columns if c.startswith("volume:")]
    means = X[cols].groupby(labels).mean()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 2.4))
    width = 0.8 / len(means)
    colors = event_plots.cluster_colors(len(means))
    for i, (a, row) in enumerate(means.iterrows()):
        ax.bar(np.arange(len(cols)) + i * width, row.to_numpy(), width, label=f"A{a}", color=colors[i])
    ax.set_xticks(np.arange(len(cols)) + 0.4 - width / 2)
    ax.set_xticklabels([c.split(":")[1] for c in cols], fontsize=7)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, ncol=min(len(means), 6))
    ax.set_title(title, fontsize=9)
    ax.figure.tight_layout()
    return ax.figure


def plot_agreement(table, title="", ax=None):
    """ARI / NMI matrix with the numbers written in."""
    if ax is None:
        _, ax = plt.subplots(figsize=(0.55 * len(table) + 2, 0.5 * len(table) + 1.5))
    ax.imshow(table.to_numpy(), cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(table)))
    ax.set_xticklabels(table.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels(table.index, fontsize=6)
    for i in range(len(table)):
        for j in range(len(table)):
            v = table.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5,
                    color="white" if v < 0.6 else "black")
    ax.set_title(title, fontsize=9)
    ax.figure.tight_layout()
    return ax.figure


def plot_cluster_book(samples, typical, table, gender, event_type, title="", n_show=60, ncols=4):
    """One pitch per cluster of one event type (table = cluster_dictionary.describe_clusters for a group):
    up to n_show sampled events in grey (passes as arrows), the typical event in colour, and the definition."""
    t = table[table["event_type"] == event_type].reset_index(drop=True)
    nrows = int(np.ceil(len(t) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.3 * nrows), squeeze=False)
    s = samples[samples["gender"] == gender]
    typ = typical[typical["gender"] == gender].set_index("cluster_id")
    for ax, (_, r) in zip(axes.ravel(), t.iterrows()):
        event_plots.draw_pitch(ax, lw=0.5)
        ev = s[s["cluster_id"] == r["cluster_id"]].head(n_show)
        one = typ.loc[r["cluster_id"]]
        if event_type == "pass":
            for e in ev.itertuples():
                ax.annotate("", xy=(e.end_x, e.end_y), xytext=(e.x, e.y),
                            arrowprops={"arrowstyle": "-|>", "color": "#9a9a9a", "lw": 0.4, "alpha": 0.5,
                                        "mutation_scale": 5})
            ax.annotate("", xy=(one["end_x"], one["end_y"]), xytext=(one["x"], one["y"]),
                        arrowprops={"arrowstyle": "-|>", "color": "#d62728", "lw": 2.2, "mutation_scale": 12})
        else:
            ax.scatter(ev["x"], ev["y"], s=6, color="#9a9a9a", alpha=0.6)
            ax.scatter([one["x"]], [one["y"]], s=70, color="#d62728", edgecolors="k", zorder=3)
        text = r["definition"].replace(" -> ", "\n")
        if r.get("hand_label", False):        # hand label + the measured numbers underneath
            text += "\n" + r["auto_definition"].split(" -> ", 1)[-1]
        ax.set_title(f"{r['column']}  ({r['share_of_type']:.0%} of the group's {TYPE_TITLES[event_type].lower()})"
                     f"\n{text}", fontsize=7.5)
    for ax in axes.ravel()[len(t):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig
