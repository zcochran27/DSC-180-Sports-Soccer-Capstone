"""Aggregate sanity checks on the 300-match sample (nothing is written to MotherDuck).

    results = plots.run_aggregate(con, sampling.ids(samples, "aggregate"), samples)

Saves to results/plots/:
    share_by_group.png       phase share of in-play time, by gender x season year
    durations.png            phase duration distribution per phase (log scale)
    phases_per_match.png     number of phases per match, by gender
    transition_matrix.png    P(next phase | phase), split by same team / other team in possession
    wyscout_agreement.png    per-match agreement of our transition with Wyscout's transition_* tags
and results/aggregate_*.csv (summary, per-match shares, outliers, transition matrix).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phases_of_play import event_data, segment, tuning
from phases_of_play.config import DEFAULT_CONFIG, PHASE_COLORS, PHASES
from phases_of_play.sampling import RESULTS

PLOTS = RESULTS / "plots"
INK, MUTED, GRID = "#1d2420", "#5e6862", "#d6dbd6"
NICE = {"set_play": "Set play", "direct": "Direct", "transition": "Transition", "finish": "Finish",
        "build_up": "Build-up", "chaotic": "Chaotic"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def label_sample(con, match_ids, config=None, batch=50):
    """Label the matches in batches. Returns (labelled events, phases)."""
    cfg = dict(DEFAULT_CONFIG, **(config or {}))
    labs, phs = [], []
    for k in range(0, len(match_ids), batch):
        ev = event_data.load_events(con, match_ids[k:k + batch])
        lab = segment.final_labels(ev, cfg)  # the stored labels (smoothed by default)
        labs.append(lab)
        phs.append(segment.build_phases(lab, cfg))
    return pd.concat(labs, ignore_index=True), pd.concat(phs, ignore_index=True)


def match_shares(phases):
    """Per match: share of in-play time in each phase (both teams together; contested phases count as chaotic)."""
    t = phases.groupby(["match_id", "phase"])["duration_s"].sum().unstack(fill_value=0.0)
    t = t.reindex(columns=PHASES, fill_value=0.0)
    return t.div(t.sum(axis=1), axis=0)


def outliers(shares, z=3.0):
    """Matches whose share of some phase is more than z standard deviations from the sample mean."""
    zs = (shares - shares.mean()) / shares.std(ddof=0)
    flagged = zs.abs().gt(z).any(axis=1)
    out = shares[flagged].copy()
    out["worst_phase"] = zs[flagged].abs().idxmax(axis=1)
    out["worst_z"] = zs[flagged].abs().max(axis=1)
    return out.sort_values("worst_z", ascending=False)


def transition_matrix(phases):
    """Rows: phase. Columns: next phase, split by whether the same team or the other team has the ball next.
    Only consecutive phases in the same period; contested (no team) phases are skipped on both sides."""
    ph = phases[phases["team_in_possession_id"].notna()].sort_values(["match_id", "phase_id"])
    nxt = ph.groupby("match_id").shift(-1)
    same_period = nxt["period"] == ph["period"]
    rows = pd.DataFrame({
        "phase": ph["phase"],
        "next": np.where(nxt["team_in_possession_id"] == ph["team_in_possession_id"], "same: ", "other: ")
        + nxt["phase"].astype(str),
    })[same_period.fillna(False).to_numpy()]
    m = pd.crosstab(rows["phase"], rows["next"], normalize="index")
    cols = [f"same: {p}" for p in PHASES] + [f"other: {p}" for p in PHASES]
    return m.reindex(index=PHASES, columns=cols, fill_value=0.0)


def wyscout_agreement(labelled):
    """Per match: F1 of our transition possessions vs Wyscout's transition_* possessions (shot possessions
    excluded, see tuning.py)."""
    pt = tuning.possession_table(labelled)
    pt = pt[~pt["has_shot"]]
    rows = []
    for mid, g in pt.groupby("match_id"):
        p, r, f1, acc = tuning._scores(g["ours"], g["wyscout"])
        rows.append({"match_id": mid, "precision": p, "recall": r, "f1": f1})
    return pd.DataFrame(rows)


# --- figures -----------------------------------------------------------------------

def plot_share_by_group(shares, meta, path):
    df = shares.join(meta.set_index("match_id")[["gender", "season_year"]])
    g = df.groupby(["gender", "season_year"])[PHASES].mean()
    n = df.groupby(["gender", "season_year"]).size()
    labels = [f"{'Women' if gd == 'female' else 'Men'} {yr}  (n={n[(gd, yr)]})" for gd, yr in g.index]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(g) + 1.6))
    left = np.zeros(len(g))
    for p in PHASES:
        vals = g[p].to_numpy() * 100
        ax.barh(labels, vals, left=left, color=PHASE_COLORS[p], edgecolor="white", linewidth=1.5, label=NICE[p])
        for y, (l, v) in enumerate(zip(left, vals)):
            if v >= 6:
                ax.text(l + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white")
        left += vals
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of in-play time (%)", color=MUTED, fontsize=9)
    ax.set_title("Phase share of in-play time, by gender and season", loc="left", fontsize=11, color=INK)
    ax.legend(ncol=6, loc="upper left", bbox_to_anchor=(0, -0.08 - 1.2 / (len(g) + 4)), frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_durations(phases, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    data = [phases.loc[phases["phase"] == p, "duration_s"].clip(lower=0.1).to_numpy() for p in PHASES]
    bp = ax.boxplot(data, vert=False, whis=(5, 95), showfliers=False, patch_artist=True, widths=0.55,
                    medianprops={"color": INK, "linewidth": 1.5})
    for patch, p in zip(bp["boxes"], PHASES):
        patch.set_facecolor(PHASE_COLORS[p])
        patch.set_edgecolor(PHASE_COLORS[p])
    ax.set_yticks(range(1, len(PHASES) + 1), [f"{NICE[p]}  (n={len(d)})" for p, d in zip(PHASES, data)])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100], ["0.5", "1", "2", "5", "10", "20", "50", "100"])
    ax.set_xlabel("Phase duration (s, log scale) · box = middle 50%, whiskers = 5th-95th percentile",
                  color=MUTED, fontsize=9)
    ax.set_title("How long each phase lasts", loc="left", fontsize=11, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_phases_per_match(phases, meta, path):
    per = phases.groupby("match_id").size().rename("n").to_frame().join(meta.set_index("match_id")["gender"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharex=True, sharey=True)
    bins = np.linspace(per["n"].min(), per["n"].max(), 25)
    for ax, gd in zip(axes, ["male", "female"]):
        v = per.loc[per["gender"] == gd, "n"]
        ax.hist(v, bins=bins, color="#0072b2", edgecolor="white", linewidth=1)
        ax.axvline(v.median(), color=INK, linewidth=1.2)
        ax.text(v.median(), ax.get_ylim()[1] * 0.95, f" median {v.median():.0f}", fontsize=8, color=INK, va="top")
        ax.set_title(f"{'Men' if gd == 'male' else 'Women'} (n={len(v)} matches)", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Phases per match (both teams)", color=MUTED, fontsize=9)
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_transition_matrix(mat, path):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(mat.to_numpy() * 100, cmap="Blues", vmin=0, vmax=max(40, mat.to_numpy().max() * 100),
                   aspect="auto")
    ax.set_xticks(range(mat.shape[1]), [c.replace("same: ", "").replace("other: ", "") for c in mat.columns],
                  rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(mat.shape[0]), [NICE[p] for p in mat.index], fontsize=9)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iat[i, j] * 100
            if v >= 1:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 25 else INK)
    ax.axvline(len(PHASES) - 0.5, color=INK, linewidth=1)
    ax.text(len(PHASES) / 2 - 0.5, -0.9, "next phase: same team keeps the ball", ha="center", fontsize=9, color=MUTED)
    ax.text(len(PHASES) * 1.5 - 0.5, -0.9, "next phase: other team has the ball", ha="center", fontsize=9, color=MUTED)
    ax.set_title("What follows each phase (% of row)", loc="left", fontsize=11, color=INK, pad=22)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01).ax.tick_params(labelsize=8, colors=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_wyscout_agreement(agree, meta, path):
    df = agree.merge(meta[["match_id", "gender"]], on="match_id")
    fig, ax = plt.subplots(figsize=(8, 3))
    for k, (gd, name) in enumerate([("male", "Men"), ("female", "Women")]):
        for j, (col, c) in enumerate([("precision", "#0072b2"), ("recall", "#d55e00"), ("f1", INK)]):
            v = df.loc[df["gender"] == gd, col]
            y = k * 4 + j
            ax.boxplot([v], positions=[y], vert=False, widths=0.6, showfliers=False, patch_artist=True,
                       boxprops={"facecolor": "white", "edgecolor": c}, medianprops={"color": c, "linewidth": 2},
                       whiskerprops={"color": c}, capprops={"color": c})
            ax.text(1.01, y, f"{name} {col} · median {v.median():.2f}", va="center", fontsize=8, color=MUTED,
                    transform=ax.get_yaxis_transform())
    ax.set_yticks([])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Per-match agreement with Wyscout transition_* possessions (shot possessions excluded)",
                  color=MUTED, fontsize=9)
    ax.set_title("Transition vs Wyscout tags", loc="left", fontsize=11, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_aggregate(con, match_ids, samples, config=None):
    PLOTS.mkdir(parents=True, exist_ok=True)
    meta = samples[samples["match_id"].isin(match_ids)][["match_id", "gender", "season_year"]]
    labelled, phases = label_sample(con, match_ids, config)
    shares = match_shares(phases)
    mat = transition_matrix(phases)
    agree = wyscout_agreement(labelled)
    summary = pd.DataFrame({
        "share_of_time": shares.mean(),
        "phases_per_match": phases.groupby(["match_id", "phase"]).size().unstack(fill_value=0)
                                  .reindex(columns=PHASES, fill_value=0).mean(),
        "median_duration_s": phases.groupby("phase")["duration_s"].median(),
        "median_events": phases.groupby("phase")["n_events"].median(),
        "share_zero_duration": phases.assign(z=phases["duration_s"] <= 0).groupby("phase")["z"].mean(),
    }).reindex(PHASES)
    out = outliers(shares)
    summary.to_csv(RESULTS / "aggregate_summary.csv")
    shares.to_csv(RESULTS / "aggregate_match_shares.csv")
    out.to_csv(RESULTS / "aggregate_outliers.csv")
    mat.to_csv(RESULTS / "aggregate_transition_matrix.csv")
    agree.to_csv(RESULTS / "aggregate_wyscout_agreement.csv", index=False)
    plot_share_by_group(shares, meta, PLOTS / "share_by_group.png")
    plot_durations(phases, PLOTS / "durations.png")
    plot_phases_per_match(phases, meta, PLOTS / "phases_per_match.png")
    plot_transition_matrix(mat, PLOTS / "transition_matrix.png")
    plot_wyscout_agreement(agree, meta, PLOTS / "wyscout_agreement.png")
    return {"labelled": labelled, "phases": phases, "shares": shares, "summary": summary, "outliers": out,
            "transition_matrix": mat, "wyscout_agreement": agree}
