import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, FancyArrowPatch, Rectangle, Arc, Circle

OUT = "/home/claude/figs/out/"
import os; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold"})
RAW = "#9a9a9a"; ADJ = "#1f5fa8"; ACC2 = "#d9822b"

def save(fig, name):
    fig.savefig(OUT + name + ".pdf", bbox_inches="tight")
    fig.savefig(OUT + name + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)

# ------------------------------------------------------------------ 1. possession
qb = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
poss = {
 "female": dict(int=([4.380,4.390,4.386,4.390,4.294,4.172,3.969,3.675,3.327,3.039],[4.241,4.233,4.231,4.268,4.236,4.243,4.262,4.241,4.205,4.354]),
                dd=([8.468,8.595,8.436,8.208,7.857,7.402,6.827,6.179,5.594,4.630],[7.757,7.751,7.651,7.646,7.627,7.626,7.638,7.630,7.804,7.605]),
                pas=([17.50,20.88,23.58,26.09,28.75,31.68,35.42,39.62,44.15,50.33],[29.82,30.36,30.27,30.12,30.30,30.32,30.30,30.26,30.21,31.31]),
                pp=([4.464,5.088,5.563,6.011,6.398,6.787,7.180,7.548,7.872,8.394],[6.607,6.590,6.578,6.581,6.596,6.624,6.634,6.629,6.573,6.610]),
                acc=([35.35,42.46,47.39,51.59,55.29,59.75,64.32,69.28,74.29,81.25],[48.5,52.31,54.4,55.6,56.71,58.37,59.58,60.84,61.8,64.85])),
 "male": dict(int=([4.230,4.070,3.930,3.896,3.745,3.573,3.358,3.183,2.954,2.495],[3.751,3.693,3.636,3.692,3.658,3.656,3.632,3.672,3.682,3.497]),
              dd=([7.075,7.100,7.039,6.945,6.727,6.424,6.056,5.601,5.171,4.335],[6.620,6.606,6.589,6.599,6.570,6.576,6.568,6.533,6.624,6.483]),
              pas=([17.77,21.79,24.65,27.50,31.20,34.88,38.62,43.35,47.96,54.74],[31.69,33.54,33.31,32.74,33.22,33.14,32.85,33.17,33.09,33.28]),
              pp=([4.214,4.838,5.251,5.701,6.173,6.627,7.072,7.504,7.958,8.396],[6.469,6.459,6.398,6.374,6.417,6.412,6.359,6.321,6.343,6.352]),
              acc=([49.4,55.83,59.75,63.43,66.65,69.91,72.94,76.25,78.89,83.16],[63.01,65.08,65.98,66.86,67.81,68.84,69.52,70.44,70.54,71.97])),
}
titles = dict(int="Interceptions", dd="Defensive duels", pas="Passes", pp="Progressive passes", acc="Progressive pass accuracy (%)")
x = [q * 100 + 2.5 for q in qb]
fig, axes = plt.subplots(2, 5, figsize=(15, 5.4), sharex=True)
for r, g in enumerate(["female", "male"]):
    for c, k in enumerate(["int", "dd", "pas", "pp", "acc"]):
        ax = axes[r, c]
        raw, adj = poss[g][k]
        ax.plot(x, raw, "-o", color=RAW, ms=3.5, lw=1.6, label="Observed")
        ax.plot(x, adj, "-o", color=ADJ, ms=3.5, lw=2, label="Adjusted (reference game)")
        ax.axvline(50, color="#cccccc", lw=0.8, ls="--", zorder=0)
        lo = min(min(raw), min(adj)); hi = max(max(raw), max(adj)); pad = (hi - lo) * 0.12
        ax.set_ylim(max(0, lo - pad), hi + pad)
        if r == 0: ax.set_title(titles[k])
        if c == 0: ax.set_ylabel(("Women" if g == "female" else "Men") + "\nper 90 (pooled)")
        if c == 4: ax.set_ylabel("completed / attempted")
        if r == 1: ax.set_xlabel("Team possession (%)")
axes[0, 0].legend(frameon=False, fontsize=8.5, loc="lower left")
fig.suptitle("The player-match model removes the possession link in counts; the accuracy model shrinks it in pass accuracy", fontsize=12, fontweight="bold", y=1.0)
fig.text(0.5, -0.03, "Rows adjusted by the final Poisson rate / accuracy model (wyscout.player_match_adjusted_stats), Fall 2021–2025, 15+ minutes, outfield. "
         "Possession bins of 5 points; <30% and ≥70% pooled at the ends.", ha="center", fontsize=8, color="#555")
fig.tight_layout()
save(fig, "fig_context_possession")

# ------------------------------------------------------------------ 2. opponent strength
dec = list(range(1, 11))
opp = {
 "female": dict(elo=[1170,1291,1364,1432,1491,1552,1614,1692,1796,1990],
   xg=([.1763,.1497,.1449,.1413,.1305,.1224,.1154,.1111,.1021,.0906],[.1287,.1224,.1231,.1236,.1190,.1162,.1135,.1153,.1144,.1185]),
   pas=([32.31,31.79,31.80,31.85,31.40,31.32,30.81,30.42,29.95,28.81],[29.78,30.14,30.32,30.28,30.27,30.51,30.18,30.32,30.37,30.58]),
   dd=([6.745,7.193,7.254,7.349,7.515,7.631,7.556,7.677,7.768,7.725],[7.396,7.652,7.636,7.709,7.779,7.823,7.686,7.705,7.674,7.402]),
   acc=([64.2,61.84,61.05,60.69,59.24,58.48,58.12,56.93,55.66,53.51],[59.61,58.66,58.39,58.16,57.34,57.19,57.14,56.72,56.46,56.23])),
 "male": dict(elo=[1265,1364,1418,1458,1496,1534,1574,1620,1683,1774],
   xg=([.1635,.1487,.1386,.1308,.1266,.1210,.1140,.1090,.1010,.0877],[.1238,.1255,.1224,.1200,.1206,.1210,.1186,.1189,.1175,.1143]),
   pas=([36.80,35.41,34.86,34.76,34.49,33.73,33.07,32.69,31.88,29.26],[32.78,32.75,32.76,32.95,33.27,33.33,33.07,33.31,33.73,32.65]),
   dd=([6.192,6.190,6.326,6.337,6.391,6.502,6.525,6.473,6.619,6.587],[6.700,6.543,6.624,6.590,6.588,6.633,6.619,6.518,6.559,6.404]),
   acc=([72.89,71.77,71.03,70.5,70.01,68.81,67.85,67.64,66.16,63.18],[68.83,69,68.84,68.72,68.7,68.18,67.7,68.04,67.69,66.43])),
}
fig, axes = plt.subplots(2, 4, figsize=(14, 5.4), sharex=True)
for r, g in enumerate(["female", "male"]):
    for c, (k, t) in enumerate([("xg", "xG"), ("pas", "Passes"), ("dd", "Defensive duels"), ("acc", "Progressive pass accuracy (%)")]):
        ax = axes[r, c]; raw, adj = opp[g][k]
        ax.plot(dec, raw, "-o", color=RAW, ms=3.5, lw=1.6, label="Observed")
        ax.plot(dec, adj, "-o", color=ADJ, ms=3.5, lw=2, label="Adjusted")
        lo = min(min(raw), min(adj)); hi = max(max(raw), max(adj)); pad = (hi - lo) * 0.15
        ax.set_ylim(max(0, lo - pad), hi + pad)
        if r == 0: ax.set_title(t if k == "acc" else t + " per 90")
        if c == 0: ax.set_ylabel("Women" if g == "female" else "Men")
        ax.set_xticks(dec)
        if r == 1: ax.set_xlabel("Opponent pre-match Elo decile (1 = weakest)")
axes[0, 0].legend(frameon=False, fontsize=8.5)
fig.suptitle("Adjustment flattens the opponent-strength trend; defensive duels and pass accuracy keep a small slope", fontsize=12, fontweight="bold", y=1.0)
fig.text(0.5, -0.03, "Same rows as the possession figure. Deciles use the Elo stored on wyscout.matches; the model itself used a locally rebuilt pre-match Elo (no goal-margin term).",
         ha="center", fontsize=8, color="#555")
fig.tight_layout()
save(fig, "fig_context_opponent")

# ------------------------------------------------------------------ 3. low-minute distributions
hist_rows = """aer,full,0,29;aer,full,5,101;aer,full,10,249;aer,full,15,559;aer,full,20,1001;aer,full,25,1619;aer,full,30,2311;aer,full,35,2953;aer,full,40,3537;aer,full,45,3723;aer,full,50,3856;aer,full,55,3388;aer,full,60,2478;aer,full,65,1466;aer,full,70,659;aer,full,75,254;aer,full,80,79;aer,full,85,14;aer,full,90,7;
aer,raw,0,33;aer,raw,5,82;aer,raw,10,109;aer,raw,15,215;aer,raw,20,286;aer,raw,25,452;aer,raw,30,449;aer,raw,35,468;aer,raw,40,545;aer,raw,45,373;aer,raw,50,590;aer,raw,55,258;aer,raw,60,291;aer,raw,65,125;aer,raw,70,108;aer,raw,75,45;aer,raw,80,34;aer,raw,85,6;aer,raw,90,12;aer,raw,95,0;aer,raw,100,3;
aer,ridge,0,1;aer,ridge,10,10;aer,ridge,15,45;aer,ridge,20,148;aer,ridge,25,347;aer,ridge,30,617;aer,ridge,35,764;aer,ridge,40,791;aer,ridge,45,682;aer,ridge,50,508;aer,ridge,55,315;aer,ridge,60,161;aer,ridge,65,26;aer,ridge,70,1;
prog,full,0,144;prog,full,1,976;prog,full,2,1739;prog,full,3,2368;prog,full,4,3175;prog,full,5,3590;prog,full,6,3658;prog,full,7,3385;prog,full,8,3185;prog,full,9,2569;prog,full,10,1771;prog,full,11,1113;prog,full,12,614;prog,full,13,268;prog,full,14,123;prog,full,15,43;prog,full,16,12;prog,full,17,6;
prog,raw,0,375;prog,raw,1,1012;prog,raw,2,1490;prog,raw,3,1595;prog,raw,4,1537;prog,raw,5,1410;prog,raw,6,1146;prog,raw,7,859;prog,raw,8,660;prog,raw,9,484;prog,raw,10,345;prog,raw,11,191;prog,raw,12,126;prog,raw,13,81;prog,raw,14,50;prog,raw,15,32;prog,raw,16,23;prog,raw,17,12;prog,raw,18,3;prog,raw,19,1;prog,raw,20,3;
prog,ridge,0,25;prog,ridge,1,590;prog,ridge,2,1314;prog,ridge,3,1571;prog,ridge,4,1773;prog,ridge,5,1589;prog,ridge,6,1256;prog,ridge,7,1095;prog,ridge,8,976;prog,ridge,9,689;prog,ridge,10,350;prog,ridge,11,134;prog,ridge,12,59;prog,ridge,13,11;prog,ridge,14,3;
shots,full,0,5067;shots,full,0.25,5154;shots,full,0.5,3743;shots,full,0.75,2683;shots,full,1,2132;shots,full,1.25,1842;shots,full,1.5,1663;shots,full,1.75,1413;shots,full,2,1220;shots,full,2.25,1000;shots,full,2.5,768;shots,full,2.75,587;shots,full,3,467;shots,full,3.25,334;shots,full,3.5,195;shots,full,3.75,170;shots,full,4,107;shots,full,4.25,61;shots,full,4.5,47;shots,full,4.75,31;shots,full,5,55;
shots,raw,0,2187;shots,raw,0.25,1613;shots,raw,0.5,1353;shots,raw,0.75,1181;shots,raw,1,1119;shots,raw,1.25,740;shots,raw,1.5,775;shots,raw,1.75,580;shots,raw,2,470;shots,raw,2.25,362;shots,raw,2.5,284;shots,raw,2.75,215;shots,raw,3,146;shots,raw,3.25,107;shots,raw,3.5,78;shots,raw,3.75,55;shots,raw,4,47;shots,raw,4.25,32;shots,raw,4.5,24;shots,raw,4.75,17;shots,raw,5,50;
shots,ridge,0,1223;shots,ridge,0.25,1675;shots,ridge,0.5,1283;shots,ridge,0.75,1195;shots,ridge,1,1270;shots,ridge,1.25,1325;shots,ridge,1.5,1215;shots,ridge,1.75,858;shots,ridge,2,617;shots,ridge,2.25,339;shots,ridge,2.5,221;shots,ridge,2.75,82;shots,ridge,3,62;shots,ridge,3.25,35;shots,ridge,3.5,17;shots,ridge,3.75,9;shots,ridge,4,5;shots,ridge,4.25,2;shots,ridge,4.5,2"""
H = pd.DataFrame([r.split(",") for r in hist_rows.replace("\n", "").split(";")], columns=["stat", "grp", "b", "n"])
H["b"] = H.b.astype(float); H["n"] = H.n.astype(float)
spec = [("shots", "Shots per 90", 0.25, "5+"), ("prog", "Progressive passes per 90", 1, "20+"), ("aer", "Aerial duels won (%)", 5, None)]
style = {"full": ("#1f5fa8", "Full season (900+ min), adjusted", 2.2, "-"),
         "raw": ("#9a9a9a", "150–375 min, observed", 1.6, "-"),
         "ridge": ("#d9822b", "150–375 min, ridge estimate", 2.2, "-")}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, (s, t, w, _) in zip(axes, spec):
    for grp in ["raw", "full", "ridge"]:
        d = H[(H.stat == s) & (H.grp == grp)].sort_values("b")
        dens = d.n / d.n.sum() / w
        col, lab, lw, ls = style[grp]
        ax.step(d.b + w / 2, dens, where="mid", color=col, lw=lw, label=lab)
        if grp == "raw": ax.fill_between(d.b + w / 2, dens, step="mid", color=col, alpha=0.15)
    ax.set_title(t); ax.set_yticks([])
axes[0].set_ylabel("Density")
axes[0].legend(frameon=False, fontsize=8.5)
fig.suptitle("Ridge estimates for 150–375 minute seasons sit inside the full-season range", fontsize=12, fontweight="bold", y=1.04)
fig.text(0.5, -0.06, "wyscout.player_term_gold_stats, Fall 2021–2026, outfield, men and women pooled. Observed = raw per 90 of the short season; "
         "ridge = final_* columns. Last bin of shots / progressive passes pools the tail.", ha="center", fontsize=8, color="#555")
fig.tight_layout()
save(fig, "fig_lowmin_distributions")

# ------------------------------------------------------------------ 4. low-minute validation chart
fig, ax = plt.subplots(figsize=(6.2, 3.4))
bins = ["0–375", "375–625", "625–750"]
vals = {"Women, observed": [1.595, .744, .537], "Women, ridge": [.787, .574, .471],
        "Men, observed": [1.635, .765, .558], "Men, ridge": [.808, .590, .488]}
xx = np.arange(3); wbar = 0.19
cols = ["#bdbdbd", "#1f5fa8", "#8c8c8c", "#6fa0d8"]
for i, (k, v) in enumerate(vals.items()):
    b = ax.bar(xx + (i - 1.5) * wbar, v, wbar, color=cols[i], label=k)
    for rect, val in zip(b, v):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.02, f"{val:.2f}", ha="center", fontsize=7.5)
ax.axhline(1, color="#cccccc", lw=0.8, ls="--"); ax.text(2.45, 1.01, "error = SD of truth", fontsize=7.5, color="#777", ha="right", va="bottom")
ax.set_xticks(xx); ax.set_xticklabels(bins); ax.set_xlabel("Minutes in the low-minute sample")
ax.set_ylabel("Median normalized RMSE")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
ax.set_title("Ridge halves the error of a sub-375-minute per-90", loc="left")
fig.tight_layout()
save(fig, "fig_lowmin_validation")

# ------------------------------------------------------------------ 5. pitch helpers
def pitch(ax, L=100, W=100, color="#bbbbbb"):
    ax.add_patch(Rectangle((0, 0), L, W, fill=False, ec=color, lw=1))
    ax.plot([L / 2, L / 2], [0, W], color=color, lw=1)
    for x0, d in [(0, 1), (L, -1)]:
        ax.add_patch(Rectangle((x0 if d == 1 else x0 - 16, 19), 16, 62, fill=False, ec=color, lw=1))
        ax.add_patch(Rectangle((x0 if d == 1 else x0 - 6, 37), 6, 26, fill=False, ec=color, lw=1))
    ax.add_patch(Circle((L / 2, W / 2), 9, fill=False, ec=color, lw=1))
    ax.set_xlim(-2, L + 2); ax.set_ylim(W + 2, -2); ax.set_aspect(0.68); ax.axis("off")

passes = pd.DataFrame([
 ("Central Midfielders",0,0,0,10633,35,66.9,54.7,69.5),("Central Midfielders",1,0,1,7283,36.3,65.3,33.5,41.1),("Central Midfielders",2,0,2,7467,36.2,65.1,31.7,79.5),
 ("Central Midfielders",3,1,0,14887,64,29,75.2,17.7),("Central Midfielders",4,1,1,13898,66.6,27.7,71.5,53.1),("Central Midfielders",5,1,2,7719,65.3,25.8,54,24.3),
 ("Central Midfielders",6,2,0,15249,34.5,28.6,53.9,27.8),("Central Midfielders",7,2,1,11127,35.5,29.7,32.3,52.5),("Central Midfielders",8,2,2,10319,35.2,30.2,30.9,16.2),
 ("Central Midfielders",9,3,0,9621,64.1,68.9,74.8,81),("Central Midfielders",10,3,1,7993,66.6,70.1,72.2,44.1),("Central Midfielders",11,3,2,4636,65.2,71.8,54,73),
 ("Wingers",0,0,0,6457,65,17.8,70,41),("Wingers",1,0,1,5103,64.3,15.7,52.9,19.2),("Wingers",2,0,2,5204,64.5,19.2,77.4,15.4),
 ("Wingers",3,1,0,5790,32.8,18.3,52.4,23.6),("Wingers",4,1,1,4390,35.9,17.4,36,37.5),("Wingers",5,1,2,4151,36.4,16.7,27.4,15.4),
 ("Wingers",6,2,0,5460,87.2,16.7,88.7,48.6),("Wingers",7,2,1,3038,85.8,15.4,75.6,19.3),("Wingers",8,2,2,1753,82.4,18.8,91.1,14.8),
 ("Wingers",9,3,0,3153,59,60.8,68.8,76.2),("Wingers",10,3,1,2542,64.2,68.6,71.4,45.9),("Wingers",11,3,2,2111,63,67.4,52.8,66.1)],
 columns=["group","c","zone","shape","n","x","y","ex","ey"])
shots = pd.DataFrame([(0,544,91.5,50.4),(1,391,88.9,35.1),(2,403,89,64.8),(3,375,77.5,38),(4,335,77.6,62.1)], columns=["c","n","x","y"])
ZC = ["#1f5fa8", "#d9822b", "#3a9d5d", "#8e5ba8"]

meta = json.load(open("/mnt/user-data/uploads/DSC-180-Sports-Soccer-Capstone/event_clustering/duel_clustering/zone_meta.json"))

fig = plt.figure(figsize=(13, 3.3))
gs = fig.add_gridspec(1, 3, wspace=0.08)
for i, grp in enumerate(["Central Midfielders", "Wingers"]):
    ax = fig.add_subplot(gs[0, i]); pitch(ax)
    d = passes[passes.group == grp]; tot = d.n.sum()
    for _, r in d.iterrows():
        share = r.n / tot
        ax.add_patch(FancyArrowPatch((r.x, r.y), (r.ex, r.ey), arrowstyle="-|>", mutation_scale=9,
                     color=ZC[int(r.zone)], lw=0.8 + share * 30, alpha=0.9))
        ax.plot(r.x, r.y, "o", color=ZC[int(r.zone)], ms=3)
    ax.set_title(f"Pass clusters, {grp.lower()}", fontsize=10)
    ax.annotate("", xy=(70, 106), xytext=(30, 106), arrowprops=dict(arrowstyle="->", color="#777"), annotation_clip=False)
    ax.text(50, 111, "attacking direction", ha="center", fontsize=8, color="#777")
ax = fig.add_subplot(gs[0, 2])
# duel zones: defender frame, 120x80, own goal left
for k, poly in meta["polygons"].items():
    if not poly: continue
    p = np.array(poly)
    ax.add_patch(Polygon(p, closed=True, fc=meta["colors"][int(k)], ec="white", lw=0.8, alpha=0.85))
    cx, cy = meta["centroids"][k]
    ax.text(cx, cy, k, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#222")
ax.add_patch(Rectangle((0, 0), 120, 80, fill=False, ec="#888", lw=1)); ax.plot([60, 60], [0, 80], color="#888", lw=0.8)
ax.set_xlim(-2, 122); ax.set_ylim(82, -2); ax.set_aspect(1); ax.axis("off")
ax.set_title("Ground-duel zones (defender's frame)", fontsize=10)
fig.suptitle("Passes are clustered into 4 start zones \u00d7 3 shapes; duels into 16 zones that split by likely outcome",
             fontsize=11.5, fontweight="bold", y=1.08)
fig.text(0.5, -0.06, "Pass arrows = mean start → mean end of each of the 12 clusters (3% sample of wyscout.event_clusters, both genders; "
         "right-sided positions mirrored). Arrow width ∝ share of passes. Colour = start zone.", ha="center", fontsize=8, color="#555")
save(fig, "fig_event_clusters")

# ------------------------------------------------------------------ 6. archetypes example
names = pd.read_csv("/mnt/user-data/uploads/DSC-180-Sports-Soccer-Capstone/player_archetypes/archetype_names.csv")
sel = names[(names.gender == "female") & (names.group == "Center Backs")].copy()
fig, axes = plt.subplots(1, 3, figsize=(13, 3.2), gridspec_kw=dict(wspace=1.15))
import textwrap
for ax, dim in zip(axes, ["offense", "defense", "passing"]):
    d = sel[sel.dimension == dim].sort_values("share")
    labels = ["\n".join(textwrap.wrap(n, 34)) for n in d.name]
    ax.barh(range(len(d)), d.share * 100, color=ADJ, height=0.6)
    for j, v in enumerate(d.share * 100):
        ax.text(v + 1, j, f"{v:.0f}%", va="center", fontsize=8)
    ax.set_yticks(range(len(d))); ax.set_yticklabels(labels, fontsize=7.4)
    ax.set_xlim(0, max(d.share * 100) * 1.25); ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title(dim.capitalize() + f" ({len(d)} archetypes)", fontsize=10)
fig.suptitle("Example: women's center backs get one offensive, one defensive and one passing archetype", fontsize=11.5, fontweight="bold", y=1.06)
fig.text(0.5, -0.04, "Share of 2021–2025 player-seasons with ≥270 minutes at center back. Names from player_archetypes/archetype_names.csv.",
         ha="center", fontsize=8, color="#555")
save(fig, "fig_archetypes_example")

# ------------------------------------------------------------------ 7. pipeline overview
fig, ax = plt.subplots(figsize=(12, 3.6)); ax.axis("off"); ax.set_xlim(-1, 122); ax.set_ylim(-2, 36)
def box(x, y, w, h, title, body, fc="#ffffff", ec="#888"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=9.5, fontweight="bold")
    ax.text(x + w / 2, y + h / 2 - 2.4, body, ha="center", va="center", fontsize=7.6, color="#333", linespacing=1.35)
def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#666", lw=1.2))
box(0, 20, 18, 14, "Wyscout events\n& match stats", "Fall 2021–2026\nmen / women separate")
box(23, 23, 22, 11, "Event models", "VAEP (3/10 CatBoost)\nxPass, xDuel (LightGBM)\nchance origins", fc="#f3f6fb")
box(23, 8, 22, 12, "Team strength", "Pre-match Elo\n(opponent strength)", fc="#f3f6fb")
box(51, 16, 24, 18, "1. Context adjustment", "Poisson rate model per position\n(counts) + accuracy model\n(success rates) + linear model\n(VAEP) → 50% possession,\naverage opponent, neutral venue", fc="#e7eef8", ec=ADJ)
box(81, 16, 20, 18, "2. Minutes model", "Ridge on adjusted per-90\n150–750 min → estimate\nof a 900+ min profile\n750+ keep adjusted", fc="#e7eef8", ec=ADJ)
box(106, 16, 14, 18, "Gold table", "raw / adj / final\nper 90 + rates\n66,668 player-\nseasons", fc="#fdf1e4", ec=ACC2)
box(51, -1, 50, 13, "3. Event clustering", "K-means on shots and aerials; 4–5 pass zones × 3 shapes\n16 outcome-aware duel zones\none cluster label per event (wyscout.event_clusters)", fc="#e7eef8", ec=ADJ)
arrow(18, 27, 23, 28.5); arrow(18, 24, 23, 15); arrow(45, 28.5, 51, 27); arrow(45, 14, 51, 21)
arrow(75, 25, 81, 25); arrow(101, 25, 106, 25); ax.plot([9, 9, 49.5], [20, 5.5, 5.5], color="#666", lw=1.2); arrow(49, 5.5, 51, 5.5)
ax.set_title("Final pipeline (gold_stats/): every player stat passes through steps 1–2; step 3 labels each event with its cluster",
             fontsize=11, fontweight="bold", loc="left")
save(fig, "fig_pipeline")
print("ok", os.listdir(OUT))
