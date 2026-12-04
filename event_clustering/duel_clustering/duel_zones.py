"""Outcome-aware, left/right-symmetric duel zones.

Standalone port of the team's earlier "multiclass LGBM + folded-y KMeans + L/R split" duel-zone notebook.
This module is the record of how the 16 saved zones (zone_meta.json) were built; the zones themselves are not
refit (duel_runs.py reads the saved ones).

The idea
--------
Chopping the pitch into a fixed grid groups duels by where they happen, not by how they
tend to turn out. Instead:

1. Outcome model. On DEFENSIVE duels only, train a 3-class LightGBM on (x, y) that predicts
   P(beat), P(recovered) and P(stopped) for the defender. Before training, every row is
   duplicated with y -> 80 - y so the model learns a left/right-symmetric surface.
2. Folded clustering. Run KMeans on [x, |y - 40|, P(beat), P(recovered)], standardised.
   Folding y about the midline gives a duel and its mirror image the same feature vector,
   so the two always land in the same cluster. The symmetry comes from the construction,
   not from fixing labels afterwards.
3. L/R split. Clusters whose folded centroid sits out wide (|y - 40| >= 15) are split into
   a top zone and a bottom zone. Centerline clusters stay as one zone.
   Zone count = 2 * n_wing + n_center (K=10 gave 16 zones).
4. Offensive duels. Offensive duels are flipped into the defender's frame,
   (x, y) -> (120 - x, 80 - y), so one zone map covers both duel types.
5. (Optional) Freeze. Rasterise the zones, smooth them, remove small specks and keep the
   raster or polygons as fixed data. New matches are then counted into the frozen zones
   without refitting, so the zone boundaries stay the same from one run to the next.

Coordinates: 0-120 x 0-80 (StatsBomb scale), own goal at x=0.

Two fixes over the original notebook (both small):
  * Probabilities are symmetrised at predict time (the average of (x, y) and (x, 80 - y)).
    Training on mirrored rows makes LGBM only approximately symmetric, so without this a
    new point and its mirror could fall in different zones. The notebook's
    mirror-equality assert reused the original rows' probabilities, so it could not
    catch that.
  * The train/test split for early stopping happens BEFORE mirroring, so a row and its
    mirror can't sit on opposite sides of the split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PITCH_X, PITCH_Y = 120.0, 80.0
Y_LINE = PITCH_Y / 2

# Wyscout duel flag columns (rename here if your schema differs)
COL_TYPE = "groundDuel_duelType"
COL_RECOV = "groundDuel_recoveredPossession"
COL_STOP = "groundDuel_stoppedProgress"

CLASS_NAMES = ["beat", "recovered", "stopped"]   # fixed order -> predict_proba columns


# --------------------------------------------------------------------------- helpers

def flag_bool(df: pd.DataFrame, name: str) -> pd.Series:
    """df[name] as bool with NaN -> False; all-False if the column is missing."""
    if name not in df.columns:
        return pd.Series(False, index=df.index)
    return df[name].fillna(False).astype(bool)


def flip_to_defender_frame(df: pd.DataFrame, x_col="start_x", y_col="start_y") -> pd.DataFrame:
    """Add def_x/def_y/perspective. offensive_duel rows are reflected into the defender's frame."""
    out = df.copy()
    flip = out[COL_TYPE] == "offensive_duel"
    out["def_x"] = np.where(flip, PITCH_X - out[x_col], out[x_col])
    out["def_y"] = np.where(flip, PITCH_Y - out[y_col], out[y_col])
    out["perspective"] = np.where(flip, "attacker", "defender")
    return out


def defensive_outcome(df: pd.DataFrame) -> np.ndarray:
    """3-class label for defensive duels. recovered beats stopped; neither = beat."""
    recovered = flag_bool(df, COL_RECOV)
    stopped = flag_bool(df, COL_STOP) & ~recovered
    return np.select([recovered, stopped], ["recovered", "stopped"], default="beat")


# --------------------------------------------------------------------------- model

class DuelZoneModel:
    def __init__(self, n_clusters: int = 10, border_threshold: float = 15.0,
                 random_state: int = 42, lgbm_params: dict | None = None):
        self.n_clusters = n_clusters
        self.border_threshold = border_threshold   # |y-40| above which a cluster is split L/R
        self.random_state = random_state
        self.lgbm_params = dict(
            objective="multiclass", num_class=3,
            n_estimators=2000, learning_rate=0.05,
            num_leaves=63, min_child_samples=500,
            random_state=random_state, n_jobs=-1, verbose=-1,
        )
        self.lgbm_params.update(lgbm_params or {})

    # ---- outcome model -------------------------------------------------------
    def _fit_outcome_model(self, x, y, labels):
        import lightgbm as lgb
        from sklearn.model_selection import train_test_split

        codes = np.array([CLASS_NAMES.index(l) for l in labels])
        idx_tr, idx_te = train_test_split(np.arange(len(x)), test_size=0.2,
                                          random_state=self.random_state, stratify=codes)

        def mirrored(idx):  # augment AFTER splitting
            X = np.r_[np.c_[x[idx], y[idx]], np.c_[x[idx], PITCH_Y - y[idx]]]
            return X, np.r_[codes[idx], codes[idx]]

        Xtr, ytr = mirrored(idx_tr)
        Xte, yte = mirrored(idx_te)
        self.outcome_model_ = lgb.LGBMClassifier(**self.lgbm_params)
        self.outcome_model_.fit(Xtr, ytr, eval_set=[(Xte, yte)],
                                callbacks=[lgb.early_stopping(30, verbose=False)])

    def predict_outcome_proba(self, x, y) -> np.ndarray:
        """(n, 3) [P(beat), P(recovered), P(stopped)], exactly symmetric in y about 40."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        p = self.outcome_model_.predict_proba(np.c_[x, y])
        pm = self.outcome_model_.predict_proba(np.c_[x, PITCH_Y - y])
        return (p + pm) / 2

    # ---- clustering ------------------------------------------------------------
    def _features(self, x, y):
        p = self.predict_outcome_proba(x, y)
        return np.c_[x, np.abs(np.asarray(y, float) - Y_LINE), p[:, 0], p[:, 1]]

    def fit(self, def_duels: pd.DataFrame, x_col="start_x", y_col="start_y") -> "DuelZoneModel":
        """Fit on DEFENSIVE duels in the defender's own frame."""
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler

        d = def_duels.dropna(subset=[x_col, y_col])
        x, y = d[x_col].to_numpy(float), d[y_col].to_numpy(float)
        self._fit_outcome_model(x, y, defensive_outcome(d))

        # Cluster on the original + mirrored rows, as the notebook does
        xa, ya = np.r_[x, x], np.r_[y, PITCH_Y - y]
        F = self._features(xa, ya)
        self.scaler_ = StandardScaler().fit(F)
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=10,
                              random_state=self.random_state).fit(self.scaler_.transform(F))

        # L/R split table
        centers = self.scaler_.inverse_transform(self.kmeans_.cluster_centers_)
        self.should_split_ = centers[:, 1] >= self.border_threshold
        self.relabel_, nxt = {}, 0
        for c in range(self.n_clusters):
            sides = ("bottom", "top") if self.should_split_[c] else ("merged",)
            for s in sides:
                self.relabel_[(c, s)] = nxt
                nxt += 1
        self.n_zones_ = nxt
        return self

    def assign(self, x, y) -> np.ndarray:
        """Zone id (0-based) for points in the DEFENDER's frame."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        folded = self.kmeans_.predict(self.scaler_.transform(self._features(x, y)))
        split = self.should_split_[folded]
        side_code = np.where(~split, 0, np.where(y < Y_LINE, 1, 2))
        lut = np.full((self.n_clusters, 3), -1)
        for (c, s), z in self.relabel_.items():
            lut[c, {"merged": 0, "bottom": 1, "top": 2}[s]] = z
        return lut[folded, side_code]

    # ---- freezing ----------------------------------------------------------------
    def zone_raster(self, res: float = 0.5, sigma: float = 10.0) -> dict:
        """Smoothed, de-speckled zone raster (notebook cell 29). Store it and stop refitting."""
        from scipy import ndimage

        xs, ys = np.arange(0, PITCH_X + res, res), np.arange(0, PITCH_Y + res, res)
        gx, gy = np.meshgrid(xs, ys)
        Z = self.assign(gx.ravel(), gy.ravel()).reshape(gx.shape)
        N = self.n_zones_

        blur = np.stack([ndimage.gaussian_filter((Z == c).astype(float), sigma=sigma)
                         for c in range(N)])
        Zs = blur.argmax(axis=0)

        keep = np.zeros(Zs.shape, bool)          # keep each zone's largest blob only
        for c in range(N):
            lab, n = ndimage.label(Zs == c)
            if n == 0:
                continue
            sizes = ndimage.sum(np.ones_like(lab), lab, index=range(1, n + 1))
            keep |= lab == int(np.argmax(sizes)) + 1
        idx = ndimage.distance_transform_edt(~keep, return_distances=False, return_indices=True)
        return {"Z": Zs[tuple(idx)].astype(np.int16), "res": res, "n_zones": N}


def classify_raster(raster: dict, x, y) -> np.ndarray:
    """Zone id for (x, y) in the defender's frame by nearest-cell lookup into a frozen raster."""
    Z, res = raster["Z"], raster["res"]
    xi = np.clip(np.rint(np.asarray(x, float) / res).astype(int), 0, Z.shape[1] - 1)
    yi = np.clip(np.rint(np.asarray(y, float) / res).astype(int), 0, Z.shape[0] - 1)
    return Z[yi, xi]
