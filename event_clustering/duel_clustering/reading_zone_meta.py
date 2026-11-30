
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ZONE_META_PATH = Path(__file__).resolve().parent / "zone_meta.json"

# ---------------------------------------------------------------------------
# Zach's pipeline -- hyperparameters copied verbatim from
# UCSD-Soccer-Analytics-Team/notebooks/clusteringSymm_Model.ipynb, cell 15.
# ---------------------------------------------------------------------------

RASTER_RES = 0.5           # pitch units per grid step (matches the notebook's coach-facing map)

# ---------------------------------------------------------------------------
# Zone shapes -- cosmetic only. Real events never go through this raster; see `classify`.
# ---------------------------------------------------------------------------


def zone_grid() -> tuple[np.ndarray, np.ndarray]:
    """The standard raster the zone definition lives on. One place, so the frozen raster,
    the traced polygons and the lookup can never disagree about cell geometry."""
    xs = np.arange(0, 120 + RASTER_RES, RASTER_RES)
    ys = np.arange(0, 80 + RASTER_RES, RASTER_RES)
    return np.meshgrid(xs, ys)


def _points_in_polygon(poly: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Even-odd ray casting, vectorised. Avoids a matplotlib dependency for what is a
    dozen lines of arithmetic, so rebuilding the stats needs only requirements.txt."""
    x, y = poly[:, 0], poly[:, 1]
    inside = np.zeros(px.shape, dtype=bool)
    for i in range(len(poly)):
        j = i - 1
        straddles = (y[i] > py) != (y[j] > py)
        dy = y[j] - y[i]
        if dy == 0:
            continue   # horizontal edge: `straddles` is False everywhere along it anyway
        xint = (x[j] - x[i]) * (py - y[i]) / dy + x[i]
        inside ^= straddles & (px < xint)
    return inside


def zones_from_polygons(polys: dict[int, list], n_zones: int) -> dict:
    """Rasterise stored zone polygons into a per-cell lookup.

    The polygons ARE the zone definition: whatever the coach sees drawn is what events get
    counted in. Cells left over between simplified boundaries (RDP moves an edge by up to
    RDP_EPSILON) go to the nearest zone, so the pitch is covered exactly once.
    """
    from scipy import ndimage

    gx, gy = zone_grid()
    Z = np.full(gx.shape, -1, dtype=np.int16)
    for c in sorted(polys):
        poly = polys[c]
        if not poly:
            continue
        inside = _points_in_polygon(np.asarray(poly, dtype=float), gx, gy)
        Z[inside & (Z < 0)] = c
    gaps = Z < 0
    if gaps.any():
        idx = ndimage.distance_transform_edt(gaps, return_distances=False, return_indices=True)
        Z = Z[tuple(idx)]
    return {"Z": Z, "res": RASTER_RES, "n_zones": n_zones, "gap_cells": int(gaps.sum())}


def load_frozen_zones() -> dict | None:
    """The frozen zones, straight from zone_meta.json. None if it carries no polygons.

    Nothing here fits anything, so rebuilding the stats can never move a boundary. This
    script never writes zone_meta.json; changing a zone means editing that file.
    """
    if not ZONE_META_PATH.exists():
        return None
    meta = json.loads(ZONE_META_PATH.read_text())
    polys = {int(k): v for k, v in (meta.get("polygons") or {}).items() if v}
    if not polys:
        return None
    return zones_from_polygons(polys, int(meta.get("n_clusters") or len(polys)))


def classify_frozen(zones: dict, x, y) -> np.ndarray:
    """Zone id for arbitrary (x, y) by lookup into the frozen raster.

    Points are snapped to the nearest cell and clipped to the pitch. No model is involved,
    so the zones cannot drift between runs no matter what the duel data does.
    """
    Z, res = zones["Z"], zones["res"]
    xi = np.clip(np.rint(np.asarray(x, dtype=float) / res).astype(int), 0, Z.shape[1] - 1)
    yi = np.clip(np.rint(np.asarray(y, dtype=float) / res).astype(int), 0, Z.shape[0] - 1)
    return Z[yi, xi]
