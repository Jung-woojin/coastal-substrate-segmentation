"""Distance-to-water feature cache of the random forests: NDWI, NDVI and the Chebyshev distance to NDWI >= 0 water, capped at 64 pixels."""
import os as _ros, sys as _rsys
_rcd = _ros.path.dirname(_ros.path.abspath(__file__))
while not _ros.path.exists(_ros.path.join(_rcd, "runcfg.py")) and _rcd != "/": _rcd = _ros.path.dirname(_rcd)
_rsys.path.insert(0, _rcd); import runcfg as _RC
import sys, csv
from typing import Optional, Tuple
import numpy as np
import rasterio

S = _RC.DATASET_ROOT
R2 = _RC.CACHE_ROOT
SRC = _ros.path.join(_ros.path.dirname(_ros.path.dirname(_ros.path.abspath(__file__))), "training", "src_frozen")
sys.dont_write_bytecode = True
sys.path.insert(0, SRC)
import bands as _bands


def compute_ndwi(
    sat_arr: np.ndarray,
    green_band_1based: int,
    nir_band_1based: int,
    sat_nodata: Optional[float],
) -> Tuple[np.ndarray, np.ndarray]:
    green = sat_arr[green_band_1based - 1].astype(np.float32)
    nir = sat_arr[nir_band_1based - 1].astype(np.float32)

    denom = green + nir
    valid = np.isfinite(green) & np.isfinite(nir) & (denom != 0)

    if sat_nodata is not None:
        valid &= (green != sat_nodata) & (nir != sat_nodata)

    ndwi = np.full(green.shape, np.nan, dtype=np.float32)
    ndwi[valid] = (green[valid] - nir[valid]) / denom[valid]
    return ndwi, valid


RED, GREEN, NIR = _bands.RED, _bands.GREEN, _bands.NIR
assert (RED, GREEN, NIR) == (0, 1, 3)
DMAX = 64
ALL_TILES = sorted(r["tile_id"] for r in csv.DictReader(open(f"{S}/metadata/tiles.csv", encoding="utf-8")))


def load_sat(t):
    with rasterio.open(f"{S}/images/{t}_sat.tif") as s:
        return s.read()[:9].astype(np.float32), s.nodata


def indices(t):
    a, nod = load_sat(t)
    ndwi, ndwi_valid = compute_ndwi(a, GREEN + 1, NIR + 1, nod)
    ndvi, ndvi_valid = compute_ndwi(a, NIR + 1, RED + 1, nod)
    nodata9 = np.all(a == 0, axis=0)
    water = ndwi_valid & (ndwi >= 0.0) & (~nodata9)
    return dict(ndwi=ndwi, ndwi_valid=ndwi_valid, ndvi=ndvi, ndvi_valid=ndvi_valid,
                nodata9=nodata9, water=water)


def cheb_dist(water, maxd=DMAX):
    d = np.full(water.shape, 255, np.int16); d[water] = 0
    cur = water.copy()
    for k in range(1, maxd + 1):
        p = np.pad(cur, 1, constant_values=False); nb = np.zeros_like(cur)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2): nb |= p[dy:dy + cur.shape[0], dx:dx + cur.shape[1]]
        new = nb & (~cur)
        if not new.any(): break
        d[new] = k; cur = nb
    return d


def window_any(mask, r=DMAX):
    m = mask.astype(np.int32); H, W = m.shape
    ii = np.zeros((H + 1, W + 1), np.int64); ii[1:, 1:] = m.cumsum(0).cumsum(1)
    y = np.arange(H); x = np.arange(W)
    y0 = np.clip(y - r, 0, H); y1 = np.clip(y + r + 1, 0, H)
    x0 = np.clip(x - r, 0, W); x1 = np.clip(x + r + 1, 0, W)
    s = (ii[y1][:, x1] - ii[y0][:, x1] - ii[y1][:, x0] + ii[y0][:, x0])
    return s > 0


def gt_raw(t):
    with rasterio.open(f"{S}/labels_raw/{t}_gt_watermasked.tif") as g:
        return g.read(1).astype(np.int64)
