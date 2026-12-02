"""Merge rule of the tile images (as in code/pipeline/04_make_sat_gt_fixed_tiles.py): sheet mosaics in overlay order, the first value with any band != 0 wins."""
import csv, hashlib, importlib.util, json, os, sys, time
import build_paths as BP
sys.path.insert(0, f"{BP.CODE}"); sys.dont_write_bytecode = True
import numpy as np, rasterio
from pathlib import Path
from affine import Affine
from rasterio.warp import reproject, Resampling
from multiprocessing import Pool
RS = f"{BP.BUILD_ROOT}/selection"
PIPE = f"{BP.PIPELINE}"
spec = importlib.util.spec_from_file_location("t04", f"{PIPE}/04_make_sat_gt_fixed_tiles.py"); T4 = importlib.util.module_from_spec(spec); sys.modules["t04"] = T4; spec.loader.exec_module(T4)
sys.path.insert(0, f"{BP.CODE}"); import overlay_order as OO   # noqa: E402
IDX = {r["original_overlay_id"]: r["overlay_id"] for r in csv.DictReader(open(OO.INDEX, encoding="utf-8-sig")) if not r["overlay_id"].startswith("2018_geopdf")}
# index.csv also lists 150 '2018_geopdf_YS*' rows that share original_overlay_id with '2018_YS*'; they are not overlays and are skipped
MODE = sys.argv[1]


def tile_transform(r): a = [float(x) for x in r["transform"].split()]; return Affine(a[0], a[1], a[2], a[3], a[4], a[5])


def _rp(path, band, tr, nd, dtype):
    out = np.zeros((256, 256), dtype) if nd == 0 else np.full((256, 256), nd, dtype)
    with rasterio.open(path) as s:
        reproject(source=rasterio.band(s, band), destination=out, src_transform=s.transform, src_crs=s.crs, src_nodata=nd, dst_transform=tr, dst_crs=T4.TARGET_CRS, dst_nodata=nd, resampling=Resampling.nearest)
    return out


def merge(r):
    tr = tile_transform(r); tb = (tr.c, tr.f - 256 * 10.0, tr.c + 256 * 10.0, tr.f)
    idx = [i for i, s in enumerate(INFOS) if T4.overlaps(s.bounds, tb)]
    tile = np.zeros((9, 256, 256), np.uint16); src = np.full((256, 256), -1, np.int16); gix = np.full((256, 256), 255, np.uint8); filled = np.zeros((256, 256), bool)
    for i in idx:
        with rasterio.open(INFOS[i].path) as s:
            nd = s.nodata if s.nodata is not None else 0; temp = np.zeros((9, 256, 256), np.dtype(INFOS[i].dtype))
            for b in range(1, 10):
                reproject(source=rasterio.band(s, b), destination=temp[b - 1], src_transform=s.transform, src_crs=s.crs, src_nodata=nd, dst_transform=tr, dst_crs=T4.TARGET_CRS,
                          dst_nodata=0, resampling=Resampling.nearest)
        m = np.any(temp != 0, axis=0) & ~filled
        if m.any():
            tile[:, m] = temp[:, m]; filled[m] = True; src[m] = i
            gix[m] = _rp(f"{GDIR[i]}/{OVIDS[i]}.tif", 1, tr, 255, np.uint8)[m]
    return tile, src, gix, idx, tr




def files_for(mode):
    assert mode == "custom", mode
    sd = os.environ["SAT_DIR"]; base = {p.stem: (p, f"{sd}_gidx") for p in Path(sd).glob("*.tif")}
    names = sorted(base, key=lambda o: OO.order_key(IDX[o]))
    return [base[n][0] for n in names], [base[n][1] for n in names], names


FILES, GDIR, OVIDS = files_for(MODE); INFOS = [T4.read_scene_info(p, "sat") for p in FILES]

