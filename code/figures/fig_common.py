# -*- coding: utf-8 -*-
"""Shared settings of the figure scripts: fonts, colours, configuration rows, table readers, basemap and save helper."""
import json, os, csv
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATASET_ROOT = os.path.join(REPO, "dataset")
TABLES = os.path.join(REPO, "results", "tables")
CW = "W0"   # cross-entropy class-weight suffix of the reported configurations
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _use_font_dir():
    """Register the .ttf files of FIG_FONT_DIR in front of the system fonts (the figures use Liberation Sans)."""
    d = os.environ.get("FIG_FONT_DIR")
    if not d: return []
    import glob as _g, matplotlib.font_manager as _fm
    fs = sorted(_g.glob(os.path.join(d, "*.ttf")))
    n0 = len(_fm.fontManager.ttflist)
    for f in fs: _fm.fontManager.addfont(f)
    new = _fm.fontManager.ttflist[n0:]; _fm.fontManager.ttflist[:] = new + _fm.fontManager.ttflist[:n0]
    if hasattr(_fm.fontManager, "_findfont_cached"): _fm.fontManager._findfont_cached.cache_clear()
    return fs
EXTRA_FONTS = _use_font_dir()

CM_IN = 1 / 2.54
W_SINGLE, W_FULL = 8.5 * CM_IN, 17.0 * CM_IN
FONT = "Liberation Sans"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FONT, "Nimbus Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})

# the four regions (dataset/splits/<name>.json) in the region order of the article
REGIONS = [  # (split name, display label, colour)
    ("L_F1_west_taean", "West (Taean)", "#E69F00"),
    ("L_F2_south_west", "South-West", "#009E73"),
    ("L_F3_south_east", "South-East", "#D55E00"),
    ("L_F4_east", "East", "#CC79A7"),
]
FOLDS = [r[0] for r in REGIONS]
RLABEL = {r[0]: r[1] for r in REGIONS}
RCOLOR = {r[0]: r[2] for r in REGIONS}

CLS = {"background": "#DDDDDD", "sand": "#F0E442", "gravel": "#E69F00", "mud": "#0072B2", "rock": "#CC79A7"}
SUB = ["sand", "gravel", "mud", "rock"]
CLASS_MAP = {1: 1, 2: 2, 3: 3, 4: 4, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0, 11: 0, 254: 0, 255: -1}

# ten model configurations + three full-task random forests (rows of Figures 4c and 5c)
NET_GROUPS = [
    ("ResNet-50–UNet++", [f"r50_upp_imagenet_{CW}", f"r50_upp_ssl4eo_{CW}", f"r50_upp_random_{CW}"], ["ImageNet", "SSL4EO", "Scratch"]),
    ("ResNet-50–DeepLabv3+", [f"r50_dlv3p_imagenet_{CW}", f"r50_dlv3p_ssl4eo_{CW}", f"r50_dlv3p_random_{CW}"], ["ImageNet", "SSL4EO", "Scratch"]),
    ("ConvNeXt-T–DeepLabv3+", [f"cnxt_dlv3p_imagenet_{CW}", f"cnxt_dlv3p_random_{CW}"], ["ImageNet", "Scratch"]),
    ("MiT-B2–SegFormer", [f"segf_b2_imagenet_{CW}", f"segf_b2_random_{CW}"], ["ImageNet", "Scratch"]),
]
RF_GROUP = ("Random forest", ["rf_context", "rf_tuned", "rf_pixel"], ["Context", "Tuned", "Pixel"])
REP_CFG = f"r50_upp_imagenet_{CW}"     # the ImageNet configuration of the article (representative configuration chosen in advance)

ULX0, ULY0, STRIDE, TSZ, PIX = 255210.0, 4194740.0, 2560.0, 256, 10.0
BASEMAP_DIR = os.environ.get("FIG_BASEMAP_DIR", os.path.join(HERE, "basemap"))
BASEMAP_LAND = f"{BASEMAP_DIR}/ne_10m_land_korea_123.5-131.5E_32.5-39.5N.geojson"
BASEMAP_COAST = f"{BASEMAP_DIR}/ne_10m_coastline_korea_123.5-131.5E_32.5-39.5N.geojson"
BASEMAP_CREDIT = "Coastline: Natural Earth (1:10 m, public domain)."
ASPECT = 1 / np.cos(np.deg2rad(36.0))


def round_half_up(x, nd=2):
    q = Decimal(1).scaleb(-nd)
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def fmt(x, nd=2): return f"{round_half_up(x, nd):.{nd}f}"
def nice_max(v, step): return step * int(np.ceil(v / step - 1e-9))


def tile_utm(tid):
    r, c = int(tid[6:11]), int(tid[13:18])
    ulx, uly = ULX0 + c * STRIDE, ULY0 - r * STRIDE
    return ulx, uly - TSZ * PIX, ulx + TSZ * PIX, uly


_TF = None
def to_wgs(xs, ys):
    global _TF
    if _TF is None:
        from pyproj import Transformer
        _TF = Transformer.from_crs("EPSG:32652", "EPSG:4326", always_xy=True)
    return _TF.transform(np.asarray(xs), np.asarray(ys))


def tile_poly_wgs(tid):
    x0, y0, x1, y1 = tile_utm(tid)
    lon, lat = to_wgs([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0])
    return np.column_stack([lon, lat])


def dataset_counts(dataset_root=None):
    """(number of tiles, {region split: tiles}) from manifest.json n_tiles and the fold column of metadata/tiles.csv."""
    import csv as _csv
    root = dataset_root or DATASET_ROOT
    n = json.load(open(os.path.join(root, "manifest.json")))["n_tiles"]
    rows = list(_csv.DictReader(open(os.path.join(root, "metadata", "tiles.csv"), encoding="utf-8")))
    per = {f: sum(r["fold"] == f for r in rows) for f in FOLDS}
    assert len(rows) == n == sum(per.values()), (len(rows), n, per)
    return n, per


def region_tiles(splits_dir):
    """{region split: sorted test tiles} from <splits_dir>/<split>.json; every tile must be in exactly one test set."""
    out = {}
    for f in FOLDS:
        out[f] = sorted(json.load(open(os.path.join(splits_dir, f"{f}.json")))["tiles"]["test"])
    allt = [t for v in out.values() for t in v]
    assert len(allt) == len(set(allt)), "a tile is in two region test sets"
    return out


def ms_mean(s):
    """'13.14 ± 1.01' -> 13.14 ; plain number -> float ; '' -> nan."""
    s = str(s).strip()
    if not s or s in ("–", "-"): return float("nan")
    return float(s.split("±")[0])


def ms_sd(s):
    s = str(s).strip()
    return float(s.split("±")[1]) if "±" in s else 0.0


def read_csv(path):
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def save(fig, stem, outdir, exts=("pdf", "png"), dpi=300):
    """No bbox_inches: the declared figure size is the saved size. dpi applies to the PNG only (the PDF uses savefig.dpi = 300)."""
    os.makedirs(outdir, exist_ok=True); rec = {}
    for ext in exts:
        p = f"{outdir}/{stem}.{ext}"
        fig.savefig(p, **({"dpi": dpi} if ext == "png" else {"metadata": {"CreationDate": None}}))
        rec[ext] = os.path.getsize(p); print(f"  saved {p} ({rec[ext]} B)")
    plt.close(fig)
    out = dict(stem=stem, bytes=rec)
    if "png" in exts:
        from PIL import Image
        im = Image.open(f"{outdir}/{stem}.png"); out.update(png_px=list(im.size), w_cm=round(im.size[0] / dpi * 2.54, 2), h_cm=round(im.size[1] / dpi * 2.54, 2))
    return out


def graticule(ax, lon0, lon1, lat0, lat1, dlon=0.5, dlat=0.5):
    for v in np.arange(np.floor(lon0), np.ceil(lon1) + dlon, dlon): ax.axvline(v, color="#E8E8E8", lw=0.4, zorder=0)
    for v in np.arange(np.floor(lat0), np.ceil(lat1) + dlat, dlat): ax.axhline(v, color="#E8E8E8", lw=0.4, zorder=0)
    ax.set_aspect(ASPECT)


def overlap_tiles(fig, ax, artists, polys_wgs):
    """Number of drawn tiles (clipped to the axes) that overlap the given text or legend artists."""
    from shapely.geometry import Polygon as SPoly, box as sbox
    from shapely.ops import unary_union
    fig.canvas.draw(); r = fig.canvas.get_renderer(); boxes = []
    for a in artists:
        bp = getattr(a, "get_bbox_patch", lambda: None)(); bb = (bp or a).get_window_extent(renderer=r)
        boxes.append(sbox(bb.x0, bb.y0, bb.x1, bb.y1))
    U = unary_union(boxes); ab = ax.patch.get_window_extent(renderer=r); clip = sbox(ab.x0, ab.y0, ab.x1, ab.y1); n = 0
    for p in polys_wgs:
        g = SPoly(ax.transData.transform(p[:4])).intersection(clip)
        if not g.is_empty and g.intersects(U): n += 1
    return n, [[round(v, 1) for v in b.bounds] for b in boxes]


_BM = {}
def basemap(ax, which="land", fc="#f2f2f2", ec="#7a7a7a", lw=0.4, z=0):
    """Natural Earth 1:10 m land polygons (which='land') or coastline lines (which='coast'). Missing file -> draws nothing, returns False."""
    p = BASEMAP_LAND if which == "land" else BASEMAP_COAST
    if not os.path.exists(p): return False
    if p not in _BM:
        import geopandas as gpd
        _BM[p] = gpd.read_file(p)
    if which == "land": _BM[p].plot(ax=ax, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    else: _BM[p].plot(ax=ax, color=ec, linewidth=lw, zorder=z)
    return True


def composition(dataset_root, splits_dir, source="rasters"):
    """Substrate composition of the final target per region, from labels_target5 (source='rasters') or metadata/tiles.csv (source='tiles_csv')."""
    tiles = region_tiles(splits_dir); out = {}
    if source == "tiles_csv":
        rows = {r["tile_id"]: r for r in csv.DictReader(open(f"{dataset_root}/metadata/tiles.csv", encoding="utf-8-sig"))}
        for f, ts in tiles.items():
            px = np.array([sum(int(rows[t][f"px_{c}"]) for t in ts) for c in SUB], np.int64)
            out[f] = dict(n_tiles=len(ts), px=px.tolist(), pct=(100 * px / px.sum()).tolist())
        return out
    import rasterio
    for f, ts in tiles.items():
        px = np.zeros(4, np.int64)
        for t in ts:
            with rasterio.open(f"{dataset_root}/labels_target5/{t}_target5.tif") as s: g = s.read(1)
            px += np.bincount(g[(g >= 1) & (g <= 4)].ravel(), minlength=5)[1:5]
        out[f] = dict(n_tiles=len(ts), px=px.tolist(), pct=(100 * px / px.sum()).tolist())
    return out


def load_cmap(path=None):
    from matplotlib.colors import ListedColormap
    return ListedColormap(np.load(path or os.path.join(HERE, "cmap_blue.npy")))
