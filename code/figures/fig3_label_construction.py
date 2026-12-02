#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 3: label construction for one tile, from the transcribed sheets to the five-class target (inputs in code/figures/inputs/figure3/)."""
import os, sys, json, glob, argparse
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.transform import from_origin, Affine
from rasterio.windows import from_bounds
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
IN3 = os.path.join(HERE, "inputs", "figure3"); os.environ.setdefault("SOURCE_MAPS", IN3)
ap.add_argument("--sheets", default=os.path.join(IN3, "sheets"), help="transcribed sheet rasters <overlay_id>_label.tif (+ transcribe_log.csv here or in the parent folder)")
ap.add_argument("--premask-dir", default=os.path.join(IN3, "premask10"), help="premask10/ folder of the label build (<tile>.npz with raw10 and ndwi)")
ap.add_argument("--dataset-root", default=os.path.join(REPO, "dataset"), help="images/, labels_raw/ and labels_target5/ of the tile")
ap.add_argument("--corrections", default=os.path.join(REPO, "code", "dataset_build", "inputs", "corrections.json"))
ap.add_argument("--tile", default="tile_r00128_c00067"); ap.add_argument("--out", default="figures_out"); ap.add_argument("--stem", default="Figure3_label_construction")
ap.add_argument("--order-module", default=os.path.join(REPO, "code", "dataset_build")); ap.add_argument("--test", action="store_true")
ap.add_argument("--sheet-georef", default=os.path.join(IN3, "sheet_georef.json"), help="optional JSON with the position of sheets whose rasters are not at hand (overlap test only)")
ap.add_argument("--dpi", type=int, default=300, help="PNG resolution (150 with --test)")
A = ap.parse_args()
sys.path.insert(0, HERE); import fig_common as F
sys.path.insert(0, A.order_module); import overlay_order as OO                 # the overlay order used by f2_build.py
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.colors import LinearSegmentedColormap
T = A.tile; CLS = ["background", "sand", "gravel", "mud", "rock"]; TERR = "#9E9E9E"; HATCH_RGB, HATCH_BG = np.array([0.60] * 3), np.ones(3)
LOGP = f"{A.sheets}/transcribe_log.csv" if os.path.exists(f"{A.sheets}/transcribe_log.csv") else f"{os.path.dirname(os.path.normpath(A.sheets))}/transcribe_log.csv"
import csv
LOG = {r["overlay_id"]: r for r in csv.DictReader(open(LOGP, encoding="utf-8"))}
OVS = OO.ordered([o for o, r in LOG.items() if r["status"] == "ok"])
C = json.load(open(A.corrections)); SH = {o: (C[o]["dlat_min"] / 60.0, C[o]["dlon_min"] / 60.0) for o in C if o in LOG}


import rasterio.crs, rasterio.coords
GEO = json.load(open(A.sheet_georef))["sheets"] if A.sheet_georef and os.path.exists(A.sheet_georef) else {}
NOTIF = set()                                                                                   # sheets whose position came from --sheet-georef


def src_tr(o):                                    # = f2_build.src_tr
    if os.path.exists(f"{A.sheets}/{o}_label.tif"):
        with rasterio.open(f"{A.sheets}/{o}_label.tif") as s: tr, crs, b = s.transform, s.crs, s.bounds
    else:                                         # no raster at hand: position from --sheet-georef (overlap test only)
        g = GEO[o]; tr = Affine(*g["transform"]); crs = rasterio.crs.CRS.from_wkt(g["crs_wkt"]); b = rasterio.coords.BoundingBox(*g["bounds"]); NOTIF.add(o)
    dlat, dlon = SH.get(o, (0.0, 0.0))
    return (Affine.translation(dlon, dlat) * tr if (dlat or dlon) else tr), crs, (b.left + dlon, b.bottom + dlat, b.right + dlon, b.top + dlat)


def reduce10(fine):                               # = f2_build.reduce10
    blk = fine.reshape(256, 5, 256, 5).transpose(0, 2, 1, 3).reshape(256, 256, 25).astype(np.int64)
    ign = blk == 255; cnt = np.stack([(blk == c).sum(2) for c in range(11)], 2)
    cls = cnt.argmax(2); nval = cnt.sum(2); raw = np.full((256, 256), 255, np.int64)
    ok = (ign.mean(2) < 0.5) & (nval > 0); raw[ok] = cls[ok] + 1
    return raw


def stripes(sh, period=4, width=2):
    yy, xx = np.mgrid[0:sh[0], 0:sh[1]]; return ((xx + yy) % period) < width
def hatch(rgb, m):
    st = stripes(m.shape); o = rgb.copy(); o[m] = HATCH_BG; o[m & st] = HATCH_RGB; return o
def hx(h): return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
def raw_rgb(raw):
    out = np.ones(raw.shape + (3,), float); out[raw == 254] = hx(F.CLS["background"])
    for j, c in enumerate(CLS[1:], 1): out[raw == j] = hx(F.CLS[c])
    out[(raw >= 5) & (raw <= 11)] = hx(TERR); return hatch(out, raw == 255)


with rasterio.open(f"{A.dataset_root}/images/{T}_sat.tif") as s: a = s.read(); tr = s.transform; crs = s.crs
tb = (tr.c, tr.f - 256 * 10.0, tr.c + 256 * 10.0, tr.f); ftr = from_origin(tr.c, tr.f, 2.0, 2.0)
hit = []
for o in OVS:
    _, scrs, b = src_tr(o); bb = transform_bounds(scrs, "EPSG:32652", *b, densify_pts=21)
    if not (bb[2] <= tb[0] or bb[0] >= tb[2] or bb[3] <= tb[1] or bb[1] >= tb[3]): hit.append(o)
fine = np.full((1280, 1280), 255, np.uint8)
assert not (set(hit) & NOTIF), f"rasters missing for sheets that overlap the tile: {sorted(set(hit) & NOTIF)}"
for o in hit:
    str_, scrs, _ = src_tr(o); buf = np.full((1280, 1280), 255, np.uint8)
    with rasterio.open(f"{A.sheets}/{o}_label.tif") as s: arr = s.read(1)
    reproject(arr, buf, src_transform=str_, src_crs=scrs, src_nodata=255, dst_transform=ftr, dst_crs=crs, dst_nodata=255, resampling=Resampling.nearest)
    m = (buf != 255) & (fine == 255); fine[m] = buf[m]
fine_raw = np.where(fine == 255, 255, fine.astype(np.int64) + 1)
P10 = np.load(f"{A.premask_dir}/{T}.npz"); raw10 = P10["raw10"].astype(np.int64)
rec10 = reduce10(fine); same10 = bool(np.array_equal(rec10, raw10))
if not same10: sys.exit(f"STOP: recomputed 5x5 mode != build premask10 raw10 for {T} ({int((rec10 != raw10).sum())} px) — sheets/corrections/order differ from the build")
with rasterio.open(f"{A.dataset_root}/labels_raw/{T}_gt_watermasked.tif") as s: lab = s.read(1).astype(np.int64)
with rasterio.open(f"{A.dataset_root}/labels_target5/{T}_target5.tif") as s: t5 = s.read(1).astype(np.int64)
g, n = a[1].astype(np.float32), a[3].astype(np.float32); den = g + n; v = den != 0
ndwi = np.full(g.shape, np.nan, np.float32); ndwi[v] = (g[v] - n[v]) / den[v]
nd_diff = float(np.nanmax(np.abs(ndwi - P10["ndwi"].astype(np.float32)))) if np.isfinite(ndwi).any() else 0.0
vimg = ~np.any(a == 0, axis=0)
sub10 = (raw10 >= 1) & (raw10 <= 4); n_b = int(((fine_raw >= 1) & (fine_raw <= 4)).sum()); n_c = int(sub10.sum()); n_f = int(((t5 >= 1) & (t5 <= 4)).sum())
n_w = int((sub10 & (lab == 254)).sum()); n_nod = int((sub10 & (lab == 255)).sum())
R = dict(tile=T, px_2m_substrate=n_b, px_10m_substrate=n_c, px_final_substrate=n_f, px_substrate_to_water=n_w, px_substrate_to_ignore=n_nod,
         water_ratio=n_w / n_c if n_c else None, total_ratio=(n_c - n_f) / n_c if n_c else None, nodata_ratio=n_nod / n_c if n_c else None,
         recomputed_10m_equals_build=same10, ndwi_max_abs_diff_vs_build_fp16=nd_diff, sheets_hit=hit, n_overlays_ok=len(OVS),
         inputs=dict(sheets=A.sheets, transcribe_log=LOGP, corrections=A.corrections, premask_dir=A.premask_dir, dataset_root=A.dataset_root))
print(json.dumps({k: R[k] for k in ("tile", "px_2m_substrate", "px_10m_substrate", "px_final_substrate", "px_substrate_to_water", "px_substrate_to_ignore", "water_ratio", "total_ratio",
                                    "recomputed_10m_equals_build", "ndwi_max_abs_diff_vs_build_fp16")}, ensure_ascii=False))
# (a) sheet mosaic in EPSG:4326, 3x window, first-wins in overlay order, corrections applied
x0, y0, x1, y1 = tb; lo0, la0, lo1, la1 = transform_bounds("EPSG:32652", "EPSG:4326", x0, y0, x1, y1)
W = (lo0 - (lo1 - lo0), la0 - (la1 - la0), lo1 + (lo1 - lo0), la1 + (la1 - la0)); NX = 900
mos = np.full((NX, NX), 255, np.int64); used = []
for o in OVS:
    str_, scrs, b = src_tr(o)
    if not (b[0] < W[2] and b[2] > W[0] and b[1] < W[3] and b[3] > W[1]): continue
    assert o not in NOTIF, f"raster missing for a sheet in the (a) window: {o}"
    buf = np.full((NX, NX), 255, np.uint8)
    with rasterio.open(f"{A.sheets}/{o}_label.tif") as s: arr = s.read(1)
    reproject(arr, buf, src_transform=str_, src_crs=scrs, src_nodata=255, dst_transform=from_origin(W[0], W[3], (W[2] - W[0]) / NX, (W[3] - W[1]) / NX), dst_crs=scrs,
              dst_nodata=255, resampling=Resampling.nearest)
    fill = (mos == 255) & (buf != 255)
    if fill.any(): mos[fill] = buf[fill].astype(np.int64) + 1; used.append(o)
R["sheets_in_window"] = used
fig = plt.figure(figsize=(17.0 * F.CM_IN, 12.18 * F.CM_IN))
gs = fig.add_gridspec(2, 3, wspace=0.055, hspace=0.135, left=0.012, right=0.988, top=0.948, bottom=0.118)
TIT = ["(a) Transcribed source-sheet raster", "(b) 2 m intermediate raw-code label", "(c) 10 m raw-code after 5 × 5 mode",
       "(d) Sentinel-2 true colour", "(e) NDWI with the zero contour", "(f) Final five-class target"]
def panel(k, img, note=None, extent=None):
    ax = fig.add_subplot(gs[k // 3, k % 3]); ax.imshow(img, interpolation="nearest", **({"extent": extent} if extent is not None else {}))
    ax.set_xticks([]); ax.set_yticks([]); [(s_.set_linewidth(0.4), s_.set_color("#AAAAAA")) for s_ in ax.spines.values()]; ax.set_title(TIT[k], fontsize=7.2, pad=3)
    if note: ax.text(0.030, 0.965, note, transform=ax.transAxes, fontsize=6.3, va="top", bbox=dict(fc="#FFFFFFCC", ec="#BBBBBB", lw=0.4, pad=1.4))
    return ax
ax = panel(0, raw_rgb(mos), extent=(W[0], W[2], W[1], W[3]))
ax.add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False, ec="#111111", lw=0.9, ls="--", zorder=5)); ax.set_aspect(F.ASPECT)
panel(1, raw_rgb(fine_raw), f"substrate: {n_b:,} px"); panel(2, raw_rgb(raw10), f"substrate: {n_c:,} px")
rgb = np.stack([a[0], a[1], a[2]], -1).astype(np.float32)
for i in range(3):
    ch = rgb[..., i][vimg]; lo, hi = (np.percentile(ch, 2), np.percentile(ch, 98)) if ch.size else (0, 1); rgb[..., i] = np.clip((rgb[..., i] - lo) / max(hi - lo, 1e-6), 0, 1)
panel(3, hatch(rgb, ~vimg))
axe = fig.add_subplot(gs[1, 1]); cmap = LinearSegmentedColormap.from_list("nd", ["#8C6D31", "#F2E8D5", "#FFFFFF", "#A8CBE8", "#1F5C8B"])
im = axe.imshow(np.ma.masked_invalid(np.where(vimg, ndwi, np.nan)), cmap=cmap, vmin=-0.6, vmax=0.6, interpolation="nearest")
axe.contour(np.nan_to_num(ndwi, nan=-1.0), levels=[0.0], colors="#B00020", linewidths=0.7); axe.set_xticks([]); axe.set_yticks([]); axe.set_title(TIT[4], fontsize=7.2, pad=3)
[(s_.set_linewidth(0.4), s_.set_color("#AAAAAA")) for s_ in axe.spines.values()]
axe.add_patch(Rectangle((0.258, 0.022), 0.484, 0.165, transform=axe.transAxes, fc="#FFFFFF", ec="#BBBBBB", lw=0.4, alpha=0.88, zorder=3))
cax = axe.inset_axes([0.315, 0.095, 0.37, 0.032]); cax.set_zorder(4); cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-0.6, -0.3, 0.0, 0.3, 0.6])
cb.ax.tick_params(labelsize=5.4, length=1.6, width=0.4, pad=1.0); cb.outline.set_linewidth(0.4); cb.ax.set_title("NDWI", fontsize=6.0, pad=1.6)
fo = np.ones(t5.shape + (3,), float)
for j, c in enumerate(CLS): fo[t5 == j] = hx(F.CLS[c])
panel(5, hatch(fo, t5 == 255), f"substrate: {n_f:,} px")
lh = [Patch(fc=F.CLS[c], ec="#888888", lw=0.3, label=c.capitalize()) for c in CLS]
lh.insert(1, Patch(fc=TERR, ec="#888888", lw=0.3, label="Terrestrial non-substrate")); lh.append(Patch(fc="#FFFFFF", ec="#999999", lw=0.4, hatch="////", label="Ignore"))
lg = fig.legend(handles=lh, loc="lower left", bbox_to_anchor=(0.012, 0.006), ncol=4, frameon=False, fontsize=6.9, handlelength=1.2, columnspacing=1.2,
                title="Raw categories in (a)–(c); final classes in (f). Background in (f) includes NDWI-derived water."); lg.get_title().set_fontsize(6.5)
meta = F.save(fig, A.stem + ("_TEST" if A.test else ""), outdir=A.out, exts=("png",) if A.test else ("pdf", "png"), dpi=150 if A.test else A.dpi)
R["sheets_from_georef_table"] = len(NOTIF)
meta.update(R); json.dump(meta, open(f"{A.out}/{A.stem}{'_TEST' if A.test else ''}_meta.json", "w"), ensure_ascii=False, indent=1)
print("caption number (water mask share of map substrate):", None if R["water_ratio"] is None else f"{100 * R['water_ratio']:.1f}%")
