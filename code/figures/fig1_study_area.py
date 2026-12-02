#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 1: study area, (a) all tiles by region and (b) the south coast where South-West and South-East meet."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as F

ap = argparse.ArgumentParser()
ap.add_argument("--splits-dir", default=os.path.join(F.DATASET_ROOT, "splits")); ap.add_argument("--out", default="figures_out")
ap.add_argument("--expect", default=None, help="tiles per region in REGIONS order; default = fold counts of <dataset-root>/metadata/tiles.csv; '' = no check")
ap.add_argument("--total", type=int, default=None, help="default = manifest n_tiles of --dataset-root"); ap.add_argument("--dataset-root", default=F.DATASET_ROOT)
ap.add_argument("--dpi", type=int, default=300, help="PNG resolution; the PDF is not affected"); ap.add_argument("--readme", action="store_true", help="also write study_area.png")
ap.add_argument("--check-inputs", action="store_true", help="print resolved inputs and counts, draw nothing")
a = ap.parse_args()

tiles = F.region_tiles(a.splits_dir)
counts = {k: len(v) for k, v in tiles.items()}; tot = sum(counts.values())
print("tiles per region", counts, "total", tot, "basemap", F.BASEMAP_LAND, os.path.exists(F.BASEMAP_LAND))
if a.expect is None or a.total is None:                                            # expected counts from the dataset
    _n, _per = F.dataset_counts(a.dataset_root)
    if a.expect is None: a.expect = ",".join(str(_per[f]) for f in F.FOLDS)
    if a.total is None: a.total = _n
if a.expect:
    exp = dict(zip(F.FOLDS, [int(x) for x in a.expect.split(",")]))
    assert counts == exp, f"tile counts {counts} != expected {exp}"
assert tot == a.total, f"total {tot} != {a.total}"
if a.check_inputs: sys.exit(0)

import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, ConnectionPatch
from matplotlib.collections import PatchCollection

poly = {k: [F.tile_poly_wgs(t) for t in v] for k, v in tiles.items()}
allp = np.vstack([p for v in poly.values() for p in v])
lon0, lon1 = allp[:, 0].min(), allp[:, 0].max(); lat0, lat1 = allp[:, 1].min(), allp[:, 1].max()
mx, my = (lon1 - lon0) * 0.03, (lat1 - lat0) * 0.02
SOUTH = ("L_F2_south_west", "L_F3_south_east")
sp = np.vstack([p for k in SOUTH for p in poly[k]])
z0, z1 = sp[:, 0].min() - 0.05, sp[:, 0].max() + 0.05; w0, w1 = sp[:, 1].min() - 0.05, sp[:, 1].max() + 0.05
print(f"(b) bbox lon {z0:.4f}–{z1:.4f} lat {w0:.4f}–{w1:.4f}")

fig = plt.figure(figsize=(F.W_FULL, F.W_FULL * 0.55))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.32], wspace=0.20, left=0.070, right=0.945, top=0.975, bottom=0.095)
BM = []
def draw(ax, xlim, ylim, lw=0.15, coast=False):
    BM.append(F.basemap(ax, "land"))
    F.graticule(ax, *xlim, *ylim)
    for k in F.FOLDS:
        ax.add_collection(PatchCollection([Polygon(p[:4], closed=True) for p in poly[k]], facecolor=F.RCOLOR[k], edgecolor=F.RCOLOR[k], linewidths=lw, zorder=2))
    if coast: BM.append(F.basemap(ax, "coast", ec="#1a1a1a", lw=0.5, z=3))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_xlabel("Longitude (°E)")

ax = fig.add_subplot(gs[0, 0]); draw(ax, (lon0 - mx, lon1 + mx), (lat0 - my, lat1 + my))
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_ylabel("Latitude (°N)")
ax.text(0.015, 0.985, "(a)", transform=ax.transAxes, fontweight="bold", va="top", fontsize=8)
ax.add_patch(Rectangle((z0, w0), z1 - z0, w1 - w0, fill=False, ec="#333333", lw=0.7, ls="--", zorder=6))
ax2 = fig.add_subplot(gs[0, 1]); draw(ax2, (z0, z1), (w0, w1), lw=0.25, coast=True)
for s in ax2.spines.values(): s.set_linewidth(0.8); s.set_color("#333333")
ax2.yaxis.tick_right(); ax2.yaxis.set_label_position("right"); ax2.set_ylabel("")
ax2.text(0.012, 0.985, "(b)", transform=ax2.transAxes, fontweight="bold", va="top", fontsize=8)
for (xa, ya), (xb, yb) in (((z1, w1), (0, 1)), ((z1, w0), (0, 0))):      # (a) rectangle right corners -> (b) left corners
    fig.add_artist(ConnectionPatch(xyA=(xa, ya), coordsA=ax.transData, xyB=(xb, yb), coordsB=ax2.transAxes, ls="--", lw=0.6, color="#444444", zorder=1))

LEG_FS = 8.0; lx, ly = 0.30, 0.82; allpoly = [q for v in poly.values() for q in v]
def draw_legend(row):
    art = []
    for i, k in enumerate(F.FOLDS):
        y = ly - i * row
        r_ = Rectangle((lx, y - 0.034), 0.050, 0.034, transform=ax.transAxes, fc=F.RCOLOR[k], ec="none", zorder=5, clip_on=False); ax.add_patch(r_); art.append(r_)
        art.append(ax.text(lx + 0.068, y - 0.017, f"{F.RLABEL[k]} — {counts[k]}", transform=ax.transAxes, va="center", fontsize=LEG_FS, zorder=5))
    art.append(ax.text(lx, ly - 4 * row - 0.010, f"Total {tot} tiles", transform=ax.transAxes, va="top", fontsize=LEG_FS, color="#333333", zorder=5))
    return art
art = None; trial = []
for r_try in [0.058, 0.055, 0.052, 0.050, 0.048, 0.046, 0.044]:       # same rule as the source: widest row spacing with no tile overlap
    cand = draw_legend(r_try); n, bx = F.overlap_tiles(fig, ax, cand, allpoly); trial.append(dict(row_spacing=r_try, overlapping_tiles=n))
    if n == 0: art, row = cand, r_try; break
    for c in cand: c.remove()
assert art is not None, "legend overlaps tiles at every row spacing — stop"
meta = dict(counts=counts, total=tot, zoom_bbox=[float(z0), float(z1), float(w0), float(w1)], legend_row_spacing=row, legend_trials=trial, basemap_drawn=BM, basemap_credit=F.BASEMAP_CREDIT)
meta["figure"] = F.save(fig, "Figure1_study_area", a.out, dpi=a.dpi)
if a.readme:   # README image = the same drawing under another file name
    import shutil; shutil.copyfile(f"{a.out}/Figure1_study_area.png", f"{a.out}/study_area.png"); meta["readme_png"] = f"{a.out}/study_area.png"
json.dump(meta, open(f"{a.out}/Figure1_study_area_meta.json", "w"), indent=1)
print(json.dumps(meta))
