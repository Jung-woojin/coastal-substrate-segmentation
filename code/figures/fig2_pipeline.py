#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 2 and docs/figures/pipeline.png: dataset construction pipeline, with the numbers of pipeline_counts.json and the manifest."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as F

ap = argparse.ArgumentParser()
ap.add_argument("--counts", default=os.path.join(F.HERE, "pipeline_counts.json")); ap.add_argument("--out", default="figures_out")
ap.add_argument("--dataset-root", default=F.DATASET_ROOT, help="the tile count is read from <dataset-root>/manifest.json")
ap.add_argument("--dpi", type=int, default=300, help="resolution of Figure2_pipeline.png (pipeline.png: --readme-dpi)")
ap.add_argument("--readme-dpi", type=int, default=600); ap.add_argument("--check-inputs", action="store_true")
a = ap.parse_args()
C = json.load(open(a.counts))
if a.dataset_root: C["n_tiles"] = F.dataset_counts(a.dataset_root)[0]   # tile count from the manifest
missing = [k for k in ("label_sheets_used", "n_tiles") if C.get(k) is None]
print(json.dumps(dict(counts_file=a.counts, missing=missing), ensure_ascii=False))
if missing: sys.exit(f"pipeline counts missing: {missing}")
if a.check_inputs: sys.exit(0)
N = lambda k: f"{C[k]:,}"

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle, FancyArrowPatch

LBL = dict(fc="#B4C7E7", ec="#2F5597"); SAT = dict(fc="#C5E0B4", ec="#548235"); TGT = dict(fc="#F8CBAD", ec="#C55A11"); PLAIN = dict(fc="white", ec="#555555")
BADGE = {"a": "#4472C4", "b": "#70AD47", "c": "#ED7D31"}
FT, FB = 7.0, 6.0                                     # title / body pt
LT, LB, PAD = 0.33, 0.265, 0.22                       # cm per title line / body line, vertical padding

L = [("para", LBL, ["KHOA coastal substrate survey maps"], [f"1:10,000 PDF sheets in sets dated {C['sheet_set_years']}", f"{N('label_sheets_used')} sheets used"]),
     ("box", PLAIN, ["PDF rendering at 200 dpi → legend RGB", "matching"], ["one raw code per legend category; unmatched pixels: 7 px", "elliptical closing of every category; filled only where", "exactly one category covers them, otherwise ignore"]),
     ("box", PLAIN, ["Georeferencing from printed ticks"], ["latitude–longitude ticks, checked against image NDVI and NDWI"]
      + ([C["label_georef_extra_line"]] if C.get("label_georef_extra_line") else [])),
     ("box", PLAIN, ["Reprojection to the 2 m intermediate grid", "(EPSG:32652)"], ["nearest neighbour; first valid value kept where sheets overlap"]),
     ("box", PLAIN, ["5 × 5 aggregation to 10 m"], ["ignore fraction ≥ 50% → ignore; otherwise mode of valid", "categories; ties → substrate first"]),
     ("para", LBL, ["10 m raw-code label raster"], ["substrate · terrestrial non-substrate · ignore"])]
S = [("para", SAT, ["Earth Search v1 STAC, collection", "sentinel-2-l2a"], ["Level-2A bottom-of-atmosphere reflectance"]),
     ("box", PLAIN, ["Scene search per source-map overlay"], ["year of the sheet set first; ±1 to ±3 years", "only if no candidate passes", "same-day granules of one orbit mosaicked into one candidate"]),
     ("box", PLAIN, ["Cloud check: OmniCloudMask"], ["cloud, thin cloud and cloud shadow; 3 px dilation", "flagged ≤ 2% of the sheet and ≤ 0.5% of its mapped substrate",
                                                     "Sen2Cor thin cirrus (SCL 10, no dilation) ≤ 20% of the sheet",
                                                     f"{C['n_acq_dates_excluded_visual']} acquisition dates excluded after visual inspection"]),
     ("box", PLAIN, ["Scene choice"], ["lowest predicted water level at the nearest KHOA tide station", "tide: 46 constituents (8 stations) / M2 S2 K1 O1 (10 stations)", "neighbouring sheets share a date within 0.05 of the", "spring range above their own lowest level", "spring range < 0.3 m: least flagged area over the substrate"]),
     ("box", PLAIN, ["9 bands: B04 B03 B02 B08 B05 B06 B07 B11 B12"], ["20 m bands bilinear → scene 10 m reference grid"]),
     ("box", PLAIN, ["Reprojection to the fixed EPSG:32652 grid"], ["nearest neighbour; first valid value kept where overlays overlap"]),
     ("para", SAT, ["9-band 10 m image stack"], ["stored values (reflectance × 10,000)"])]
PAIR = ("box", PLAIN, ["Paired tiles on the fixed grid"], [f"{C['tile_px']} × {C['tile_px']} px at 10 m ({C['tile_km']} km), no overlap → {C['n_tiles']} tiles"])
WATER = ("box", PLAIN, ["Acquisition-time water mask"], ["NDWI = (B03 − B08) / (B03 + B08) from the image tile", "valid NDWI ≥ 0 → water", "applied to the labels as background"])
TARGET = ("para", TGT, ["Final five-class target"], ["background (water + terrestrial non-substrate)", "sand · gravel · mud · rock", "ignore (label ignore, or a missing value in any band)"])
SPLITS = ("box", PLAIN, ["Splits"], [f"{['', 'One', 'Two', 'Three', 'Four', 'Five'][C['n_regions']]} regional folds (leave-one-region-out):", "each region held out once",
                                     f"{C['n_random']} random, {C['n_random_sizematched']} size-matched random", f"and {C['n_block']} block splits for comparison"])
NORM = ("box", PLAIN, ["Input normalization"], ["clip to [0, 10,000] → ÷ 10,000 → channel-wise z-score", "statistics from the training partition only", "(recomputed for every split)"])

def h(b): return PAD * 2 + LT * len(b[2]) + LB * len(b[3])
W_CM = 17.0; XL, XR, CW = 0.25, 8.75, 8.0; GAP = 0.42; HEAD = 0.62
colH = lambda col: sum(h(b) for b in col) + GAP * (len(col) - 1)
top_branch = HEAD; branch_bot = top_branch + max(colH(L), colH(S))
y_c = branch_bot + 0.30; y_pair = y_c + HEAD; y_w = y_pair + h(PAIR) + GAP; hw = max(h(WATER), h(TARGET)); y_s = y_w + hw + GAP + 0.15; hs = max(h(SPLITS), h(NORM))
H_CM = y_s + hs + 0.15
fig = plt.figure(figsize=(W_CM * F.CM_IN, H_CM * F.CM_IN)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W_CM); ax.set_ylim(H_CM, 0); ax.axis("off")   # y down, cm

FIT = []                                                                       # (text, box) pairs for the text-fit check
def draw(b, x, y, w, hh=None):
    kind, sty, title, body = b; hh = hh or h(b); sk = 0.30 if kind == "para" else 0.0
    TB = []
    pts = [(x + sk, y), (x + w, y), (x + w - sk, y + hh), (x, y + hh)]
    ax.add_patch(Polygon(pts, closed=True, fc=sty["fc"], ec=sty["ec"], lw=0.8, zorder=2))
    yy = y + PAD + (hh - h(b)) / 2
    for t in title: TB.append(ax.text(x + w / 2, yy + LT / 2, t, ha="center", va="center", fontsize=FT, fontweight="bold", zorder=3)); yy += LT
    for t in body: TB.append(ax.text(x + w / 2, yy + LB / 2, t, ha="center", va="center", fontsize=FB, zorder=3)); yy += LB
    FIT.extend((t_, x, y, w, hh, sk) for t_ in TB)
    return (x, y, w, hh)
def arrow(p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=6, lw=0.8, color="#444444", shrinkA=0, shrinkB=0, zorder=4))
def head(x, y, letter, text):
    ax.add_patch(Circle((x + 0.25, y), 0.22, fc=BADGE[letter], ec="none", zorder=3)); ax.text(x + 0.25, y, letter, ha="center", va="center", color="white", fontsize=7, fontweight="bold", zorder=4)
    ax.text(x + 0.65, y, text, ha="left", va="center", fontsize=8.5, fontweight="bold", color="#333333")

head(XL - 0.15, 0.32, "a", "Label branch"); head(XR - 0.15, 0.32, "b", "Satellite branch")
last = {}
for col, x, key in ((L, XL, "L"), (S, XR, "S")):
    y = top_branch; prev = None
    for b in col:
        r = draw(b, x, y, CW)
        if prev: arrow((x + CW / 2, prev[1] + prev[3]), (x + CW / 2, y))
        prev = r; y += r[3] + GAP
    last[key] = prev
head(XL - 0.15, y_c + 0.25, "c", "Tile assembly")
rp = draw(PAIR, XL, y_pair, XR + CW - XL)
for k in ("L", "S"): arrow((last[k][0] + CW / 2, last[k][1] + last[k][3]), (last[k][0] + CW / 2, y_pair))
rw = draw(WATER, XL, y_w, CW, hw); rt = draw(TARGET, XR, y_w, CW, hw)
arrow((XL + CW / 2, y_pair + rp[3]), (XL + CW / 2, y_w)); arrow((XL + CW, y_w + hw / 2), (XR + 0.15, y_w + hw / 2))
rs = draw(SPLITS, XL, y_s, CW, hs); rn = draw(NORM, XR, y_s, CW, hs)
ym = y_w + hw + (GAP + 0.15) / 2                                               # target -> splits (elbow, as in pipeline.png)
ax.plot([XR + CW / 2, XR + CW / 2, XL + CW / 2], [y_w + hw, ym, ym], color="#444444", lw=0.8, zorder=4); arrow((XL + CW / 2, ym), (XL + CW / 2, y_s))
arrow((XL + CW, y_s + hs / 2), (XR, y_s + hs / 2))
fig.canvas.draw(); _rd = fig.canvas.get_renderer(); _inv = ax.transData.inverted(); OVER = []    # text-fit check (margin 0.05 cm)
for t_, x, y, w, hh, sk in FIT:
    (x0, ya), (x1, yb) = _inv.transform(t_.get_window_extent(_rd).get_points()); y0, y1 = sorted((ya, yb))
    lft = max(x + sk * (1 - (yy - y) / hh) for yy in (y0, y1)); rgt = min(x + w - sk * (yy - y) / hh for yy in (y0, y1))
    if x0 < lft + 0.05 or x1 > rgt - 0.05: OVER.append((t_.get_text(), round(x0 - lft, 3), round(rgt - x1, 3)))
print(json.dumps(dict(text_lines_checked=len(FIT), overflow=OVER), ensure_ascii=False)); assert not OVER, OVER
os.makedirs(a.out, exist_ok=True); readme_png = f"{a.out}/pipeline.png"
fig.savefig(readme_png, dpi=a.readme_dpi)                                       # docs/figures/pipeline.png = same drawing, higher dpi (saved before F.save closes the figure)
m1 = F.save(fig, "Figure2_pipeline", a.out, exts=("pdf", "png"), dpi=a.dpi)
meta = dict(figure=m1, readme_png=readme_png, readme_dpi=a.readme_dpi, width_cm=W_CM, height_cm=round(H_CM, 2), counts=C)
json.dump(meta, open(f"{a.out}/Figure2_pipeline_meta.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(meta, ensure_ascii=False))
