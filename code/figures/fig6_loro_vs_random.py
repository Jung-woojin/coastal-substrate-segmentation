# -*- coding: utf-8 -*-
"""Figure 6: leave-one-region-out and random-split predictions of r50_upp_imagenet_W0 on the same tiles (selection in figure6_selection.json)."""
import os, sys, json, argparse
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as F
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, rasterio
from matplotlib.patches import Patch, Rectangle
import matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--dataset-root", default=F.DATASET_ROOT); ap.add_argument("--out", default="figures_out")
ap.add_argument("--selection", default=os.path.join(F.HERE, "figure6_selection.json"))
ap.add_argument("--pred-dir", default=os.path.join(F.HERE, "inputs", "figure6", "predictions"), help="folder of <run_id>.npz (keys tiles, pred)")
ap.add_argument("--runs-dir", default=None, help="alternatively: folder of run folders <run_id>/test_pred5.npz")
ap.add_argument("--dpi", type=int, default=600, help="PNG resolution; the PDF is not affected")
ap.add_argument("--stem", default="Figure6_loro_vs_random")
A = ap.parse_args()

CLS = ["background", "sand", "gravel", "mud", "rock"]; CIDX = {c: i for i, c in enumerate(CLS)}
IGN = -1; NC = 5; lab_cmap = ListedColormap([F.CLS[c] for c in CLS])
HATCH_RGB = np.array([0.60, 0.60, 0.60]); HATCH_BG = np.array([1.0, 1.0, 1.0])
WIN, STRIDE = 128, 32
ROWLAB = {"sand": "Sand", "gravel": "Gravel", "mud": "Mud", "rock": "Rock", "sand_taean": "Sand, West (Taean)"}; RCLS = {"sand_taean": "sand"}
ROWS = ["sand", "gravel", "mud", "rock", "sand_taean"]


def target(ds, t):
    """Image bands, valid-image mask, raw codes and five-class target (-1 = ignore) of a tile."""
    with rasterio.open(f"{ds}/images/{t}_sat.tif") as s_: arr = s_.read()[:9]; nod = s_.nodata
    vimg = np.any(arr != nod, axis=0) if nod is not None else ~np.all(arr == 0, axis=0)
    with rasterio.open(f"{ds}/labels_raw/{t}_gt_watermasked.tif") as s_: raw = s_.read(1).astype(np.int64)
    g = np.full(raw.shape, -1, np.int64)
    for k, v in F.CLASS_MAP.items(): g[raw == k] = v
    g[~vimg] = -1
    return arr, vimg, raw, g


def best_window(g):
    """128 x 128 window with the most target rock pixels (32-pixel stride, ties top-left first)."""
    rk = (g == 4).astype(np.int64); best = (-1, 0, 0)
    for r0 in range(0, 256 - WIN + 1, STRIDE):
        for c0 in range(0, 256 - WIN + 1, STRIDE):
            n = int(rk[r0:r0 + WIN, c0:c0 + WIN].sum())
            if n > best[0]: best = (n, r0, c0)
    return best


def stripes(shape, period=4, width=2): yy, xx = np.mgrid[0:shape[0], 0:shape[1]]; return ((xx + yy) % period) < width
def hatch(rgb, ign): st = stripes(ign.shape); out = rgb.copy(); out[ign] = HATCH_BG; out[ign & st] = HATCH_RGB; return out


def rgb_stretch(a, vimg):
    """True colour from bands 0, 1, 2 (B04, B03, B02), each stretched between its 2nd and 98th percentile of the valid pixels."""
    r = np.stack([a[0], a[1], a[2]], -1); out = np.zeros_like(r)
    for i in range(3):
        ch = r[..., i][vimg]; lo, hi = (np.percentile(ch, 2), np.percentile(ch, 98)) if ch.size else (0, 1); out[..., i] = np.clip((r[..., i] - lo) / max(hi - lo, 1e-6), 0, 1)
    return out


def to_rgb(idx): return np.asarray(lab_cmap(np.clip(idx, 0, 4)))[..., :3]
def tiou(M, k):
    tp = M[k, k]; den = M[k].sum() + M[:, k].sum() - tp; return 100 * tp / den if den else float("nan")


def load_pred(run, t):
    p = f"{A.runs_dir}/{run}/test_pred5.npz" if A.runs_dir else f"{A.pred_dir}/{run}.npz"
    z = np.load(p); tl = [str(x) for x in z["tiles"]]; return z["pred"][tl.index(t)].astype(np.int64)


def prepare(ds, t, preds, zoom):
    """Panels of one row; preds = list of 256 x 256 predictions. The confusion matrices are those of the whole tile."""
    a, vimg, raw, g = target(ds, t); a = a.astype(np.float32); rgb = rgb_stretch(a, vimg); ign = g == IGN; v = ~ign
    cms = [np.bincount((g[v] * NC + p[v]).ravel(), minlength=25).reshape(5, 5) for p in preds]
    zw = None
    if zoom:
        zw = best_window(g); _, r0, c0 = zw; sl = (slice(r0, r0 + WIN), slice(c0, c0 + WIN))
        rgb, g, vimg, preds = rgb[sl], g[sl], vimg[sl], [p[sl] for p in preds]; ign = g == IGN
    return dict(rgb=hatch(rgb, ~vimg), ref=hatch(to_rgb(g), ign), preds=[hatch(to_rgb(p), ign) for p in preds], cms=cms, zw=zw, npx=g.shape[0])


def panel(fig, rect_cm, W_CM, H_CM, img):
    x, y, w, h = rect_cm
    ax = fig.add_axes([x / W_CM, y / H_CM, w / W_CM, h / H_CM]); ax.imshow(img, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_linewidth(0.4); s_.set_color("#AAAAAA")
    return ax


def iou_box(ax, cc, io, zoomed):
    return ax.text(0.970, 0.965, f"{cc} IoU" + (" (tile)" if zoomed else "") + f" = {F.fmt(io, 2)}%", transform=ax.transAxes, fontsize=7.1, va="top", ha="right", color="#1a1a1a",
                   bbox=dict(fc="#FFFFFFCC", ec="#BBBBBB", lw=0.4, pad=1.4))


def scale_bar(ax, npx):
    L = 50; x1, y1 = npx - 6, npx - 7; x0 = x1 - L
    ax.add_patch(Rectangle((x0, y1 - 2.2), L, 2.2, fc="white", ec="#1a1a1a", lw=0.5, zorder=5))
    ax.text((x0 + x1) / 2, y1 - 4.0, "500 m", ha="center", va="bottom", fontsize=7.1, color="white", zorder=6, path_effects=[pe.withStroke(linewidth=1.2, foreground="#1a1a1a")])


def class_legend(fig, x_frac, y_frac, title):
    lh = [Patch(fc=F.CLS[c], ec="#888888", lw=0.3, label=c.capitalize()) for c in CLS] + [Patch(fc="#FFFFFF", ec="#999999", lw=0.4, hatch="////", label="Ignore (excluded)")]
    l1 = fig.legend(handles=lh, loc="lower left", bbox_to_anchor=(x_frac, y_frac), ncol=6, frameon=False, fontsize=6.8, handlelength=1.1, columnspacing=1.0, title=title)
    l1.get_title().set_fontsize(6.8); return l1


def overflow_check(fig):
    """Texts outside the figure, IoU boxes left of their panel, overlapping column titles (record only)."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); fb = fig.bbox; bad = []
    for ax in fig.axes:
        for t in ax.texts:
            bb = t.get_window_extent(r)
            if t.get_bbox_patch() is not None: bb = t.get_bbox_patch().get_window_extent(r)
            if bb.x0 < ax.bbox.x0 - 0.5 and t.get_rotation() == 0: bad.append(("text_left_of_panel", t.get_text()))
            if bb.x0 < fb.x0 or bb.x1 > fb.x1 or bb.y0 < fb.y0 or bb.y1 > fb.y1: bad.append(("text_outside_figure", t.get_text()))
        tt = ax.title
        if tt.get_text():
            bb = tt.get_window_extent(r)
            if bb.x0 < fb.x0 or bb.x1 > fb.x1 or bb.y1 > fb.y1: bad.append(("title_outside_figure", tt.get_text()))
    for t in fig.texts:
        bb = t.get_window_extent(r)
        if bb.x0 < fb.x0 or bb.x1 > fb.x1 or bb.y0 < fb.y0 or bb.y1 > fb.y1: bad.append(("figtext_outside", t.get_text()))
    tb = [(ax.title.get_window_extent(r), ax.title.get_text()) for ax in fig.axes if ax.title.get_text()]
    for i in range(len(tb)):
        for j in range(i + 1, len(tb)):
            if tb[i][0].overlaps(tb[j][0]): bad.append(("titles_overlap", tb[i][1], tb[j][1]))
    return bad


def save(fig, out, stem, dpi):
    """PDF without dates; PNG saved as RGBA and converted to RGB."""
    fig.savefig(f"{out}/{stem}.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
    fig.savefig(f"{out}/{stem}_rgba.png", dpi=dpi); plt.close(fig)
    im = Image.open(f"{out}/{stem}_rgba.png").convert("RGB"); im.save(f"{out}/{stem}.png", dpi=(dpi, dpi)); os.remove(f"{out}/{stem}_rgba.png")
    im = Image.open(f"{out}/{stem}.png")
    png = dict(px=list(im.size), mode=im.mode, dpi=[round(x) for x in im.info["dpi"]], width_cm=round(im.size[0] / dpi * 2.54, 3), height_cm=round(im.size[1] / dpi * 2.54, 3))
    assert im.mode == "RGB" and abs(png["width_cm"] - 17.0) < 0.01, png
    return png


J = json.load(open(A.selection, encoding="utf-8")); CFG = J["config"]; DS = A.dataset_root.rstrip("/")
assert CFG == F.REP_CFG
SEL = {r["row"]: r for r in J["rows"]}
# layout (cm): four square panels per row, 17 cm wide
W_CM = 17.0; LM = 0.082 * W_CM; RM = 0.005 * W_CM; WS, HS = 0.035, 0.050
a = (W_CM - LM - RM) / (4 + 3 * WS); gx = WS * a; gy = HS * a
TOP, BOT = 1.45 - 174 * 2.54 / 600, 0.95; NR = 5   # one-line column titles; a whole number of 600-dpi pixels so the panels stay on the pixel grid
H_CM = TOP + NR * a + (NR - 1) * gy + BOT
fig = plt.figure(figsize=(W_CM * F.CM_IN, H_CM * F.CM_IN))
def xcol(ci): return LM + ci * (a + gx)
def yrow(ri): return H_CM - TOP - (ri + 1) * a - ri * gy
COL = ["(a) Sentinel-2 true colour", "(b) Final target", "(c) Leave-one-region-out", "(d) Random split"]
rec = []
for ri, rc in enumerate(ROWS):
    cc = RCLS.get(rc, rc); k = CIDX[cc]; zoom = rc == "rock"; X = SEL[rc]; t = X["tile"]
    pl = load_pred(X["loro_run"], t); pr = load_pred(X["random_run"], t)
    P = prepare(DS, t, [pl, pr], zoom); il, ir = tiou(P["cms"][0], k), tiou(P["cms"][1], k)
    assert abs(il - X["loro_tile_iou"]) < 1e-9 and abs(ir - X["random_tile_iou"]) < 1e-9, (rc, il, ir)
    if zoom: assert [P["zw"][1], P["zw"][2], P["zw"][0]] == [X["zoom"]["row_offset"], X["zoom"]["col_offset"], X["zoom"]["gt_rock_px_in_window"]], P["zw"]
    for ci, img in enumerate([P["rgb"], P["ref"], P["preds"][0], P["preds"][1]]):
        ax = panel(fig, (xcol(ci), yrow(ri), a, a), W_CM, H_CM, img)
        if ri == 0: ax.set_title(COL[ci], fontsize=7.5, pad=3)
        if ci == 0: ax.text(-0.040, 0.5, ROWLAB[rc], transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=8)
        if ci == 0 and zoom: scale_bar(ax, P["npx"])
        if ci == 2: iou_box(ax, cc, il, zoom)
        if ci == 3: iou_box(ax, cc, ir, zoom)
    rec.append(dict(row=rc, tile=t, region=X["region"], split_k=X["split_k"], seed=X["seed"], loro_run=X["loro_run"], random_run=X["random_run"],
                    loro_tile_iou=il, random_tile_iou=ir, printed=[F.fmt(il, 2), F.fmt(ir, 2)],
                    zoom=dict(row_offset=P["zw"][1], col_offset=P["zw"][2], gt_rock_px_in_window=P["zw"][0]) if zoom else None))
class_legend(fig, LM / W_CM, 0.0, "Final target and prediction classes")
bad = overflow_check(fig)
os.makedirs(A.out, exist_ok=True)
png = save(fig, A.out, A.stem, A.dpi)
json.dump(dict(config=CFG, layout_cm=dict(width=W_CM, height=round(H_CM, 3), panel=round(a, 3)), rows=rec, layout_problems=bad, png=png),
          open(f"{A.out}/{A.stem}_render_record.json", "w"), indent=1, default=str)
print(json.dumps(dict(png=png, problems=bad, rows=[(x["row"], x["tile"], x["split_k"], x["printed"]) for x in rec])))
