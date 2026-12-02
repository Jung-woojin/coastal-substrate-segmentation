#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 4: regional composition and leave-one-region-out scores by test region."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as F

ap = argparse.ArgumentParser()
ap.add_argument("--tables", default=F.TABLES, help="score tables folder (results/tables)"); ap.add_argument("--dataset-root", default=F.DATASET_ROOT)
ap.add_argument("--splits-dir", default=None, help="default <dataset-root>/splits"); ap.add_argument("--out", default="figures_out"); ap.add_argument("--dpi", type=int, default=300, help="PNG resolution")
ap.add_argument("--composition-source", default="rasters", choices=["rasters", "tiles_csv"])
ap.add_argument("--n-tiles", type=int, default=None, help="default = manifest n_tiles of --dataset-root"); ap.add_argument("--check-inputs", action="store_true")
a = ap.parse_args(); SD = a.splits_dir or f"{a.dataset_root}/splits"
T4 = f"{a.tables}/loro_scores.csv"; S52 = f"{a.tables}/loro_config_by_fold.csv"
ROWS = [(c, l, g) for g, cs, ls in F.NET_GROUPS + [F.RF_GROUP] for c, l in zip(cs, ls)]

def inputs():
    t4 = {(r["config"], r["scope"]): r for r in F.read_csv(T4)}; s52 = {r["config"]: r for r in F.read_csv(S52)}
    miss = [(F.REP_CFG, f) for f in F.FOLDS if (F.REP_CFG, f) not in t4] + [c for c, _, _ in ROWS if c not in s52]
    miss += [f"{c}:{f}" for c, _, _ in ROWS if c in s52 for f in F.FOLDS + ["pooled"] if f not in s52[c]]
    return t4, s52, miss
t4, s52, miss = inputs()
print(json.dumps(dict(T4=T4, S52=S52, splits_dir=SD, missing=miss[:20], n_missing=len(miss)), ensure_ascii=False))
assert not miss, "missing rows/columns in the score tables — stop"
if a.check_inputs: sys.exit(0)

import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
CMAP = F.load_cmap(); TXT, GREY = "#1A1A1A", "#555555"
def tcol(v, vmax): return "white" if v / vmax > 0.58 else TXT
COMP = F.composition(a.dataset_root, SD, a.composition_source)
assert sum(v["n_tiles"] for v in COMP.values()) == (a.n_tiles or F.dataset_counts(a.dataset_root)[0])
RG = F.FOLDS; RGL = [F.RLABEL[f] for f in RG]
fig = plt.figure(figsize=(17.0 * F.CM_IN, 16.0 * F.CM_IN))
def panel(x, y, s): fig.text(x, y, s, fontsize=8.8, fontweight="bold", ha="left", va="top")
def cbar(rect, vmax, step, label):
    cax = fig.add_axes(rect); cb = fig.colorbar(ScalarMappable(Normalize(0, vmax), CMAP), cax=cax, ticks=np.arange(0, vmax + 1e-9, step))
    cb.outline.set_linewidth(0.6); cb.ax.tick_params(labelsize=6.5, length=2.5, width=0.6); cb.set_label(label, fontsize=7, labelpad=3.5)
# (a)
ax = fig.add_axes([0.09, 0.66, 0.30, 0.28]); x = np.arange(len(RG)); bot = np.zeros(len(RG))
for i, c in enumerate(F.SUB):
    v = np.array([COMP[g]["pct"][i] for g in RG])
    ax.bar(x, v, 0.55, bottom=bot, color=F.CLS[c], edgecolor="white", linewidth=0.7, zorder=2)
    for j in range(len(RG)):
        if v[j] >= 6.0: ax.text(x[j], bot[j] + v[j] / 2, F.fmt(v[j], 1), ha="center", va="center", fontsize=6.3, color=("white" if c == "mud" else TXT), zorder=3)
    bot += v
ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xticks(x); ax.set_xticklabels([l.replace(" (", "\n(").replace("-", "-\n") for l in RGL])   # two-line labels ("West\n(Taean)", "South-\nWest", ...)
ax.set_ylabel("Share of substrate pixels (%)"); ax.grid(axis="y", color="#E6E6E6", lw=0.6, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.legend(handles=[Patch(fc=F.CLS[c], ec="none", label=c.capitalize()) for c in F.SUB], loc="center", bbox_to_anchor=(0.24, 0.965), ncol=4, frameon=False, fontsize=7)
panel(0.02, 0.995, "(a)")
# (b)
M = np.array([[F.ms_mean(t4[(F.REP_CFG, g)][f"iou_{c}"]) for c in F.SUB] for g in RG]); vb = F.nice_max(np.nanmax(M), 5)
axb = fig.add_axes([0.58, 0.66, 0.31, 0.28]); axb.imshow(M, cmap=CMAP, vmin=0, vmax=vb, aspect="auto", interpolation="nearest")
for i in range(len(RG)):
    for j in range(4): axb.text(j, i, F.fmt(M[i, j], 1), ha="center", va="center", fontsize=6.8, color=tcol(M[i, j], vb))
axb.set_xticks(range(4)); axb.set_xticklabels([c.capitalize() for c in F.SUB]); axb.set_yticks(range(len(RG))); axb.set_yticklabels(RGL)
axb.set_xticks(np.arange(.5, 3, 1), minor=True); axb.set_yticks(np.arange(.5, len(RG) - 1, 1), minor=True); axb.grid(which="minor", color="white", lw=1.44)   # white separators between cells only
axb.tick_params(which="both", length=0); axb.set_xlabel("Class IoU (%)")
for sp in axb.spines.values(): sp.set_visible(False)
cbar([0.905, 0.66, 0.013, 0.28], vb, 10, "IoU (%)"); panel(0.44, 0.995, "(b)")
# (c) — rows grouped, gap between groups
V = np.array([[F.ms_mean(s52[c][g]) for g in RG + ["pooled"]] for c, _, _ in ROWS]); vc = F.nice_max(np.nanmax(V), 5)
axc = fig.add_axes([0.37, 0.10, 0.50, 0.47]); axc.axis("off")
groups = [g for g, _, _ in F.NET_GROUPS + [F.RF_GROUP]]; gap = 0.45; y = 0; ys = []
for i, (c, l, g) in enumerate(ROWS):
    if i and ROWS[i - 1][2] != g: y += gap
    ys.append(y); y += 1
ncol = len(RG) + 1; axc.set_xlim(0, ncol + 0.15); axc.set_ylim(y, 0)
for i, (c, l, g) in enumerate(ROWS):
    for j in range(ncol):
        xj = j + (0.15 if j == ncol - 1 else 0)                                    # pooled column set apart
        v = V[i, j]; axc.add_patch(Rectangle((xj + 0.02, ys[i] + 0.04), 0.96, 0.92, fc=CMAP(min(v / vc, 1.0)), ec="none"))
        axc.text(xj + 0.5, ys[i] + 0.5, F.fmt(v, 1), ha="center", va="center", fontsize=6.7, color=tcol(v, vc))
    axc.text(-0.08, ys[i] + 0.5, l, ha="right", va="center", fontsize=7)
for g in groups:
    idx = [i for i, r in enumerate(ROWS) if r[2] == g]; axc.text(-1.05, (ys[idx[0]] + ys[idx[-1]] + 1) / 2, g, ha="right", va="center", fontsize=6.8, color=GREY)
for j, lab in enumerate(RGL + ["Pooled"]):
    axc.text(j + (0.15 if j == ncol - 1 else 0) + 0.5, y + 0.25, lab, ha="right", va="top", rotation=20, fontsize=7)
axc.text(ncol / 2, y + 2.2, "Test region", ha="center", va="top", fontsize=8)
cbar([0.885, 0.10, 0.013, 0.47], vc, 5, "Substrate mIoU (%)"); panel(0.02, 0.62, "(c)")
def text_check(fig):                                                             # text check before saving: text outside the figure, text overlapping the panel letters
    import matplotlib.text as mtext; fig.canvas.draw(); r = fig.canvas.get_renderer(); W, H = fig.bbox.width, fig.bbox.height; T = list(fig.texts)
    for lg in fig.legends: T += lg.get_texts()
    for ax_ in fig.axes:
        T += ax_.texts + [ax_.xaxis.label, ax_.yaxis.label, ax_.title]
        for axis_, (lo, hi) in ((ax_.xaxis, sorted(ax_.get_xlim())), (ax_.yaxis, sorted(ax_.get_ylim()))):
            T += [t for v, t in zip(axis_.get_majorticklocs(), axis_.get_ticklabels()) if lo - 1e-9 <= v <= hi + 1e-9]
    T = [t for t in T if isinstance(t, mtext.Text) and t.get_visible() and t.get_text().strip()]; B = {id(t): t.get_window_extent(r) for t in T}
    out = [t.get_text() for t in T if B[id(t)].x0 < -0.5 or B[id(t)].y0 < -0.5 or B[id(t)].x1 > W + 0.5 or B[id(t)].y1 > H + 0.5]
    pl = [t for t in fig.texts if t.get_text() in ("(a)", "(b)", "(c)")]
    ov = [f"{p.get_text()}~{t.get_text()!r}" for p in pl for t in T if t is not p and B[id(p)].overlaps(B[id(t)])]
    print(f"[fig4 text check] texts={len(T)} outside_figure={len(out)} overlap_panel_labels={len(ov)}" + (f" outside={out} overlap={ov}" if out or ov else ""))
text_check(fig)
m = F.save(fig, "Figure4_region_composition_holdout", a.out, dpi=a.dpi)
json.dump(dict(figure=m, inputs=dict(T4=T4, S52=S52, composition_source=a.composition_source, dataset_root=a.dataset_root), composition=COMP,
               fig4b={g: dict(zip(F.SUB, M[i].tolist())) for i, g in enumerate(RG)}, fig4c={c: dict(zip(RG + ["pooled"], V[i].tolist())) for i, (c, _, _) in enumerate(ROWS)},
               vmax_b=vb, vmax_c=vc), open(f"{a.out}/Figure4_values.json", "w"), indent=1)
