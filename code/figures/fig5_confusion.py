#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 5: error structure of the pooled leave-one-region-out evaluation."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as F

ap = argparse.ArgumentParser()
ap.add_argument("--tables", default=F.TABLES); ap.add_argument("--out", default="figures_out"); ap.add_argument("--dpi", type=int, default=300, help="PNG resolution")
ap.add_argument("--check-inputs", action="store_true")
a = ap.parse_args(); TB = a.tables
P = dict(cm=f"{TB}/loro_confusion_{F.REP_CFG}.csv", t4=f"{TB}/loro_scores.csv", eb=f"{TB}/loro_error_balance.csv", bb=f"{TB}/loro_boundary_budget.csv")
NETS = [(c, l, g) for g, cs, ls in F.NET_GROUPS for c, l in zip(cs, ls)]
NM = ["background"] + F.SUB
missing = [k for k, p in P.items() if not os.path.exists(p)]
print(json.dumps(dict(inputs=P, missing_files=missing), ensure_ascii=False))
assert not missing, "missing score tables — stop"
cm = {r["gt\\pred"]: r for r in F.read_csv(P["cm"])}; t4 = {(r["config"], r["scope"]): r for r in F.read_csv(P["t4"])}
eb = {r["config"]: r for r in F.read_csv(P["eb"])}
bb = {r["item"]: r for r in F.read_csv(P["bb"]) if r.get("kind") == "configuration" and r.get("level") == "tile"}
miss = [n for n in NM if n not in cm] + ([] if (F.REP_CFG, "pooled") in t4 else ["t4 pooled"]) + [c for c, _, _ in NETS if c not in eb] + [f"bb:{c}" for c, _, _ in NETS if c not in bb]
print("missing rows", miss); assert not miss, "missing rows — stop"
R = [[float(cm[n][f"rownorm_{m}"]) for m in NM] for n in NM]
B = {c: {m: (F.ms_mean(t4[(F.REP_CFG, "pooled")][f"{k}_{c}"]), F.ms_sd(t4[(F.REP_CFG, "pooled")][f"{k}_{c}"])) for m, k in (("precision", "prec"), ("recall", "rec"), ("iou", "iou"))} for c in F.SUB}
E = {c: dict(omission=float(eb[c]["omission_pct_of_gt_sub"]), commission=float(eb[c]["commission_pct_of_gt_sub"]), total=float(bb[c]["point_pct"]),
             ci95=[float(bb[c]["ci95_lo"]), float(bb[c]["ci95_hi"])]) for c, _, _ in NETS}
bad = {c: round(e["omission"] + e["commission"] - e["total"], 4) for c, e in E.items() if abs(e["omission"] + e["commission"] - e["total"]) > 0.01}
print("omission+commission vs bootstrap point (pp, should be ~0):", bad or "all within 0.01")
if a.check_inputs: sys.exit(0)
assert not bad, "loro_error_balance and loro_boundary_budget disagree — stop"

import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
CMAP = F.load_cmap(); TXT, GREY = "#1A1A1A", "#555555"
def tcol(v, vmax): return "white" if v / vmax > 0.58 else TXT
fig = plt.figure(figsize=(17.0 * F.CM_IN, 16.0 * F.CM_IN))
def panel(x, y, s): fig.text(x, y, s, fontsize=8.8, fontweight="bold", ha="left", va="top")
# (a)
Rm = np.array(R); ax = fig.add_axes([0.17, 0.62, 0.30, 0.33]); ax.imshow(Rm, cmap=CMAP, vmin=0, vmax=100, aspect="auto", interpolation="nearest")
for i in range(5):
    for j in range(5): ax.text(j, i, F.fmt(Rm[i, j], 1), ha="center", va="center", fontsize=7, color=tcol(Rm[i, j], 100), fontweight=("bold" if i == j else "normal"))
lab = [n.capitalize() for n in NM]
ax.set_xticks(range(5)); ax.set_xticklabels(lab, rotation=28, ha="right"); ax.set_yticks(range(5)); ax.set_yticklabels(lab)
ax.set_xticks(np.arange(-.5, 5, 1), minor=True); ax.set_yticks(np.arange(-.5, 5, 1), minor=True); ax.grid(which="minor", color="white", lw=1.32)
ax.tick_params(which="both", length=0); ax.set_xlabel("Predicted class"); ax.set_ylabel("Reference class")
for sp in ax.spines.values(): sp.set_visible(False)
cax = fig.add_axes([0.485, 0.62, 0.015, 0.33]); cb = fig.colorbar(ScalarMappable(Normalize(0, 100), CMAP), cax=cax, ticks=range(0, 101, 20))
cb.outline.set_linewidth(0.6); cb.ax.tick_params(labelsize=6.5); cb.set_label("Row share (%)", fontsize=7); panel(0.01, 0.99, "(a)")
# (b)
met = [("precision", "Precision", "#CFCFCF"), ("recall", "Recall", "#8E8E8E"), ("iou", "IoU", "#2A78D6")]
top = max(B[c][m][0] + B[c][m][1] for c in F.SUB for m, _, _ in met); yb = max(80, F.nice_max(top + 4, 20))
axb = fig.add_axes([0.64, 0.62, 0.34, 0.33]); x = np.arange(4)
for k, (m, lb, col) in enumerate(met):
    axb.bar(x + (k - 1) * 0.262, [B[c][m][0] for c in F.SUB], 0.237, yerr=[B[c][m][1] for c in F.SUB], color=col, label=lb, capsize=2.0, error_kw=dict(elinewidth=0.6, ecolor=GREY, capthick=0.6), zorder=2)
axb.set_ylim(0, yb); axb.set_yticks(np.arange(0, yb + 1, 20)); axb.set_xticks(x); axb.set_xticklabels([c.capitalize() for c in F.SUB]); axb.set_ylabel("Value (%)")
axb.grid(axis="y", color="#E6E6E6", lw=0.6, zorder=0); axb.set_axisbelow(True)
for s in ("top", "right"): axb.spines[s].set_visible(False)
fig.legend(handles=[Patch(fc=col, ec="none", label=lb) for _, lb, col in met], loc="center", bbox_to_anchor=(0.81, 0.97), ncol=3, frameon=False, fontsize=7); panel(0.55, 0.99, "(b)")
# (c)
xr = F.nice_max(max(e["ci95"][1] for e in E.values()) + 5.5, 20); y0, y1 = 0.07, 0.47; n = len(NETS); gap = 0.5
heights = [len(cs) for _, cs, _ in F.NET_GROUPS]; unit = (y1 - y0) / (sum(heights) + gap * (len(heights) - 1)); yt = y1; hl = None
for gi, (gname, cs, ls) in enumerate(F.NET_GROUPS):
    hgt = len(cs) * unit; a_ = fig.add_axes([0.30, yt - hgt, 0.66, hgt]); yt -= hgt + gap * unit; y = np.arange(len(cs))
    om = np.array([E[c]["omission"] for c in cs]); co = np.array([E[c]["commission"] for c in cs]); tot = np.array([E[c]["total"] for c in cs])
    lo = np.array([E[c]["ci95"][0] for c in cs]); hi = np.array([E[c]["ci95"][1] for c in cs])
    a_.barh(y, om, 0.55, color="#6DA7EC", zorder=2, label="Omission (substrate → background)"); a_.barh(y, co, 0.55, left=om, color="#1C5CAB", zorder=2, label="Commission (background → substrate)")
    for i in range(len(cs)): a_.plot([om[i], om[i]], [y[i] - 0.28, y[i] + 0.28], color="white", lw=0.96, solid_capstyle="butt", zorder=2.5)
    end = om + co; a_.errorbar(end, y, xerr=[tot - lo, hi - tot], fmt="none", ecolor=TXT, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=3)
    for i in range(len(cs)): a_.text(end[i] + (hi[i] - tot[i]) + 1.25, y[i], F.fmt(tot[i], 1), ha="left", va="center", fontsize=6.5, color=GREY)
    a_.set_xlim(0, xr); a_.set_ylim(len(cs) - 0.5, -0.5); a_.set_yticks(y); a_.set_yticklabels(ls); a_.tick_params(axis="y", length=0)
    a_.set_xticks(np.arange(0, xr + 1, 20)); a_.grid(axis="x", color="#E6E6E6", lw=0.6, zorder=0); a_.set_axisbelow(True)
    for s in ("top", "right", "left"): a_.spines[s].set_visible(False)
    if gi < len(F.NET_GROUPS) - 1: a_.spines["bottom"].set_visible(False); a_.tick_params(axis="x", labelbottom=False, length=0)
    else: a_.set_xlabel("Substrate–background error (% of reference substrate)")
    fig.text(0.205, yt + gap * unit + hgt / 2, gname, ha="right", va="center", fontsize=6.8, color=GREY)
    if gi == 0: hl = a_.get_legend_handles_labels()
fig.legend(*hl, loc="center", bbox_to_anchor=(0.63, 0.505), ncol=2, frameon=False, fontsize=7); panel(0.01, 0.54, "(c)")
m = F.save(fig, "Figure5_error_structure", a.out, dpi=a.dpi)
json.dump(dict(figure=m, inputs=P, fig5a_rowpct=R, fig5b=B, fig5c=E, ylim_b=yb, xlim_c=xr), open(f"{a.out}/Figure5_values.json", "w"), ensure_ascii=False, indent=1)
