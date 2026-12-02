"""Window of every map sheet (bounding-box envelope plus 1 km, 10 m grid) with its in-bounding-box and substrate masks."""
import csv, sys, numpy as np, rasterio
import build_paths as BP
from rasterio.warp import transform_bounds
sys.path.insert(0, f"{BP.CODE}"); sys.dont_write_bytecode = True
import common_base as C
OV = C.overlays(); G = sorted(o["overlay_id"] for o in OV.values() if o["gate_pass"] and o["bbox"] and o["bbox"][2] > o["bbox"][0] and o["bbox"][3] > o["bbox"][1])
Z = np.load(f"{BP.INPUTS}/premask/labels.npz"); KEEP = {t: i for i, t in enumerate(Z["keep"].tolist())}; PRE = Z["premask"]
T = list(csv.DictReader(open(C.INTER_TILES, encoding="utf-8"))); SUBT = {}
for r in T:
    t = r["tile_id"]
    if t in KEEP: a = PRE[KEEP[t]]
    else:
        with rasterio.open(f"{C.INTER}/labels_raw/{t}_gt_watermasked.tif") as s: a = s.read(1)
    SUBT[t] = ((a >= 1) & (a <= 4), float(r["ulx"]), float(r["uly"]))
B, S, IB, SB = [], [], [], []
for oid in G:
    lb = transform_bounds("EPSG:4326", "EPSG:32652", *OV[oid]["bbox"], densify_pts=21)
    x0 = np.floor((lb[0] - 1000) / 10) * 10; y0 = np.floor((lb[1] - 1000) / 10) * 10; x1 = np.ceil((lb[2] + 1000) / 10) * 10; y1 = np.ceil((lb[3] + 1000) / 10) * 10
    W = int(round((x1 - x0) / 10)); H = int(round((y1 - y0) / 10))
    xc = x0 + 5 + 10 * np.arange(W); yc = y1 - 5 - 10 * np.arange(H)
    inb = (yc[:, None] >= lb[1]) & (yc[:, None] <= lb[3]) & (xc[None, :] >= lb[0]) & (xc[None, :] <= lb[2])
    sub = np.zeros((H, W), bool)
    for t, (m, ux, uy) in SUBT.items():
        if ux >= x1 or ux + 2560 <= x0 or uy <= y0 or uy - 2560 >= y1: continue
        c0 = int(round((max(x0, ux) - x0) / 10)); c1 = int(round((min(x1, ux + 2560) - x0) / 10)); r0 = int(round((y1 - min(y1, uy)) / 10)); r1 = int(round((y1 - max(y0, uy - 2560)) / 10))
        tc0 = int(round((max(x0, ux) - ux) / 10)); tr0 = int(round((uy - min(y1, uy)) / 10))
        sub[r0:r1, c0:c1] |= m[tr0:tr0 + (r1 - r0), tc0:tc0 + (c1 - c0)]
    B.append((x0, y0, x1, y1)); S.append((H, W)); IB.append(inb); SB.append(sub)
np.savez_compressed(f"{C.WORK}/overlay_windows.npz", overlay_ids=np.array(G), bounds=np.array(B), shape=np.array(S), inbbox=np.array(IB, dtype=object), sub=np.array(SB, dtype=object), allow_pickle=True)
print(dict(overlays=len(G), mean_shape=np.mean(S, 0).round(1).tolist(), overlays_with_sub=sum(int(x.any()) for x in SB)))
