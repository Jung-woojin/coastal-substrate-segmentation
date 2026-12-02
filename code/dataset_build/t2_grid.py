"""Tile grid: the tiling rule of code/pipeline/04_make_sat_gt_fixed_tiles.py on every 2.56 km cell of the fixed grid, with and without the position corrections."""
import csv, glob, json, math, os, sys
import build_paths as BP
import numpy as np, rasterio
from multiprocessing import Pool
from affine import Affine
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.crs import CRS

OUT = f"{BP.BUILD_ROOT}/grid_work/out"
assert (sys.argv[1] if len(sys.argv) > 1 else "") == "final", "usage: t2_grid.py final"
FINAL = True
SATD = f"{BP.BUILD_ROOT}/selection/mosaics_final/sat"
LAB = "f1b"; LAB_TAG = "final"
LABD = LAB
UTM = CRS.from_epsg(32652); ULX0, ULY0, STEP = 255210.0, 4194740.0, 2560.0
REGION_OF_BUNDLE = {"2017_taean": "west_taean", "2015_south": "south_west", "2017_goheung": "south_west", "2018_YS": "south_west",
                    "2019_NH": "south_east", "2020_goseong": "south_east", "2020_changwon": "south_east", "2020_busan": "south_east",
                    "2015_east": "east", "2016_sheet": "east", "2017_uljin": "east"}
RNAME = {"west_taean": "West (Taean)", "south_west": "South-West", "south_east": "South-East", "east": "East"}
# corrections (minutes); changwon_012 = PDF bbox
SHIFT = {"2017_goheung_goheung_035": (-1.5, 3.0), "2019_NH_044": (-1.5, 0.0), "2019_NH_058": (-1.5, 0.0), "2019_NH_020": (0.0, -0.5)}
CW12 = "2020_changwon_012"; CW12_BBOX = (128.5, 35.0625, 128.525, 35.0875)

# overlay ids: everything is keyed by the ASCII overlay_id of the public meta (image_file stem)
MAP = {}
META = {}
for r in csv.DictReader(open(f"{BP.PIPELINE}/overlays_meta_with_year_bbox.csv", encoding="utf-8")):
    oid = os.path.splitext(os.path.basename(r["image_file"]))[0]
    try: META[oid] = (int(r["year"]), round(float(r["min_lon"]), 4), round(float(r["min_lat"]), 4), round(float(r["max_lon"]), 4), round(float(r["max_lat"]), 4))
    except ValueError: pass
for r in csv.DictReader(open(f"{BP.SOURCE_MAPS}/index.csv", encoding="utf-8-sig")):
    if not r["overlay_id"].startswith("2018_geopdf_"): MAP.setdefault(r["original_overlay_id"], r["overlay_id"])
KEY2OID = {}
for k, v in META.items(): KEY2OID.setdefault(v, []).append(k)
R1D = f"{BP.BUILD_ROOT}/f1b_final/new"
INV = {}
def region(oid):
    hit = [r for b, r in REGION_OF_BUNDLE.items() if oid.startswith(b)]; return hit[0] if len(hit) == 1 else "?"


def overlaps(a, b):
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def build_inputs():
    sats = {}
    for p in sorted(glob.glob(f"{SATD}/*.tif")):
        k = MAP[os.path.basename(p)[:-4]]
        with rasterio.open(p) as s: sats[k] = dict(path=p, bounds=tuple(s.bounds), virt=None)
    def info(p, src):
        with rasterio.open(p) as s: return dict(path=p, bounds=tuple(s.bounds), crs=str(s.crs), tr=tuple(s.transform)[:6], shape=s.shape, src=src)
    r1 = {os.path.basename(p)[:-10]: info(p, "run1") for p in sorted(glob.glob(f"{R1D}/*_label.tif"))}
    gts = dict(r1)
    if LAB == "f1b":
        FINAL_SHEETS = {r["overlay_id"] for r in csv.DictReader(open(f"{BP.CODE}/inputs/sheets_final.csv", encoding="utf-8"))}
        gts = {k: v for k, v in gts.items() if k in FINAL_SHEETS}; sats = {k: v for k, v in sats.items() if k in FINAL_SHEETS or k == CW12}
    return sats, gts, dict(n_run1=len(r1))


def scenario(sats, gts, corrected):
    S = {k: dict(v) for k, v in sats.items()}; G = {k: dict(v) for k, v in gts.items()}
    for k in G: G[k]["dxy"] = (0.0, 0.0)
    if corrected:
        for oid, (dlat, dlon) in SHIFT.items():
            if oid in G: G[oid]["dxy"] = (dlon / 60.0, dlat / 60.0)
        ko = CW12
        if ko in G:
            h, w = G[ko]["shape"]; G[ko]["tr_force"] = tuple(Affine((CW12_BBOX[2] - CW12_BBOX[0]) / w, 0, CW12_BBOX[0], 0, -(CW12_BBOX[3] - CW12_BBOX[1]) / h, CW12_BBOX[3]))[:6]
    for k, g in G.items():
        b = g["bounds"]; dx, dy = g["dxy"]
        if g.get("tr_force"):
            t = Affine(*g["tr_force"]); h, w = g["shape"]; b = (t.c, t.f + t.e * h, t.c + t.a * w, t.f)
        g["wb"] = (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)
        g["ub"] = transform_bounds(g["crs"], UTM, *g["wb"], densify_pts=21)
    return S, G


def cell_bounds(r, c):
    l = ULX0 + c * STEP; t = ULY0 - r * STEP; return (l, t - STEP, l + STEP, t)


def eval_cell(rc, S, G, arrays=False):
    r, c = rc; tb = cell_bounds(r, c); tr = Affine(10, 0, tb[0], 0, -10, tb[3])
    so = [k for k in sorted(S) if overlaps(S[k]["bounds"], tb) and k in G]          # matched sats only
    if not so: return dict(status="no_sat_overlap")
    go = [k for k in so if overlaps(G[k]["ub"], tb)]
    if not go: return dict(status="no_gt_overlap", n_sat=len(so))
    filled = np.zeros((256, 256), bool)
    xs = tb[0] + 5 + 10 * np.arange(256); ys = tb[3] - 5 - 10 * np.arange(256)
    for k in so:
        if S[k]["virt"]:
            b = S[k]["virt"]; m = ((xs >= b[0]) & (xs < b[2]))[None, :] & ((ys > b[1]) & (ys <= b[3]))[:, None]
        else:
            tmp = np.zeros((256, 256), np.uint16)
            with rasterio.open(S[k]["path"]) as s:
                reproject(rasterio.band(s, 1), tmp, src_transform=s.transform, src_crs=s.crs, src_nodata=s.nodata if s.nodata is not None else 0,
                          dst_transform=tr, dst_crs=UTM, dst_nodata=0, resampling=Resampling.nearest)
            m = tmp != 0
        filled |= m
    nod = 1.0 - float(filled.mean())
    if nod >= 0.6: return dict(status="sat_nodata_ge_60pct", n_sat=len(so), n_gt=len(go), sat_nodata=round(nod, 4))
    ftr = Affine(2, 0, tb[0], 0, -2, tb[3]); fine = np.full((1280, 1280), 255, np.uint8); fsrc = np.full((1280, 1280), -1, np.int16)
    for j, k in enumerate(go):
        g = G[k]; tmp = np.full((1280, 1280), 255, np.uint8)
        with rasterio.open(g["path"]) as s:
            t0 = Affine(*g["tr_force"]) if g.get("tr_force") else s.transform; dx, dy = g["dxy"]
            st = Affine(t0.a, t0.b, t0.c + dx, t0.d, t0.e, t0.f + dy)
            reproject(rasterio.band(s, 1), tmp, src_transform=st, src_crs=s.crs, src_nodata=s.nodata if s.nodata is not None else 255,
                      dst_transform=ftr, dst_crs=UTM, dst_nodata=255, resampling=Resampling.nearest)
        m = (tmp != 255) & (fine == 255); fine[m] = tmp[m]; fsrc[m] = j
    blk = fine.reshape(256, 5, 256, 5).transpose(0, 2, 1, 3).reshape(256, 256, 25)
    ign = (blk == 255).sum(-1) >= 13                                               # >= 50 % of 25 (12.5 -> 13)
    cnt = np.stack([(blk == v).sum(-1) for v in range(11)], -1); mode = cnt.argmax(-1)  # argmax = lowest code on ties, as np.bincount/argmax
    gt = np.where(ign, 255, mode + 1).astype(np.uint8); gt[~filled] = 255
    ig = float((gt == 255).mean())
    sb = fsrc.reshape(256, 5, 256, 5).transpose(0, 2, 1, 3).reshape(256, 256, 25)
    contrib = {}
    for j, k in enumerate(go):
        n = int(((sb == j).sum(-1)[gt != 255]).sum()); contrib[k] = n
    dom = max(contrib, key=lambda x: contrib[x]) if contrib else ""
    d = dict(status=("kept" if ig < 0.6 else "gt_ignore_ge_60pct"), n_sat=len(so), n_gt=len(go), sat_nodata=round(nod, 4), gt_ignore=round(ig, 4),
             gt_overlays=";".join(k for k in go), sat_overlays=";".join(k for k in so),
             dominant=dom, region=RNAME.get(region(dom), "?"), contrib=json.dumps(contrib, ensure_ascii=False),
             **{f"px_c{v}": int((gt == v).sum()) for v in range(1, 12)}, px_substrate=int(((gt >= 1) & (gt <= 4)).sum()))
    if arrays: d.update(_gt=gt, _filled=filled)
    return d


def work(rc):
    o = eval_cell(rc, SO, GO); c = eval_cell(rc, SC, GC)
    return rc, o, c


sats, gts, MINFO = build_inputs()
SO, GO = scenario(sats, gts, False); SC, GC = scenario(sats, gts, True)
if __name__ == "__main__":
    # candidate cells: every cell touched by any sat footprint or gt footprint in either scenario
    cells = set()
    for S, G in ((SO, GO), (SC, GC)):
        for bb in [v["bounds"] for k, v in S.items() if k in G] + [v["ub"] for v in G.values()]:
            c0 = int((bb[0] - ULX0) // STEP); c1 = int((bb[2] - ULX0) // STEP); r0 = int((ULY0 - bb[3]) // STEP); r1 = int((ULY0 - bb[1]) // STEP)
            for r in range(max(0, r0), r1 + 1):
                for c in range(max(0, c0), c1 + 1): cells.add((r, c))
    cells = sorted(cells); print("candidate cells", len(cells), "sats", len(sats), "gts", len(gts), flush=True)
    with Pool(16) as p: R = p.map(work, cells, chunksize=4)
    rows = []
    for (r, c), o, cc in R:
        tid = f"tile_r{r:05d}_c{c:05d}"
        row = dict(tile_id=tid, O_status=o["status"], C_status=cc["status"])
        for pre, d in (("O_", o), ("C_", cc)):
            for k, v in d.items():
                if k != "status": row[pre + k] = v
        rows.append(row)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{OUT}/t2_cells_{LAB_TAG}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval=""); w.writeheader(); w.writerows(rows)
    KO = {r["tile_id"] for r in rows if r["O_status"] == "kept"}; KC = {r["tile_id"] for r in rows if r["C_status"] == "kept"}
    rep = dict(labels=LABD, n_sat=len(sats), n_gt=len(gts), n_matched=len([k for k in sats if k in gts]), candidate_cells=len(cells),
               O_kept=len(KO), C_kept=len(KC), kept_in_C_only=sorted(KC - KO), kept_in_O_only=sorted(KO - KC),
               gt_missing_for_sat=sorted(k for k in sats if k not in gts), corrected_in_labels={o: (gts[o]["src"] if o in gts else None) for o in list(SHIFT) + [CW12]},
               **MINFO)
    json.dump(rep, open(f"{OUT}/t2_summary_{LAB_TAG}.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: (v if not isinstance(v, list) or len(v) < 40 else f"{len(v)} items") for k, v in rep.items()}, ensure_ascii=False))
