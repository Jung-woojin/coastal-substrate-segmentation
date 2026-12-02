"""Label tiles: corrected sheet positions, 2 m grid, first-wins merge, 5 x 5 mode to 10 m and the NDWI water mask of the tile image (usage in code/README.md)."""
import os, sys, csv, json, glob, time, hashlib
import build_paths as BP
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.transform import from_origin, Affine
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import overlay_order as OO
LS, CORR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; NP = int(sys.argv[4]) if len(sys.argv) > 4 else 64
IMG = os.environ["IMG_DIR"]
INTERMEDIATE = os.environ.get("INTERMEDIATE", "0") == "1"
TILES = os.environ.get("TILES_CSV", f"{BP.BUILD_ROOT}/grid_final/tiles_final.csv")
SHEETS = f"{BP.CODE}/inputs/sheets_final.csv"
CM5 = {1: 1, 2: 2, 3: 3, 4: 4, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0, 11: 0, 254: 0}
C = json.load(open(CORR))
assert os.path.basename(os.path.normpath(LS)) == "new" or os.environ.get("DIAG_VARIANT") == "1", f"LABEL_SCENE_DIR must be the new variant of the transcription output (diagnostic builds: DIAG_VARIANT=1): {LS}"
LOGP = f"{LS}/transcribe_log.csv" if os.path.exists(f"{LS}/transcribe_log.csv") else f"{os.path.dirname(os.path.normpath(LS))}/transcribe_log.csv"
LOG = {r["overlay_id"]: r for r in csv.DictReader(open(LOGP, encoding="utf-8"))}
FIN = [r["overlay_id"] for r in csv.DictReader(open(SHEETS, encoding="utf-8"))]
assert all(LOG[o]["status"] == "ok" for o in FIN), "a sheet of the final list has no successful transcription"
OVS = OO.ordered(FIN)
SH = {o: (C[o]["dlat_min"] / 60.0, C[o]["dlon_min"] / 60.0) for o in C if o in LOG}


def src_tr(o):
    with rasterio.open(f"{LS}/{o}_label.tif") as s: tr, crs, b = s.transform, s.crs, s.bounds
    dlat, dlon = SH.get(o, (0.0, 0.0))
    return (Affine.translation(dlon, dlat) * tr if (dlat or dlon) else tr), crs, (b.left + dlon, b.bottom + dlat, b.right + dlon, b.top + dlat)


BND = {}
for o in OVS:
    _, crs, b = src_tr(o); BND[o] = transform_bounds(crs, "EPSG:32652", *b, densify_pts=21)


def ov(a, b): return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def reduce10(fine):
    blk = fine.reshape(256, 5, 256, 5).transpose(0, 2, 1, 3).reshape(256, 256, 25).astype(np.int64)
    ign = blk == 255; cnt = np.stack([(blk == c).sum(2) for c in range(11)], 2)
    cls = cnt.argmax(2); nval = cnt.sum(2); raw = np.full((256, 256), 255, np.int64)
    ok = (ign.mean(2) < 0.5) & (nval > 0); raw[ok] = cls[ok] + 1
    return raw


def target5(raw):
    o = np.full(raw.shape, 255, np.uint8)
    for k, v in CM5.items(): o[raw == k] = v
    return o


def one(t):
    ip = f"{IMG}/{t}_sat.tif"
    with rasterio.open(ip) as s: a = s.read(); tr = s.transform; crs = s.crs; prof = s.profile
    tb = (tr.c, tr.f - 256 * 10.0, tr.c + 256 * 10.0, tr.f); ftr = from_origin(tr.c, tr.f, 2.0, 2.0)
    fine = np.full((1280, 1280), 255, np.uint8); win = np.full((1280, 1280), -1, np.int16); hit = [o for o in OVS if ov(BND[o], tb)]
    for k, o in enumerate(hit):
        str_, scrs, _ = src_tr(o); buf = np.full((1280, 1280), 255, np.uint8)
        with rasterio.open(f"{LS}/{o}_label.tif") as s: arr = s.read(1)
        reproject(arr, buf, src_transform=str_, src_crs=scrs, src_nodata=255, dst_transform=ftr, dst_crs=crs, dst_nodata=255, resampling=Resampling.nearest)
        m = (buf != 255) & (fine == 255); fine[m] = buf[m]; win[m] = k
    raw10 = reduce10(fine)
    g = a[1].astype(np.float32); n = a[3].astype(np.float32); den = g + n; v = den != 0
    nd = np.full(g.shape, np.nan, np.float32); nd[v] = (g[v] - n[v]) / den[v]
    lab = raw10.copy(); lab[v & (nd >= 0.0)] = 254; any0 = np.any(a == 0, axis=0); lab[any0] = 255
    p = dict(driver="GTiff", height=256, width=256, count=1, dtype="uint8", crs=crs, transform=tr, nodata=255, compress="lzw")
    with rasterio.open(f"{OUT}/labels_raw/{t}_gt_watermasked.tif", "w", **p) as d: d.write(lab.astype(np.uint8), 1)
    t5 = target5(lab)
    with rasterio.open(f"{OUT}/labels_target5/{t}_target5.tif", "w", **p) as d: d.write(t5, 1)
    wpx = {hit[k]: int((win == k).sum()) for k in range(len(hit)) if (win == k).any()}
    np.savez_compressed(f"{OUT}/premask10/{t}.npz", raw10=raw10.astype(np.uint8), ndwi=nd.astype(np.float16), any0=any0)
    row = dict(tile_id=t, n_overlays_hit=len(hit), contributing_overlays=";".join(sorted(wpx, key=lambda x: -wpx[x])), contributing_overlay_px2m=";".join(str(wpx[x]) for x in sorted(wpx, key=lambda x: -wpx[x])),
               px_background=int((t5 == 0).sum()), px_sand=int((t5 == 1).sum()), px_gravel=int((t5 == 2).sum()), px_mud=int((t5 == 3).sum()), px_rock=int((t5 == 4).sum()), px_ignore=int((t5 == 255).sum()),
               px_water=int((lab == 254).sum()), px_any0=int(any0.sum()), px_raw10_ignore=int((raw10 == 255).sum()))
    return row


if __name__ == "__main__":
    for d in ("labels_raw", "labels_target5", "premask10"): os.makedirs(f"{OUT}/{d}", exist_ok=True)
    T = [r["tile_id"] for r in csv.DictReader(open(TILES, encoding="utf-8-sig"))]; NT = int(os.environ.get("N_TILES", "756")); assert len(T) == NT == len(set(T)), (len(T), NT)
    miss = [t for t in T if not os.path.exists(f"{IMG}/{t}_sat.tif")]; assert not miss, f"missing images {len(miss)}: {miss[:5]}"
    t0 = time.time()
    with Pool(NP) as p: R = p.map(one, T, chunksize=2)
    with open(f"{OUT}/build_tiles.csv", "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    rep = dict(variant="new", tiles_csv=TILES, sheets_csv=SHEETS, n_sheets=len(OVS), label_scene=LS, transcribe_log=LOGP, f1b_code_sha256=sha(os.path.join(os.path.dirname(os.path.abspath(__file__)), "f1b_transcribe.py")),
               corrections_file=CORR, corrections_sha256=sha(CORR), overlay_order_sha256=sha(os.path.join(os.path.dirname(os.path.abspath(__file__)), "overlay_order.py")),
               images=IMG, intermediate=INTERMEDIATE, n_images=len(T), corrections=C, n_overlays_ok=len(OVS), order="overlay_order.py: sheet_set_year desc, overlay_id asc, first-wins", tiles=len(R), seconds=round(time.time() - t0, 1),
               code_sha256=sha(os.path.abspath(__file__)), labels_raw_sha256={t: sha(f"{OUT}/labels_raw/{t}_gt_watermasked.tif") for t in T})
    json.dump(rep, open(f"{OUT}/build_report.json", "w"), ensure_ascii=False, indent=1); print("done", len(R), rep["seconds"])
