"""Source sheet of every 10 m label pixel (most frequent 2 m winner of its 5 x 5 block) in <OUT>/label_attrib.csv (usage: f5_label_attrib.py <BUILD_DIR> <OUT>)."""
import os, sys, csv, json
import build_paths as BP
sys.dont_write_bytecode = True
import numpy as np, rasterio
from multiprocessing import Pool
BUILD, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
W = f"{BP.BUILD_ROOT}"
os.environ.setdefault("IMG_DIR", f"{W}/images_final")
sys.argv = ["f2_build.py", f"{W}/f1b_final/new", f"{BP.CODE}/inputs/corrections.json", BUILD, "1"]
sys.path.insert(0, BP.CODE)
src = open(f"{BP.CODE}/f2_build.py", encoding="utf-8").read().split('if __name__ == "__main__":')[0]
F2 = {"__file__": f"{BP.CODE}/f2_build.py", "__name__": "f2lib"}; exec(compile(src, "f2_build.py", "exec"), F2)
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
YEAR = {r["overlay_id"]: r["sheet_set_year"] for r in csv.DictReader(open(f"{BP.SOURCE_MAPS}/index.csv", encoding="utf-8-sig"))}


def one(t):
    with rasterio.open(f"{F2['IMG']}/{t}_sat.tif") as s: tr = s.transform; crs = s.crs
    tb = (tr.c, tr.f - 2560.0, tr.c + 2560.0, tr.f); ftr = from_origin(tr.c, tr.f, 2.0, 2.0)
    fine = np.full((1280, 1280), 255, np.uint8); win = np.full((1280, 1280), -1, np.int16); hit = [o for o in F2["OVS"] if F2["ov"](F2["BND"][o], tb)]
    for k, o in enumerate(hit):
        st, scrs, _ = F2["src_tr"](o); buf = np.full((1280, 1280), 255, np.uint8)
        with rasterio.open(f"{F2['LS']}/{o}_label.tif") as s: arr = s.read(1)
        reproject(arr, buf, src_transform=st, src_crs=scrs, src_nodata=255, dst_transform=ftr, dst_crs=crs, dst_nodata=255, resampling=Resampling.nearest)
        m = (buf != 255) & (fine == 255); fine[m] = buf[m]; win[m] = k
    raw10 = F2["reduce10"](fine)
    ref = np.load(f"{BUILD}/premask10/{t}.npz")["raw10"]
    if not np.array_equal(raw10.astype(np.uint8), ref): return dict(tile_id=t, error="raw10 mismatch")
    blk = win.reshape(256, 5, 256, 5).transpose(0, 2, 1, 3).reshape(256, 256, 25)
    K = len(hit); cnt = np.stack([(blk == k).sum(2) for k in range(K)], 2) if K else np.zeros((256, 256, 0), int)
    src10 = np.where(raw10 != 255, cnt.argmax(2) if K else -1, -1)
    px = {hit[k]: int((src10 == k).sum()) for k in range(K) if (src10 == k).any()}
    order = sorted(px, key=lambda o: (-px[o], o)); nos = int((src10 < 0).sum())
    assert sum(px.values()) + nos == 65536
    return dict(tile_id=t, contributing_overlays=";".join(order), contributing_overlay_px=";".join(str(px[o]) for o in order), px_no_sheet=nos,
                n_contributing_overlays=len(order), dominant_overlay=(order[0] if order else ""), sheet_set_years=";".join(sorted({YEAR[o] for o in order})), error="")


if __name__ == "__main__":
    T = [r["tile_id"] for r in csv.DictReader(open(F2["TILES"], encoding="utf-8-sig"))]
    with Pool(48) as p: R = p.map(one, T, chunksize=2)
    bad = [r["tile_id"] for r in R if r["error"]]
    with open(f"{OUT}/label_attrib.csv", "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, list(R[0])); w.writeheader(); w.writerows(R)
    print(json.dumps(dict(tiles=len(R), raw10_mismatch=bad[:10], n_mismatch=len(bad), sum_check="attributed pixels + no-sheet pixels = 65,536 in every tile"), ensure_ascii=False))
