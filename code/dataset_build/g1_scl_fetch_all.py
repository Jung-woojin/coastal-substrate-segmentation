"""Sentinel-2 SCL on the 10 m sheet window of every evaluated (sheet, candidate) pair, read as in t3_ocm.py."""
import os
import build_paths as BP
for k, v in dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_HTTP_MULTIPLEX="YES",
                 VSI_CACHE="TRUE", GDAL_CACHEMAX="128", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2", OMP_NUM_THREADS="1").items(): os.environ.setdefault(k, v)
import csv, json, sys, time, collections
os.environ.setdefault("SELECTION_DIR", f"{BP.PASS1_ROOT}/selection"); sys.path.insert(0, BP.CODE); sys.dont_write_bytecode = True
import numpy as np, rasterio
from rasterio.windows import from_bounds, Window
from rasterio.enums import Resampling
from concurrent.futures import ProcessPoolExecutor
import r_common as R
OUT = f"{BP.BUILD_ROOT}/selection/scl_all"
SEL = {r["original_overlay_id"]: r for r in csv.DictReader(open(f"{R.RS}/final/selection_final_candidate.csv", encoding="utf-8"))}
CORR_IDS = {o["oid"] for o in R.corrected()}
ST = {(r["overlay_id"], r["unit"].rsplit("__", 1)[0]): r for r in csv.DictReader(open(f"{R.RS}/gate_all/stats_new.csv", encoding="utf-8"))}
JOBS = collections.defaultdict(dict)
for path, keep in ((f"{R.WBASE}/candidates_base.csv", set(SEL) - CORR_IDS), (f"{R.RS}/candidates.csv", CORR_IDS & set(SEL))):
    for r in csv.DictReader(open(path, encoding="utf-8")):
        o = r["overlay_id"]
        if o not in keep or r["date"] in R.BLACKLIST: continue
        s = ST.get((o, r["cand_id"]))
        if not s or s.get("error"): continue
        JOBS[r["cand_id"]][o] = sorted(r["members"].split(";"))
WIN = {}
for f, ids in ((f"{R.WBASE}/overlay_windows.npz", None), (f"{R.RS}/overlay_windows.npz", CORR_IDS)):
    z = np.load(f, allow_pickle=True)
    for i, o in enumerate(z["overlay_ids"].tolist()):
        if ids is None or o in ids: WIN[o] = (np.asarray(z["bounds"][i], float), tuple(int(x) for x in z["shape"][i]))
ASSET = json.load(open(f"{R.WBASE}/item_assets.json")); ASSET.update(json.load(open(f"{R.RS}/item_assets.json")))
OIX = {o: i for i, o in enumerate(sorted(SEL))}
def unit(cid):
    if os.path.exists(f"{OUT}/{cid}.csv"): return cid, "cached"
    ovm = JOBS[cid]; ds = {}; rows = []; arrs = {}
    def get(it):
        if it in ds: return ds[it]
        h = (ASSET.get(it) or {}).get("SCL")
        for a in range(4):
            try: ds[it] = rasterio.open(f"/vsicurl/{h}"); return ds[it]
            except Exception as e:
                if a == 3 or not h: ds[it] = None; return None
                time.sleep(3 * (a + 1))
    for o in sorted(ovm):
        (x0, y0, x1, y1), (H, W) = WIN[o]; out = np.zeros((H, W), np.uint8); err = ""
        for it in ovm[o]:
            s = get(it)
            if s is None: err = f"open fail {it}"; break
            w = from_bounds(x0, y0, x1, y1, transform=s.transform); sc = W / w.width
            c0w, r0w = max(0.0, w.col_off), max(0.0, w.row_off); c1w, r1w = min(float(s.width), w.col_off + w.width), min(float(s.height), w.row_off + w.height)
            if c1w > c0w and r1w > r0w:
                tc0 = int(round((c0w - w.col_off) * sc)); tc1 = int(round((c1w - w.col_off) * sc)); tr0 = int(round((r0w - w.row_off) * sc)); tr1 = int(round((r1w - w.row_off) * sc))
                if tc1 > tc0 and tr1 > tr0:
                    for a in range(3):
                        try:
                            tmp = s.read(1, window=Window(c0w, r0w, c1w - c0w, r1w - r0w), out_shape=(tr1 - tr0, tc1 - tc0), resampling=Resampling.nearest); break
                        except Exception as e:
                            if a == 2: err = f"read fail {it}: {str(e)[:80]}"
                            time.sleep(3)
                    if err: break
                    sub = out[tr0:tr1, tc0:tc1]; m = (sub == 0) & (tmp != 0); sub[m] = tmp[m]
        if not err: arrs[f"o{OIX[o]}"] = out
        rows.append(dict(cand_id=cid, overlay_id=o, oix=OIX[o], members=";".join(ovm[o]), error=err, scl10_px=int((out == 10).sum()) if not err else "", nodata_px=int((out == 0).sum()) if not err else ""))
    np.savez_compressed(f"{OUT}/{cid}.npz", **arrs)
    with open(f"{OUT}/{cid}.csv", "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    return cid, f"{len(rows)} ov, err {sum(bool(r['error']) for r in rows)}"
if __name__ == "__main__":
    U = sorted(JOBS, key=lambda c: -len(JOBS[c])); print("units", len(U), "pairs", sum(len(v) for v in JOBS.values()), flush=True)
    json.dump({"oix": OIX}, open(f"{OUT}/scl_oix.json", "w"), ensure_ascii=False)
    t0 = time.time(); n = 0
    with ProcessPoolExecutor(int(os.environ.get("NPROC", "48"))) as ex:
        for cid, msg in ex.map(unit, U):
            n += 1
            if n % 50 == 0 or "err" in msg and not msg.endswith("err 0"): print(time.strftime("%T"), n, len(U), cid, msg, f"{time.time()-t0:.0f}s", flush=True)
    print("DONE", n, f"{time.time()-t0:.0f}s", flush=True)
