"""Download and mosaic the selected scenes of every sheet (usage: READER=<module.py> TAG=<name> NPROC=48 python3 r7_mosaics.py <selection_csv>)."""
import csv, importlib.util, json, os, subprocess, sys, time, types
import build_paths as BP
sys.path.insert(0, f"{BP.CODE}"); sys.dont_write_bytecode = True
import numpy as np, rasterio
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import r_common as R
import common_mosaic as CMOS
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR"); os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
for k, v in (("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif"), ("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES"), ("GDAL_HTTP_MULTIPLEX", "YES"), ("VSI_CACHE", "TRUE"), ("GDAL_HTTP_MAX_RETRY", "5"), ("GDAL_HTTP_RETRY_DELAY", "2")): os.environ.setdefault(k, v)
for name in ("pystac_client", "tide_lookup"):
    m = types.ModuleType(name)
    if name == "pystac_client": m.Client = object
    else: m.get_tide_series_around = lambda *a, **k: None
    sys.modules.setdefault(name, m)
READER = os.environ.get("READER", f"{R.C.PIPE}/03_download_sat.py"); FUNC = os.environ.get("READER_FUNC", "download_s2_multiband_10m"); TAG = os.environ.get("TAG", "test")
spec = importlib.util.spec_from_file_location("reader_mod", READER); RM = importlib.util.module_from_spec(spec); spec.loader.exec_module(RM); DL = getattr(RM, FUNC)
SEL = sys.argv[1] if len(sys.argv) > 1 else f"{R.RS}/final/selection_final.csv"
OUT = f"{R.RS}/mosaics_{TAG}"
for d in ("sat_members", "sat", "sat_gidx"): os.makedirs(f"{OUT}/{d}", exist_ok=True)
class Item:
    def __init__(self, j): self.id = j["id"]; self.properties = j["properties"]; self.assets = {k: types.SimpleNamespace(href=v["href"]) for k, v in j["assets"].items()}
ITEMS = {}


def fetch(a):
    oid, it, bbox = a; p = f"{OUT}/sat_members/{oid}__{it}.tif"
    if os.path.exists(p): return a, ""
    tmp = Path(p + f".{os.getpid()}.tmp.tif")
    for k in range(3):
        try: DL(Item(ITEMS[it]), bbox, tmp); os.replace(tmp, p); return a, ""
        except Exception as e:
            if k == 2: return a, f"{type(e).__name__}: {str(e)[:160]}"
            time.sleep(5 * (k + 1))


def mosaic(r):
    oid = r["overlay_id"]; members = r["members"].split(";"); arrs = []
    for it in members:
        with rasterio.open(f"{OUT}/sat_members/{oid}__{it}.tif") as s:
            if not arrs: prof = s.profile; tr0, sh0 = s.transform, (s.height, s.width)
            elif s.transform != tr0 or (s.height, s.width) != sh0: raise RuntimeError(f"grid mismatch {oid} {it}")
            arrs.append(s.read())
    merged, gidx, filled = CMOS.merge_valid9(arrs)
    with rasterio.open(f"{OUT}/sat/{oid}.tif", "w", **prof) as d: d.write(merged)
    gp = dict(prof); gp.update(count=1, dtype="uint8", nodata=255)
    with rasterio.open(f"{OUT}/sat_gidx/{oid}.tif", "w", **gp) as d: d.write(gidx, 1)
    meta = dict(overlay_id=oid, cand_id=r["cand_id"], members=members, bbox=[float(x) for x in r["bbox"].split(";")], valid_pct=round(100.0 * float(filled.mean()), 3),
                px_by_granule={it: int((gidx == k).sum()) for k, it in enumerate(members)}, any_band_zero_px=int(np.any(merged == 0, axis=0).sum()), reader=READER)
    json.dump(meta, open(f"{OUT}/sat_gidx/{oid}.json", "w"), indent=1, ensure_ascii=False)
    v = dict(overlay_id=oid, reuse_side_maps=(r["cand_id"] == R.SINTER.get(oid, {}).get("cand_id") and r.get("bbox_corrected") != "True"), valid_pct=meta["valid_pct"])
    return v


if __name__ == "__main__":
    T0 = time.time(); S = [r for r in csv.DictReader(open(SEL, encoding="utf-8")) if r["cand_id"]]
    for r in S:
        if "original_overlay_id" in r: r["public_id"] = r["overlay_id"]; r["overlay_id"] = r["original_overlay_id"]
        assert R.I2P[r["overlay_id"]] == r.get("public_id", R.I2P[r["overlay_id"]]), r["overlay_id"]
    assert len({r["overlay_id"] for r in S}) == len(S)
    jobs = sorted({(r["overlay_id"], it, tuple(float(x) for x in r["bbox"].split(";"))) for r in S for it in r["members"].split(";")})
    ids = sorted({it for _, it, _ in jobs}); full = json.load(open(f"{R.RS}/items_full.json")); ITEMS.update({k: v for k, v in full.items() if k in ids})
    miss = [i for i in ids if i not in ITEMS]
    if miss: ITEMS.update(R.C.stac_items(miss))
    with ProcessPoolExecutor(int(os.environ.get("NPROC", "48"))) as ex: F = list(ex.map(fetch, [(o, it, list(b)) for o, it, b in jobs], chunksize=1))
    err = [(a[0], a[1], e) for a, e in F if e]
    if err: json.dump(dict(errors=err), open(f"{OUT}/r7_report.json", "w"), indent=1, ensure_ascii=False); print("download errors", err[:5]); sys.exit(1)
    with ProcessPoolExecutor(int(os.environ.get("NPROC", "48"))) as ex: V = list(ex.map(mosaic, S, chunksize=1))
    keys = list(dict.fromkeys(k for v in V for k in v))
    with open(f"{OUT}/mosaic_sheets.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(V)
    rep = dict(reader=READER, func=FUNC, selection=SEL, overlays=len(S), member_downloads=len(jobs), reuse_side_maps=sum(bool(v["reuse_side_maps"]) for v in V),
               seconds_download_mosaic=round(time.time() - T0))
    json.dump(rep, open(f"{OUT}/r7_report.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(rep, ensure_ascii=False), flush=True)
