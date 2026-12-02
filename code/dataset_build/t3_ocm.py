"""Cloud and shadow screening of every prefiltered candidate with OmniCloudMask on the sheet window (environment in env/pip_freeze_ocm.txt)."""
import os
import build_paths as BP
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR"); os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif"); os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("GDAL_HTTP_MULTIPLEX", "YES"); os.environ.setdefault("VSI_CACHE", "TRUE"); os.environ.setdefault("GDAL_CACHEMAX", "192"); os.environ.setdefault("VSI_CACHE_SIZE", "10000000"); os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5"); os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
import csv, json, sys, time, collections
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from scipy.ndimage import binary_dilation
from concurrent.futures import ProcessPoolExecutor
V2 = f"{BP.BUILD_ROOT}"; WORK = f"{V2}/work"; OD = f"{WORK}/ocm"; SD = f"{WORK}/ocm_stats"; os.makedirs(OD, exist_ok=True); os.makedirs(SD, exist_ok=True)
_z = np.load(f"{WORK}/overlay_windows.npz", allow_pickle=True)
OIDS = _z["overlay_ids"].tolist(); OIX = {o: i for i, o in enumerate(OIDS)}
BOUNDS = np.asarray(_z["bounds"], np.float64); SHAPE = np.asarray(_z["shape"]).astype(np.int64)
def _pack(objarr):
    parts = []
    for i, m in enumerate(objarr):
        m = np.asarray(m, bool); assert m.shape == tuple(SHAPE[i]); parts.append(np.packbits(m.ravel()))
    return np.concatenate(parts), np.cumsum([0] + [len(p) for p in parts])
INB, INB_OFF = _pack(_z["inbbox"]); SUB, SUB_OFF = _pack(_z["sub"]); _z.close(); del _z
def mask(buf, off, i):
    H, W = SHAPE[i]; return np.unpackbits(buf[off[i]:off[i + 1]], count=int(H * W)).reshape(int(H), int(W)).astype(bool)
ASSET = json.load(open(f"{WORK}/item_assets.json"))
BANDS = ("B04", "B03", "B8A")
ST = np.ones((3, 3), bool)
def stats(cls, valid, inb, sub):
    out = {}
    v_b = valid & inb; nb = int(v_b.sum()); v_s = valid & sub & inb; ns = int(v_s.sum())
    out.update(valid_bbox_pct=round(100 * nb / max(1, int(inb.sum())), 3), n_sub_px=ns,
               thick_pct=round(100 * int(((cls == 1) & v_b).sum()) / max(1, nb), 4), thin_pct=round(100 * int(((cls == 2) & v_b).sum()) / max(1, nb), 4), shadow_pct=round(100 * int(((cls == 3) & v_b).sum()) / max(1, nb), 4))
    for thin in (True, False):
        base = (cls == 1) | (cls == 3) | ((cls == 2) if thin else False)
        for dil in (0, 3, 6):
            bad = binary_dilation(base, structure=ST, iterations=dil) if dil else base
            tag = f"{'t' if thin else 'nt'}{dil}"
            out[f"bbox_bad_{tag}"] = round(100 * int((bad & v_b).sum()) / max(1, nb), 4); out[f"sub_bad_{tag}"] = round(100 * int((bad & v_s).sum()) / ns, 4) if ns else 0.0
    return out
def unit(arg):
    key, members, ovm = arg; ovs = sorted(ovm)
    out_csv = f"{SD}/{key}.csv"
    if os.path.exists(out_csv): return key, len(ovs), "cached"
    import torch, warnings, threading, queue; torch.set_num_threads(1); warnings.filterwarnings("ignore", message="Patch size too large")
    from omnicloudmask import predict_from_array
    t0 = time.time(); rows = []; masks = {}; bad = {}; handles = []
    Q = [queue.Queue() for _ in BANDS]
    def band_worker(k, b):
        ds = {}; handles.append(ds)
        def get(it):
            if it in ds: return ds[it]
            h = (ASSET.get(it) or {}).get(b)
            if not h: bad[it] = "asset: no https COG"; ds[it] = None; return None
            for a in range(4):
                try: ds[it] = rasterio.open(f"/vsicurl/{h}"); return ds[it]
                except Exception as e:
                    if a == 3: bad[it] = f"open: {type(e).__name__}: {str(e)[:120]}"; ds[it] = None; return None
                    time.sleep(3 * (a + 1))
        for oid in ovs:
            i = OIX[oid]; x0, y0, x1, y1 = BOUNDS[i]; H, W = int(SHAPE[i][0]), int(SHAPE[i][1]); out = []
            try:
                for it in ovm[oid]:
                    s = get(it)
                    if s is None: out.append(None); continue
                    tmp = np.zeros((H, W), np.uint16)
                    w = from_bounds(x0, y0, x1, y1, transform=s.transform); sc = W / w.width
                    c0w, r0w = max(0.0, w.col_off), max(0.0, w.row_off); c1w, r1w = min(float(s.width), w.col_off + w.width), min(float(s.height), w.row_off + w.height)
                    if c1w > c0w and r1w > r0w:
                        tc0 = int(round((c0w - w.col_off) * sc)); tc1 = int(round((c1w - w.col_off) * sc)); tr0 = int(round((r0w - w.row_off) * sc)); tr1 = int(round((r1w - w.row_off) * sc))
                        if tc1 > tc0 and tr1 > tr0:
                            tmp[tr0:tr1, tc0:tc1] = s.read(1, window=rasterio.windows.Window(c0w, r0w, c1w - c0w, r1w - r0w), out_shape=(tr1 - tr0, tc1 - tc0),
                                                           resampling=(Resampling.bilinear if b == "B8A" else Resampling.nearest))
                    out.append(tmp)
                Q[k].put(("ok", out))
            except Exception as e:
                Q[k].put(("err", f"read: {type(e).__name__}: {str(e)[:160]}"))
    TH = [threading.Thread(target=band_worker, args=(k, b), daemon=True) for k, b in enumerate(BANDS)]
    for th in TH: th.start()
    try:
        for oid in ovs:
            i = OIX[oid]; H, W = int(SHAPE[i][0]), int(SHAPE[i][1]); got = [q.get() for q in Q]
            errs = [g[1] for g in got if g[0] == "err"]
            if errs: rows.append(dict(overlay_id=oid, unit=key, error=errs[0])); continue
            failed = sorted({it for k in range(3) for it, x in zip(ovm[oid], got[k][1]) if x is None})
            if failed: rows.append(dict(overlay_id=oid, unit=key, members_failed=";".join(failed), error=bad.get(failed[0], "open"))); continue
            arr = np.zeros((3, H, W), np.uint16); filled = np.zeros((H, W), bool)
            for j, it in enumerate(ovm[oid]):
                tmp = np.stack([got[k][1][j] for k in range(3)]); m = np.any(tmp != 0, axis=0) & ~filled
                arr[:, m] = tmp[:, m]; filled |= m
            if filled.sum() == 0:
                rows.append(dict(overlay_id=oid, unit=key, error="no valid pixels")); continue
            try:
                cls = predict_from_array(arr.astype(np.float32), inference_device="cpu", batch_size=1)[0]
            except Exception as e:
                rows.append(dict(overlay_id=oid, unit=key, error=f"predict: {type(e).__name__}: {str(e)[:160]}")); continue
            masks[oid] = cls.astype(np.uint8)
            rows.append(dict(overlay_id=oid, unit=key, members_failed="", error="", **stats(cls, filled, mask(INB, INB_OFF, i), mask(SUB, SUB_OFF, i))))
    except Exception as e:
        rows.append(dict(overlay_id="", unit=key, error=f"unit: {type(e).__name__}: {str(e)[:200]}"))
    finally:
        for th in TH: th.join()
        for ds in handles:
            for s in ds.values():
                try: s.close() if s is not None else None
                except Exception: pass
    np.savez_compressed(f"{OD}/{key}.npz", **{f"o{OIX[o]}": m for o, m in masks.items()})
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = out_csv + f".{os.getpid()}.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    os.replace(tmp, out_csv)
    return key, len(ovs), round(time.time() - t0, 1)
RETRY = ("open:", "read:", "predict:", "unit:")
def fetch_assets(ids):
    import urllib.request
    def post(body):
        req = urllib.request.Request("https://earth-search.aws.element84.com/v1/search", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        for a in range(8):
            try:
                with urllib.request.urlopen(req, timeout=120) as r: return json.load(r)
            except Exception:
                if a == 7: raise
                time.sleep(min(60, 3 * 2 ** a))
    out = {}
    for i in range(0, len(ids), 100):
        for f in post({"collections": ["sentinel-2-l2a"], "ids": ids[i:i + 100], "limit": 100})["features"]:
            a = f["assets"]; g = lambda k: (a[k]["href"] if k in a and a[k]["href"].startswith("https://") else None)
            out[f["id"]] = dict(B04=g("red"), B03=g("green"), B8A=g("nir08"), B08=g("nir"), SCL=g("scl"), TCI=g("visual"), product_uri=f["properties"].get("s2:product_uri"),
                                sun_azimuth=f["properties"].get("view:sun_azimuth"), sun_elevation=f["properties"].get("view:sun_elevation"))
    return out
if __name__ == "__main__":
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else 0; nproc = int(os.environ.get("NPROC", "170")); CH = int(os.environ.get("CHUNK", "60"))
    MODE = os.environ.get("MODE", "main"); EX = set()
    if MODE == "extra": EX = {r["overlay_id"] for r in csv.DictReader(open(f"{WORK}/needs_relaxed_prefilter.csv", encoding="utf-8"))}
    U = collections.defaultdict(dict); GAP = {}
    for r in csv.DictReader(open(f"{WORK}/candidates_base.csv", encoding="utf-8")):
        if MODE == "main" and r["prefilter_50"] != "True": continue
        if MODE == "extra" and not (r["prefilter_50"] != "True" and r["overlay_id"] in EX): continue
        U[r["cand_id"]][r["overlay_id"]] = r["members"].split(";"); GAP[(r["overlay_id"], r["cand_id"])] = int(r["year_gap"])
    if MODE == "extra":
        miss = sorted({m for ov in U.values() for v in ov.values() for m in v} - set(ASSET))
        if miss: ASSET.update(fetch_assets(miss)); json.dump(ASSET, open(f"{WORK}/item_assets.json", "w"))
        print("extra overlays", len(EX), "new assets", len(miss), flush=True)
    jobs = []; TAG = "p" if MODE == "main" else "x"
    for k, ov in U.items():
        ovs = sorted(ov)
        for p in range(0, len(ovs), CH):
            sub = {o: ov[o] for o in ovs[p:p + CH]}
            jobs.append((f"{k}__{TAG}{p // CH:02d}", sorted({m for v in sub.values() for m in v}), sub))
    jobs.sort(key=lambda j: (min(GAP[(o, j[0].rsplit('__', 1)[0])] for o in j[2]), -len(j[2])))
    dfile = os.environ.get("DEFER_FILE", "")
    if dfile:
        dk = set(open(dfile).read().split()); late = [j for j in jobs if j[0] in dk and not os.path.exists(f"{SD}/{j[0]}.csv")]; ls = {j[0] for j in late}
        jobs = [j for j in jobs if j[0] not in ls] + late; print("deferred", len(late), flush=True)
    if lim: jobs = jobs[:lim]
    alljobs = list(jobs); T0 = time.time()
    print("mosaics", len(U), "jobs", len(jobs), "pairs", sum(len(j[2]) for j in jobs), "nproc", nproc, "chunk", CH, flush=True)
    for rnd in (1, 2):
        done = 0
        with ProcessPoolExecutor(nproc) as ex:
            for key, n, t in ex.map(unit, jobs, chunksize=1):
                done += 1
                if done % 50 == 0 or lim: print(f"r{rnd} {done}/{len(jobs)} {key} n={n} t={t} elapsed={time.time() - T0:.0f}s", flush=True)
        retry = []
        for j in jobs:
            p = f"{SD}/{j[0]}.csv"; rows = list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else []
            if not rows or any((r.get("error") or "").startswith(RETRY) for r in rows): retry.append(j)
        print(f"round {rnd} done, jobs with transient errors {len(retry)}", flush=True)
        if not retry or rnd == 2: break
        for j in retry:
            for p in (f"{SD}/{j[0]}.csv", f"{OD}/{j[0]}.npz"):
                if os.path.exists(p): os.remove(p)
        jobs = retry
    E = collections.Counter(); n_ok = 0
    for j in alljobs:
        p = f"{SD}/{j[0]}.csv"
        for r in (csv.DictReader(open(p, encoding="utf-8")) if os.path.exists(p) else []):
            e = r.get("error") or ""
            if e: E[e.split(":")[0] if ":" in e else e] += 1
            else: n_ok += 1
    json.dump(dict(jobs=len(alljobs), pairs=sum(len(j[2]) for j in alljobs), ok=n_ok, errors=dict(E), seconds=round(time.time() - T0), nproc=nproc, chunk=CH, device="cpu"),
              open(f"{WORK}/ocm_done_{MODE}.json", "w"), indent=1)
    print("t3 done", dict(ok=n_ok, errors=dict(E)), flush=True)
