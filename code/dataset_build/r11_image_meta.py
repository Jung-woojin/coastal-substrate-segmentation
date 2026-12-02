"""Image-side metadata: SCL and OCM side maps of every sheet mosaic and the cloud columns of every tile."""
import csv, json, os, shutil, sys, time
import build_paths as BP
sys.path.insert(0, f"{BP.CODE}"); sys.dont_write_bytecode = True
import numpy as np, rasterio
from affine import Affine
from rasterio.warp import transform_bounds, reproject, Resampling
from rasterio.windows import from_bounds
from scipy.ndimage import binary_dilation
from multiprocessing import Pool
import r_common as R
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR"); os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
for k, v in (("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif"), ("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES"), ("GDAL_HTTP_MULTIPLEX", "YES"), ("VSI_CACHE", "TRUE"), ("GDAL_HTTP_MAX_RETRY", "5"), ("GDAL_HTTP_RETRY_DELAY", "2")): os.environ.setdefault(k, v)
FR = f"{R.RS}/mosaics_final"; MF = f"{BP.BUILD_ROOT}/metadata_final"; IMGF = f"{BP.BUILD_ROOT}/images_final"
WINTER_SAT = f"{R.WINTER}/sat"; ST3 = np.ones((3, 3), bool); TCRS = "EPSG:32652"
ASSET = json.load(open(f"{R.WBASE}/item_assets.json")); ASSET.update({k: v for k, v in json.load(open(f"{R.RS}/item_assets.json")).items() if k not in ASSET})


def scl_member(item_id, bbox, ref_path):
    with rasterio.open(ref_path) as r: H, W = r.height, r.width
    href = ASSET[item_id]["SCL"]
    for a in range(4):
        try:
            with rasterio.open("/vsicurl/" + href) as s:
                b = transform_bounds("EPSG:4326", s.crs, *bbox, densify_pts=21); w = from_bounds(*b, transform=s.transform)
                win = rasterio.windows.Window(col_off=np.floor(w.col_off), row_off=np.floor(w.row_off), width=np.ceil(w.width), height=np.ceil(w.height))
                return s.read(1, window=win, boundless=True, fill_value=0, out_shape=(H, W), resampling=Resampling.nearest)
        except Exception:
            if a == 3: raise
            time.sleep(3 * (a + 1))


def side(r):
    o = r["original_overlay_id"]; j = json.load(open(f"{FR}/sat_gidx/{o}.json")); members = j["members"]; bbox = j["bbox"]
    if r["_reuse"]:
        shutil.copyfile(f"{WINTER_SAT}_scl/{o}.tif", f"{FR}/sat_scl/{o}.tif"); shutil.copyfile(f"{WINTER_SAT}_ocm/{o}.tif", f"{FR}/sat_ocm/{o}.tif"); return o, "copied_intermediate"
    with rasterio.open(f"{FR}/sat_gidx/{o}.tif") as s: gidx = s.read(1); prof = s.profile
    scl = np.zeros(gidx.shape, np.uint8)
    for k, it in enumerate(members):
        a = scl_member(it, bbox, f"{FR}/sat/{o}.tif"); scl[gidx == k] = a[gidx == k]
    sp = dict(prof); sp.update(count=1, dtype="uint8", nodata=0)
    with rasterio.open(f"{FR}/sat_scl/{o}.tif", "w", **sp) as d: d.write(scl, 1)
    unit = r["ocm_unit"]
    if r["bbox_corrected"] == "True":
        z = np.load(f"{R.RS}/overlay_windows.npz", allow_pickle=True); ids = z["overlay_ids"].tolist(); i = ids.index(o); x0, y0, x1, y1 = z["bounds"][i]; H, W = z["shape"][i]
        cls = np.load(f"{R.RS}/ocm/{unit}.npz")[f"o{i}_cls"]
    else:
        z = np.load(f"{R.WBASE}/overlay_windows.npz", allow_pickle=True); ids = z["overlay_ids"].tolist(); i = ids.index(o); x0, y0, x1, y1 = z["bounds"][i]; H, W = z["shape"][i]
        cls = np.load(f"{R.WBASE}/ocm/{unit}.npz")[f"o{i}"]
    assert cls.shape == (H, W), (o, cls.shape, H, W)
    badm = binary_dilation((cls == 1) | (cls == 2) | (cls == 3), structure=ST3, iterations=3).astype(np.uint8)
    op = dict(driver="GTiff", height=int(H), width=int(W), count=2, dtype="uint8", crs="EPSG:32652", transform=Affine(10, 0, float(x0), 0, -10, float(y1)), nodata=255, compress="deflate", tiled=True)
    with rasterio.open(f"{FR}/sat_ocm/{o}.tif", "w", **op) as d: d.write(cls.astype(np.uint8), 1); d.write(badm, 2)
    return o, "computed"


def _rp(path, band, tr, nd, dtype):
    out = np.zeros((256, 256), dtype) if nd == 0 else np.full((256, 256), nd, dtype)
    with rasterio.open(path) as s:
        reproject(source=rasterio.band(s, band), destination=out, src_transform=s.transform, src_crs=s.crs, src_nodata=nd, dst_transform=tr, dst_crs=TCRS, dst_nodata=nd, resampling=Resampling.nearest)
    return out


CTX = {}
def tile_stats(a):
    t, k = a; tr = CTX["tr"][t]; src = CTX["src"][k]; ovs = CTX["ovs"]; sd = CTX["sidedir"]
    with rasterio.open(f"{CTX['img']}/{t}_sat.tif") as s: v = np.any(s.read() != 0, axis=0)
    scl = np.zeros((256, 256), np.uint8); cls = np.full((256, 256), 255, np.uint8); badm = np.zeros((256, 256), np.uint8)
    for i in np.unique(src[src >= 0]):
        m = src == i; o = ovs[int(i)]
        scl[m] = _rp(f"{sd}_scl/{o}.tif", 1, tr, 0, np.uint8)[m]; cls[m] = _rp(f"{sd}_ocm/{o}.tif", 1, tr, 255, np.uint8)[m]; badm[m] = _rp(f"{sd}_ocm/{o}.tif", 2, tr, 255, np.uint8)[m]
    nv = max(1, int(v.sum())); bad = badm == 1; pc = lambda m: round(100.0 * float((m & v).sum()) / nv, 3)
    return dict(tile_id=t, ocm_bad_pct=pc(bad), ocm_thick_pct=pc(cls == 1), ocm_thin_pct=pc(cls == 2), ocm_shadow_pct=pc(cls == 3), scl_cloud_pct=pc(np.isin(scl, [8, 9, 10])),
                scl_cld_med=pc(scl == 8), scl_cld_high=pc(scl == 9), scl_cirrus=pc(scl == 10), n_valid_px=int(v.sum()))


if __name__ == "__main__":
    os.makedirs(MF, exist_ok=True); T0 = time.time()
    for d in ("sat_scl", "sat_ocm"): os.makedirs(f"{FR}/{d}", exist_ok=True)
    SEL = list(csv.DictReader(open(f"{R.RS}/final/selection_final_candidate.csv", encoding="utf-8")))
    VER = {v["overlay_id"]: v for v in csv.DictReader(open(f"{FR}/mosaic_sheets.csv", encoding="utf-8"))}
    for r in SEL: r["_reuse"] = VER[r["original_overlay_id"]]["reuse_side_maps"] == "True"
    with Pool(int(os.environ.get("NPROC", "32"))) as p: SD = p.map(side, SEL, chunksize=1)
    Z = np.load(f"{IMGF}/provenance_final.npz"); tiles = Z["tiles"].tolist()
    G = {r["tile_id"]: r for r in csv.DictReader(open(f"{BP.BUILD_ROOT}/grid_final/tiles_final.csv", encoding="utf-8-sig"))}
    CTX.update(tr={t: Affine(10.0, 0.0, float(G[t]["ulx"]), 0.0, -10.0, float(G[t]["uly"])) for t in tiles}, src=Z["src"], ovs=Z["overlays_original"].tolist(), sidedir=f"{FR}/sat", img=IMGF)
    with Pool(48) as p: S = p.map(tile_stats, [(t, k) for k, t in enumerate(tiles)], chunksize=4)
    with open(f"{MF}/tile_image_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(S[0])); w.writeheader(); w.writerows(S)
    rep = dict(mode="final", tiles=len(S), side_maps=dict(copied_intermediate=sum(x[1] == "copied_intermediate" for x in SD), computed=sum(x[1] == "computed" for x in SD)),
               tiles_ocm_bad_gt_0p5=sum(s["ocm_bad_pct"] > 0.5 for s in S), mean_scl_cloud_pct=round(float(np.mean([s["scl_cloud_pct"] for s in S])), 3),
               split_sum_check=sum(abs(s["scl_cld_med"] + s["scl_cld_high"] + s["scl_cirrus"] - s["scl_cloud_pct"]) <= 0.0015 for s in S), seconds=round(time.time() - T0))
    json.dump(rep, open(f"{R.RS}/logs/r11_final.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(rep, ensure_ascii=False))
