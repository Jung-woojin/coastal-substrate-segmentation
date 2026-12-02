"""Shared helpers of the candidate search: folders, map-sheet attributes, the cached Earth Search STAC search and SCL statistics in a sheet bounding box."""
import csv, json, os, re, sys, time, urllib.request
import build_paths as BP
import numpy as np
V2 = f"{BP.BUILD_ROOT}"; WORK = f"{V2}/work"; DS = f"{V2}/dataset_base"; CODE = BP.CODE
SR = f"{BP.INPUTS}/overlay_tables"
OVM = f"{BP.INPUTS}/overlays_meta_original_ids.csv"
INTER = f"{BP.INTER_GRID}"; INTER_TILES = f"{BP.INTER_GRID}/tiles.csv"
SAT11 = f"{BP.INPUTS}/pipeline_images"; PIPE = f"{BP.PIPELINE}"
AW = f"{BP.CODE}"; CM = f"{BP.INPUTS}/tide"
STAC_URL = "https://earth-search.aws.element84.com/v1/search"; COLL = "sentinel-2-l2a"
for d in (WORK, f"{WORK}/stac", f"{WORK}/scl_check", DS): os.makedirs(d, exist_ok=True)


def bbox_from_row(r):                                   # 03_download_sat.py bbox_from_row
    return [min(float(r["lon_ul"]), float(r["lon_ll"])), min(float(r["lat_ll"]), float(r["lat_lr"])),
            max(float(r["lon_ur"]), float(r["lon_lr"])), max(float(r["lat_ul"]), float(r["lat_ur"]))]


def overlays():
    """All map sheets: id -> dict(bbox or None, year, gate_pass)."""
    OS = {r["overlay_id"]: r for r in csv.DictReader(open(f"{SR}/overlay_scene.csv", encoding="utf-8"))}
    out = {}
    for r in csv.DictReader(open(OVM, encoding="utf-8")):
        oid = os.path.splitext(os.path.basename(r["image_file"]))[0]
        has = all(r[k] != "" for k in ("lat_ul", "lat_ur", "lat_ll", "lat_lr", "lon_ul", "lon_ur", "lon_ll", "lon_lr"))
        o = OS.get(oid, {})
        out[oid] = dict(overlay_id=oid, bbox=(bbox_from_row(r) if has else None), year=int(r["year"]), gate_pass=oid in OS)
    return out


# STAC search
def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    for a in range(8):
        try:
            with urllib.request.urlopen(req, timeout=120) as r: return json.load(r)
        except Exception:
            if a == 7: raise
            time.sleep(min(60, 3 * 2 ** a))


def stac_year(oid, bbox, year):
    """All STAC pages of one year (1 Jan to 31 Dec) for a sheet bounding box; cached in work/stac/<oid>__<year>.json. Returns (features, pages)."""
    key = re.sub(r"[^0-9A-Za-z가-힣._-]", "_", oid); p = f"{WORK}/stac/{key}__{year}.json"
    if os.path.exists(p):
        j = json.load(open(p)); return j["features"], j["pages"]
    body = {"collections": [COLL], "bbox": bbox, "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z", "limit": 100,
            "fields": {"include": ["id", "geometry", "properties.datetime", "properties.created", "properties.eo:cloud_cover",
                                   "properties.s2:nodata_pixel_percentage", "properties.s2:processing_baseline", "properties.proj:epsg"]}}
    url = STAC_URL; feats = []; pages = 0
    while True:
        j = _post(url, body); pages += 1; feats += j["features"]
        nxt = [l for l in j.get("links", []) if l.get("rel") == "next"]
        if not nxt: break
        url = nxt[0]["href"]; body = nxt[0].get("body") or body
    tmp = p + f".{os.getpid()}.tmp"; json.dump(dict(oid=oid, bbox=bbox, year=year, pages=pages, features=feats), open(tmp, "w")); os.replace(tmp, p)
    return feats, pages


def stac_items(ids):
    """Full STAC items (with assets) for a list of item ids."""
    out = {}
    for i in range(0, len(ids), 50):
        j = _post(STAC_URL, {"collections": [COLL], "ids": ids[i:i + 50], "limit": 100})
        for f in j["features"]: out[f["id"]] = f
    return out


sys.path.insert(0, AW)


def scl_href(item_id):
    p = item_id.split("_"); mg = p[1]; d = p[2]
    return f"https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/{mg[:2]}/{mg[2]}/{mg[3:]}/{d[:4]}/{int(d[4:6])}/{item_id}/SCL.tif"


def scl_bbox(item_id, bbox):
    """SCL (20 m) inside a sheet bounding box (lon/lat): valid (!= 0) share, cloud (8, 9, 10) share of the valid pixels, pixels per class."""
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR"); os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
    for a in range(5):
        try:
            with rasterio.open("/vsicurl/" + scl_href(item_id)) as s:
                b = transform_bounds("EPSG:4326", s.crs, *bbox, densify_pts=21); w = from_bounds(*b, transform=s.transform)
                arr = s.read(1, window=w, boundless=True, fill_value=0)
            break
        except Exception as e:
            if a == 4: return dict(ok=False, err=str(e)[:200])
            time.sleep(2 * (a + 1))
    n = arr.size; v = arr != 0; nv = int(v.sum())
    return dict(ok=True, valid_pct=100.0 * nv / n if n else 0.0, cloud_pct=(100.0 * int(np.isin(arr, [8, 9, 10]).sum()) / nv if nv else None),
                counts={int(k): int(c) for k, c in zip(*np.unique(arr, return_counts=True))})
