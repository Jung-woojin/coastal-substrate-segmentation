"""Shared definitions of the scene selection and mosaicking: folders, corrected bounding boxes, overlay ids, sheet windows, substrate masks and the STAC search."""
import csv, json, os, re, sys
import build_paths as BP
sys.dont_write_bytecode = True
import numpy as np
RS = os.environ.get("SELECTION_DIR", f"{BP.BUILD_ROOT}/selection")
V2C = f"{BP.CODE}"; sys.path.insert(0, V2C)
import common_base as C                                                          # noqa: E402  (_post(), stac_items(), OVM, INTER_TILES)
WBASE = f"{BP.WORK}"; WINTER = f"{BP.INTER_BUILD}"
TPL_META = f"{BP.TEMPLATES}"
OVM_PUB = f"{BP.PIPELINE}/overlays_meta_with_year_bbox.csv"
PREMASK = f"{BP.BUILD_ROOT}/build_run1/premask10"
BLACKLIST = ["20170430", "20170503", "20170622", "20170920", "20171025", "20180329", "20190513", "20190612"]
for d in ("stac", "stac_oldbbox", "ocm", "sat", "sat_gidx", "sat_members", "images", "logs", "metadata_updates"): os.makedirs(f"{RS}/{d}", exist_ok=True)


def name_maps():
    """Public overlay id <-> original id: the two overlay meta tables are row-aligned; all numeric columns must match row by row."""
    A = list(csv.DictReader(open(C.OVM, encoding="utf-8"))); B = list(csv.DictReader(open(OVM_PUB, encoding="utf-8")))
    assert len(A) == len(B)
    p2i = {}
    for a, b in zip(A, B):
        assert all(a[k] == b[k] for k in a if k != "image_file"), (a["image_file"], b["image_file"])
        p2i[os.path.splitext(os.path.basename(b["image_file"]))[0]] = os.path.splitext(os.path.basename(a["image_file"]))[0]
    return p2i, {v: k for k, v in p2i.items()}, {os.path.splitext(os.path.basename(a["image_file"]))[0]: a for a in A}


P2I, I2P, META = name_maps()


def corrected():
    """corrected_bboxes.csv -> list of dict(pub, oid (original id), bbox (corrected), old_bbox (meta bounding box, None if invalid), why)."""
    out = []
    for r in csv.DictReader(open(f"{RS}/corrected_bboxes.csv", encoding="utf-8")):
        pub = r["overlay_id"]; oid = P2I[pub]; m = META[oid]; ob = C.bbox_from_row(m)
        ok = ob[2] > ob[0] and ob[3] > ob[1] and 120 < ob[0] < 135
        out.append(dict(pub=pub, oid=oid, bbox=[float(r[k]) for k in ("lon_min", "lat_min", "lon_max", "lat_max")], old_bbox=(ob if ok else None), year=int(m["year"]), why=r["why"]))
    return out


SINTER = {r["overlay_id"]: r for r in csv.DictReader(open(f"{WINTER}/scene_selection.csv", encoding="utf-8"))}
INTER_T = list(csv.DictReader(open(C.INTER_TILES, encoding="utf-8")))
def window(bbox):
    """Sheet window (as t3a_windows.py): EPSG:32652 envelope of the bounding box + 1 km on each side, snapped to 10 m; in-bounding-box mask (pixel centres inside the unexpanded envelope)."""
    from rasterio.warp import transform_bounds
    lb = transform_bounds("EPSG:4326", "EPSG:32652", *bbox, densify_pts=21)
    x0 = np.floor((lb[0] - 1000) / 10) * 10; y0 = np.floor((lb[1] - 1000) / 10) * 10; x1 = np.ceil((lb[2] + 1000) / 10) * 10; y1 = np.ceil((lb[3] + 1000) / 10) * 10
    W = int(round((x1 - x0) / 10)); H = int(round((y1 - y0) / 10))
    xc = x0 + 5 + 10 * np.arange(W); yc = y1 - 5 - 10 * np.arange(H)
    inb = (yc[:, None] >= lb[1]) & (yc[:, None] <= lb[3]) & (xc[None, :] >= lb[0]) & (xc[None, :] <= lb[2])
    return (x0, y0, x1, y1), (H, W), inb


def sub_mask(bounds, shape, premask_dir=PREMASK):
    """Substrate mask of a window from the labels: premask10/<tile>.npz['raw10'] codes 1-4, pasted at the intermediate tile grid (ulx, uly)."""
    x0, y0, x1, y1 = bounds; H, W = shape; sub = np.zeros((H, W), bool); used = []
    for r in INTER_T:
        t = r["tile_id"]; ux, uy = float(r["ulx"]), float(r["uly"])
        if ux >= x1 or ux + 2560 <= x0 or uy <= y0 or uy - 2560 >= y1: continue
        a = np.load(f"{premask_dir}/{t}.npz")["raw10"]; assert a.shape == (256, 256), (t, a.shape); m = (a >= 1) & (a <= 4); used.append(t)
        c0 = int(round((max(x0, ux) - x0) / 10)); c1 = int(round((min(x1, ux + 2560) - x0) / 10)); r0 = int(round((y1 - min(y1, uy)) / 10)); r1 = int(round((y1 - max(y0, uy - 2560)) / 10))
        tc0 = int(round((max(x0, ux) - ux) / 10)); tr0 = int(round((uy - min(y1, uy)) / 10))
        sub[r0:r1, c0:c1] |= m[tr0:tr0 + (r1 - r0), tc0:tc0 + (c1 - c0)]
    return sub, used


def stac_year(key, bbox, year, outdir):
    """STAC search of one year as common_base.stac_year (same body, fields and paging), cached in selection/<outdir>/<key>__<year>.json."""
    import time
    k = re.sub(r"[^0-9A-Za-z가-힣._-]", "_", key); p = f"{RS}/{outdir}/{k}__{year}.json"
    if os.path.exists(p):
        j = json.load(open(p)); return j["features"], j["pages"]
    body = {"collections": [C.COLL], "bbox": bbox, "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z", "limit": 100,
            "fields": {"include": ["id", "geometry", "properties.datetime", "properties.created", "properties.eo:cloud_cover",
                                   "properties.s2:nodata_pixel_percentage", "properties.s2:processing_baseline", "properties.proj:epsg"]}}
    url = C.STAC_URL; feats = []; pages = 0
    while True:
        j = C._post(url, body); pages += 1; feats += j["features"]
        nxt = [l for l in j.get("links", []) if l.get("rel") == "next"]
        if not nxt: break
        url = nxt[0]["href"]; body = nxt[0].get("body") or body
    tmp = p + f".{os.getpid()}.tmp"; json.dump(dict(oid=key, bbox=bbox, year=year, pages=pages, features=feats, queried=time.strftime("%Y-%m-%d %H:%M:%S %Z")), open(tmp, "w")); os.replace(tmp, p)
    return feats, pages


def kst(t): return str(np.datetime64(t[:19]) + np.timedelta64(9, "h")).replace("T", " ")
