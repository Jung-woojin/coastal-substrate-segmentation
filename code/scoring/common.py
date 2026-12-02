# -*- coding: utf-8 -*-
"""Shared settings of the scoring code (DATASET_ROOT, CACHE_ROOT, DERIVED_DIR, SCORING_OUT and CLASS_WEIGHTS; see code/README.md)."""
import os, csv, json, glob
import numpy as np

DS = os.environ["DATASET_ROOT"].rstrip("/")
CACHE_ROOT = os.environ.get("CACHE_ROOT", os.path.join(os.path.dirname(DS), "cache")).rstrip("/")
DIST_DIR = os.environ.get("DIST_DIR", f"{CACHE_ROOT}/dist_to_water").rstrip("/")
DER = os.environ.get("DERIVED_DIR", f"{CACHE_ROOT}/derived").rstrip("/")
OUT_ROOT = os.environ.get("SCORING_OUT", f"{CACHE_ROOT}/scoring_out").rstrip("/")
CTX_CACHE = os.environ.get("SCORING_CTX", f"{CACHE_ROOT}/scoring/tilectx.npz")
CW = os.environ.get("CLASS_WEIGHTS", "W0"); assert CW in ("W0", "W1", "W2"), CW
S10 = list(range(9101, 9111))
FOLDS4 = ["L_F1_west_taean", "L_F2_south_west", "L_F3_south_east", "L_F4_east"]
PUB4 = {"L_F1_west_taean": "West (Taean)", "L_F2_south_west": "South-West", "L_F3_south_east": "South-East", "L_F4_east": "East"}
RF4 = ["rf_pixel", "rf_tuned", "rf_context", "rf_substrate_only"]
NM = ["background", "sand", "gravel", "mud", "rock"]; SUB = NM[1:]
CODES = [5, 6, 7, 8, 9, 10, 11, 254]                          # raw legend codes of target-background pixels (map category of commission errors)
CODE_NAME = {5: "river", 6: "road", 7: "ttp", 8: "soil", 9: "building", 10: "farmland", 11: "forest", 254: "W (NDWI water)"}
DBN = ["W", "1-2", "3-5", "6-10", "11-64", ">64"]              # distance-to-water strata (pixels); W = NDWI >= 0 on the image
CLASS_MAP = {1: 1, 2: 2, 3: 3, 4: 4, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0, 11: 0, 254: 0, 255: -1}   # as dataset.CLASS_MAP of the trainer (-1 = ignore)


def manifest_tiles():
    m = json.load(open(f"{DS}/manifest.json"))
    return sorted(f["path"][len("labels_raw/"):-len("_gt_watermasked.tif")] for f in m["files"] if f["path"].startswith("labels_raw/"))


def split_path(name):
    """split file by name (file name without .json) anywhere under DATASET_ROOT/splits."""
    hits = [p for p in glob.glob(f"{DS}/splits/**/{name}.json", recursive=True)]
    if len(hits) != 1: raise FileNotFoundError(f"split {name}: {len(hits)} files under {DS}/splits")
    return hits[0]


def load_split(name):
    return json.load(open(split_path(name)))


def label_target(raw):
    """raw legend codes -> 0 background, 1-4 substrate, -1 ignore."""
    g = np.zeros(raw.shape, np.int8)
    for k, v in CLASS_MAP.items(): g[raw == k] = v
    unk = ~np.isin(raw, list(CLASS_MAP)); assert not unk.any(), np.unique(raw[unk])
    return g


def load_dist(t):
    with np.load(f"{DIST_DIR}/{t}.npz") as z: return {k: z[k] for k in z.files}


def build_ctx():
    """Tile context of every tile (target, raw codes, distance strata), cached in CTX_CACHE and recomputed when its tile list differs from the manifest."""
    tiles = manifest_tiles()
    if os.path.exists(CTX_CACHE):
        z = np.load(CTX_CACHE)
        if [str(t) for t in z["tiles"]] == tiles: return {k: z[k] for k in z.files}
    import rasterio
    n = len(tiles); G = np.zeros((n, 256, 256), np.int8); RAW = np.zeros((n, 256, 256), np.uint8)
    DB = np.zeros((n, 256, 256), np.int8); SB = np.zeros((n, 256, 256), np.int8)
    for i, t in enumerate(tiles):
        with rasterio.open(f"{DS}/labels_raw/{t}_gt_watermasked.tif") as s: raw = s.read(1)
        z = load_dist(t); d = z["d"]; w = z["water"]
        db = np.full(d.shape, 5, np.int8); db[w] = 0; db[(~w) & (d >= 1) & (d <= 2)] = 1; db[(~w) & (d >= 3) & (d <= 5)] = 2; db[(~w) & (d >= 6) & (d <= 10)] = 3; db[(~w) & (d >= 11) & (d <= 64)] = 4
        sb = np.full(d.shape, -1, np.int8); sb[d == 1] = 0; sb[d == 2] = 1; sb[(d >= 3) & (d <= 5)] = 2; sb[(d >= 6) & (d <= 10)] = 3; sb[(d >= 11) & (d <= 64)] = 4; sb[d == 255] = 5
        G[i] = label_target(raw); RAW[i] = raw; DB[i] = db; SB[i] = sb
    os.makedirs(os.path.dirname(CTX_CACHE), exist_ok=True); tmp = CTX_CACHE + ".tmp.npz"
    np.savez(tmp, tiles=np.array(tiles), G=G, RAW=RAW, DB=DB, SB=SB); os.replace(tmp, CTX_CACHE)
    return dict(tiles=np.array(tiles), G=G, RAW=RAW, DB=DB, SB=SB)


def wcsv(path, rows):
    if not rows: return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
