"""Asset URLs (https COGs) of the granules of every prefiltered candidate."""
import csv, json, sys
import build_paths as BP
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, f"{BP.CODE}"); sys.dont_write_bytecode = True
import common_base as C
ids = sorted({m for r in csv.DictReader(open(f"{C.WORK}/candidates_base.csv", encoding="utf-8")) if r["prefilter_50"] == "True" for m in r["members"].split(";")})
chunks = [ids[i:i + 100] for i in range(0, len(ids), 100)]
def one(ch):
    j = C._post(C.STAC_URL, {"collections": [C.COLL], "ids": ch, "limit": 100}); out = {}
    for f in j["features"]:
        a = f["assets"]; g = lambda k: (a[k]["href"] if k in a and a[k]["href"].startswith("https://") else None)
        out[f["id"]] = dict(B04=g("red"), B03=g("green"), B8A=g("nir08"), B08=g("nir"), SCL=g("scl"), TCI=g("visual"), product_uri=f["properties"].get("s2:product_uri"),
                            sun_azimuth=f["properties"].get("view:sun_azimuth"), sun_elevation=f["properties"].get("view:sun_elevation"))
    return out
with ThreadPoolExecutor(16) as ex: R = list(ex.map(one, chunks))
A = {k: v for d in R for k, v in d.items()}
json.dump(A, open(f"{C.WORK}/item_assets.json", "w"))
print(dict(items=len(ids), found=len(A), unreadable=sum(1 for v in A.values() if not (v["B04"] and v["B03"] and v["B8A"]))))
