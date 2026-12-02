"""Asset URLs of the nine bands, SCL and TCI of the granules of every prefiltered candidate."""
import csv, json, sys
import build_paths as BP
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, f"{BP.CODE}"); sys.dont_write_bytecode = True
import common_mosaic as C
ids = sorted({m for r in csv.DictReader(open(f"{C.WBASE}/candidates_base.csv", encoding="utf-8")) if r["prefilter_50"] == "True" for m in r["members"].split(";")})
def one(ch):
    j = C.CBASE._post(C.CBASE.STAC_URL, {"collections": [C.CBASE.COLL], "ids": ch, "limit": 100}); out = {}
    for f in j["features"]:
        a = f["assets"]; g = lambda k: (a[k]["href"] if k in a and a[k]["href"].startswith("https://") else None)
        out[f["id"]] = {**{b: g(b) for b in C.BANDS9}, "scl": g("scl"), "visual": g("visual"), "product_uri": f["properties"].get("s2:product_uri"), "datetime": f["properties"]["datetime"][:19]}
    return out
with ThreadPoolExecutor(16) as ex: R = list(ex.map(one, [ids[i:i + 100] for i in range(0, len(ids), 100)]))
A = {k: v for d in R for k, v in d.items()}
json.dump(A, open(f"{C.WB9}/item_assets9.json", "w"))
print(dict(items=len(ids), found=len(A), missing_any_band=sum(1 for v in A.values() if not all(v[b] for b in C.BANDS9))))
