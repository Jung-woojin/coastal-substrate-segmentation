"""Candidate mosaics per map sheet: granules of one datatake within +-3 years of the survey year, with cover and granule cloud."""
import csv, json, re, sys, collections
import build_paths as BP
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from shapely.geometry import shape, box
from shapely.ops import unary_union
sys.path.insert(0, f"{BP.CODE}"); sys.dont_write_bytecode = True
import common_base as C
OV = C.overlays(); G = [o for o in OV.values() if o["gate_pass"] and o["bbox"] and o["bbox"][2] > o["bbox"][0] and o["bbox"][3] > o["bbox"][1]]
def feats(o, y):
    p = f"{C.WORK}/stac/{re.sub(r'[^0-9A-Za-z가-힣._-]', '_', o['overlay_id'])}__{y}.json"
    try: return json.load(open(p))["features"]
    except FileNotFoundError: return []
def one(o):
    B = box(*o["bbox"]); rows = []
    for y in range(o["year"] - 3, o["year"] + 4):
        F = [f for f in feats(o, y) if f["id"].split("_")[1][:2] == "52"]
        grp = collections.defaultdict(list)
        for f in F: grp[(f["id"].split("_")[2], f["id"].split("_")[0])].append(f)
        for (day, sat), fs in grp.items():
            ts = sorted(np.datetime64(f["properties"]["datetime"][:19]) for f in fs)
            clusters = [[fs[0]]] if fs else []
            fs = sorted(fs, key=lambda f: f["properties"]["datetime"])
            clusters = []
            for f in fs:
                t = np.datetime64(f["properties"]["datetime"][:19])
                if clusters and (t - np.datetime64(clusters[-1][0]["properties"]["datetime"][:19])) <= np.timedelta64(10, "m"): clusters[-1].append(f)
                else: clusters.append([f])
            for cl in clusters:
                bym = {}
                for f in cl:
                    mg = f["id"].split("_")[1]
                    if mg not in bym or f["id"] > bym[mg]["id"]: bym[mg] = f
                mem = sorted(bym.values(), key=lambda f: f["id"]); geoms = [shape(f["geometry"]) for f in mem]
                cov = 100 * unary_union(geoms).intersection(B).area / B.area
                if cov < 99.0: continue
                w = np.array([g.intersection(B).area for g in geoms]); cc = np.array([float(f["properties"].get("eo:cloud_cover") if f["properties"].get("eo:cloud_cover") is not None else 100.0) for f in mem])
                cw = float((w * cc).sum() / w.sum()) if w.sum() > 0 else float(cc.mean())
                t0 = min(f["properties"]["datetime"][:19] for f in mem)
                row = dict(overlay_id=o["overlay_id"], survey_year=o["year"], cand_id=f"{day}_{sat}_{t0[11:16].replace(':', '')}", date=day, year=int(day[:4]),
                           year_gap=abs(int(day[:4]) - o["year"]), datetime_utc=t0, members=";".join(f["id"] for f in mem), n_granules=len(mem), cover_pct=round(cov, 3),
                           granule_cloud_wmean=round(cw, 4), granule_cloud_min=float(cc.min()), granule_cloud_max=float(cc.max()), prefilter_50=cw <= 50.0)
                rows.append(row)
    return rows
if __name__ == "__main__":
    with ProcessPoolExecutor(170) as ex: R = list(ex.map(one, G, chunksize=1))
    rows = [r for rr in R for r in rr]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{C.WORK}/candidates_base.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(dict(overlays=len(G), candidates=len(rows), prefilter50=sum(r["prefilter_50"] for r in rows), unique_dates=len({r["date"] for r in rows})))
