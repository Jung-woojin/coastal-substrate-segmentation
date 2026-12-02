"""Candidate search: Sentinel-2 L2A STAC pages of every georeferenced map sheet for each year from the survey year - 3 to + 3."""
import json, sys
import build_paths as BP
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, f"{BP.CODE}"); sys.dont_write_bytecode = True
import common_base as C
OV = C.overlays(); G = [o for o in OV.values() if o["gate_pass"] and o["bbox"] and o["bbox"][2] > o["bbox"][0] and o["bbox"][3] > o["bbox"][1]]
jobs = [(o, y) for o in G for y in range(o["year"] - 3, o["year"] + 4)]
def one(j):
    o, y = j; f, p = C.stac_year(o["overlay_id"], o["bbox"], y); return len(f), p
with ThreadPoolExecutor(32) as ex: R = list(ex.map(one, jobs))
rep = dict(overlays=len(G), year_queries=len(jobs), items=sum(n for n, _ in R), pages=sum(p for _, p in R))
json.dump(rep, open(f"{C.WORK}/t1_report.json", "w"), indent=1); print(rep)
