"""Scene selection per sheet and common dates for neighbouring sheets of the same sheet set (rules in the Construction section of README.md)."""
import csv, json, os, sys, collections, statistics
import build_paths as BP
os.environ.setdefault("SELECTION_DIR", f"{BP.PASS1_ROOT}/selection"); sys.path.insert(0, BP.CODE); sys.dont_write_bytecode = True
import numpy as np
import r_common as R
S5 = f"{BP.PASS1_ROOT}"; G5 = f"{BP.BUILD_ROOT}"
GATE, TIDE, JOINT = os.environ.get("GATE", "ocm_scl"), os.environ.get("TIDE", "mixed"), os.environ.get("JOINT", "1") == "1"
assert GATE == "ocm_scl", GATE
OUT = os.environ["OUT"]; os.makedirs(OUT, exist_ok=True); TOL = 0.05
SEL5 = list(csv.DictReader(open(f"{S5}/selection/final/selection_final_candidate.csv", encoding="utf-8"))); SELI = {r["original_overlay_id"]: r for r in SEL5}
KEEP = {r["overlay_id"] for r in csv.DictReader(open(f"{BP.CODE}/inputs/sheets_final.csv", encoding="utf-8-sig"))}
OVS = [o for o in SELI if SELI[o]["overlay_id"] in KEEP]
CORR_IDS = {o["oid"] for o in R.corrected()}
if GATE == "ocm_scl":
    GT = {(r["overlay_id"], r["cand_id"]): dict(bbox=float(r["bbox_bad_ocm"]), sub=float(r["sub_bad_ocm"]), scl=float(r["scl10_bbox_pct"]), unit=r["unit"]) for r in csv.DictReader(open(os.environ["GATE_CSV"])) if not r["error"]}
LV = {}
for r in csv.DictReader(open(f"{G5}/tide_levels/candidate_levels_mixed.csv")):
    LV[(r["overlay_id"], r["cand_id"])] = (float(r["r_mixed"] if TIDE == "mixed" else r["r4"]), float(r["abs_h_mixed"] if TIDE == "mixed" else r["abs_h4"]), r["method"] if TIDE == "mixed" else "4", r["station_code"])
CAND = collections.defaultdict(list)
for path, keep in ((f"{R.WBASE}/candidates_base.csv", set(OVS) - CORR_IDS), (f"{R.RS}/candidates.csv", CORR_IDS & set(OVS))):
    for r in csv.DictReader(open(path, encoding="utf-8")):
        o = r["overlay_id"]
        if o not in keep or r["date"] in R.BLACKLIST: continue
        g = GT.get((o, r["cand_id"])); tidal = SELI[o]["notide"] == "False"; lv = LV.get((SELI[o]["overlay_id"], r["cand_id"]))
        if tidal and lv is not None: assert lv[3] == SELI[o]["station"], (o, lv[3], SELI[o]["station"])
        CAND[o].append(dict(cand_id=r["cand_id"], date=r["date"], dt=r["datetime_utc"], members=r["members"], gc=float(r["granule_cloud_wmean"]), pre=r["prefilter_50"] == "True", gap=int(r["year_gap"]),
                            st=g, r=(lv[0] if (tidal and lv) else None), h=(lv[1] if (tidal and lv) else None), method=(lv[2] if (tidal and lv) else "")))
def ok(c): return c["st"] is not None and c["st"]["bbox"] <= 2.0 and c["st"]["sub"] <= 0.5 and (GATE != "ocm_scl" or c["st"]["scl"] <= 20.0)
def key(c, tidal): return (c["r"], c["gc"], c["members"]) if tidal else (c["st"]["sub"], c["st"]["bbox"], c["gc"], c["members"])
missing_r = []
def select(o):
    L = CAND[o]; tidal = SELI[o]["notide"] == "False"
    for stage, need_pre in (("A", True), ("B", False)):
        for k in (0, 1, 2, 3):
            pool = [c for c in L if c["gap"] <= k and (c["pre"] or not need_pre)]; P = [c for c in pool if ok(c)]
            if P:
                if tidal and any(c["r"] is None for c in P): missing_r.append(o)
                return dict(c=min(P, key=lambda c: key(c, tidal)), stage=stage, k=k, n_pool=len(pool), n_eval=sum(c["st"] is not None for c in pool), n_pass=len(P), P=P)
    pool = [c for c in L if c["st"] is not None]
    if pool: return dict(c=min(pool, key=lambda c: (c["st"]["sub"], c["gc"], c["members"])), stage="C", k=3, n_pool=len(L), n_eval=len(pool), n_pass=0, P=[])
    return dict(c=None, stage="none", k=None, n_pool=len(L), n_eval=0, n_pass=0, P=[])
SS = {o: select(o) for o in OVS}; how = {o: "per_sheet" for o in OVS}; comp_rows = []
if JOINT:
    P = np.load(f"{S5}/images_final/provenance_final.npz"); OVO = [str(x) for x in P["overlays_original"]]; SRC = P["src"]; YEAR = {o: int(SELI[o]["survey_year"]) for o in OVS}
    par = {o: o for o in OVS}
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for ti in range(SRC.shape[0]):
        s = SRC[ti]; ov = [OVO[i] for i in np.unique(s[s >= 0]) if OVO[i] in par]
        for y in {YEAR[o] for o in ov}:
            g = [o for o in ov if YEAR[o] == y]
            for o in g[1:]: par[f(o)] = f(g[0])
    COMP = collections.defaultdict(list)
    for o in OVS: COMP[f(o)].append(o)
    for M in COMP.values():
        M = [o for o in M if SS[o]["P"]]
        if len(M) < 2: continue
        tid = [o for o in M if SELI[o]["notide"] == "False"]; kind = "tidal" if len(tid) == len(M) else "notide" if not tid else "mixed"; assert kind != "mixed", M
        best = {o: {} for o in M}
        for o in M:
            for c in SS[o]["P"]:
                k_ = key(c, kind == "tidal")
                if c["date"] not in best[o] or k_ < best[o][c["date"]][0]: best[o][c["date"]] = (k_, c)
        common = set.intersection(*(set(best[o]) for o in M)); chosen = ""; okd = []
        if kind == "tidal":
            lo = {o: min(c["r"] for c in SS[o]["P"]) for o in M}
            okd = [d for d in common if all(best[o][d][1]["r"] <= lo[o] + TOL + 1e-12 for o in M)]
            if okd: chosen = min(okd, key=lambda d: (statistics.fmean(best[o][d][1]["r"] for o in M), d))
        elif common:
            okd = sorted(common); chosen = min(okd, key=lambda d: (sum(best[o][d][1]["st"]["sub"] for o in M), sum(best[o][d][1]["st"]["bbox"] for o in M), sum(best[o][d][1]["gc"] for o in M), d))
        if chosen:
            for o in M:
                if best[o][chosen][1]["cand_id"] != SS[o]["c"]["cand_id"]: how[o] = "joint"
                SS[o]["c"] = best[o][chosen][1]
        comp_rows.append(dict(kind=kind, year=YEAR[M[0]], n=len(M), regions=";".join(sorted({SELI[o]["region_internal"] for o in M})), n_common=len(common), n_ok=len(okd), chosen=chosen,
                              sheets=";".join(sorted(SELI[o]["overlay_id"] for o in M))))
rows = []
for o in OVS:
    s = SS[o]; c = s["c"]; x = dict(SELI[o]); y = int(x["survey_year"]); tidal = x["notide"] == "False"
    x.update(cand_id=c["cand_id"], members=c["members"], datetime_utc=c["dt"], datetime_kst=R.kst(c["dt"]), year_gap=c["gap"], level_ratio=(c["r"] if tidal else ""), abs_h=(c["h"] if tidal else ""),
             granule_cloud_wmean=c["gc"], bbox_bad_t3=c["st"]["bbox"], sub_bad_t3=c["st"]["sub"], stage=s["stage"], window_k=s["k"], window=f"{y - s['k']}-{y + s['k']}",
             n_candidates_window=s["n_pool"], n_evaluated_window=s["n_eval"], n_pass_window=s["n_pass"], how_final=how[o], tide_method_final=c["method"],
             ocm_unit=c["st"]["unit"])
    rows.append(x)
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(f"{OUT}/selection_final_candidate.csv", "w", newline="", encoding="utf-8") as fh: w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
if comp_rows:
    with open(f"{OUT}/g3_components.csv", "w", newline="", encoding="utf-8") as fh: w = csv.DictWriter(fh, list(comp_rows[0])); w.writeheader(); w.writerows(comp_rows)
rep = dict(GATE=GATE, TIDE=TIDE, JOINT=JOINT, sheets=len(rows), by_how=dict(collections.Counter(how[o] for o in OVS)),
           stage=dict(collections.Counter(s["stage"] for s in SS.values())), window_k=dict(collections.Counter(str(s["k"]) for s in SS.values())), missing_r=len(set(missing_r)),
           components=dict(collections.Counter(f"{c['kind']}:{'common_date' if c['chosen'] else 'none'}" for c in comp_rows)))
json.dump(rep, open(f"{OUT}/g3_report.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(rep, ensure_ascii=False))
