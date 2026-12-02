"""Per-sheet scene table and tile scene table of the dataset metadata."""
import csv, json, os, re, shutil, sys, collections
import build_paths as BP
sys.path.insert(0, f"{BP.CODE}"); sys.dont_write_bytecode = True
import numpy as np
import r_common as R
MF = f"{BP.BUILD_ROOT}/metadata_final"; FR = f"{R.RS}/mosaics_final"; IMGF = f"{BP.BUILD_ROOT}/images_final"
STATION_ASCII = {"DT_0025": "boryeong", "DT_0026": "goheung_balpo", "DT_0016": "yeosu", "DT_0056": "busan_newport",
                 "DT_0005": "busan", "DT_0014": "tongyeong", "DT_0015": "masan", "DT_0019": "gadeokdo", "DT_0049": "gwangyang", "DT_0061": "samcheonpo", "NS_0003": "nokdong",
                 "SO_0326": "mijo_port", "SO_0553": "haeundae", "SO_0568": "baegyado", "SO_0569": "nampo_port", "SO_0570": "gwangam_port", "SO_0574": "baeksajang_port", "SO_0581": "gangyang_port"}
PUBH = next(csv.reader(open(f"{R.TPL_META}/scene_selection.csv", encoding="utf-8")))
IDXR = {r["overlay_id"]: r for r in csv.DictReader(open(f"{BP.SOURCE_MAPS}/index.csv", encoding="utf-8-sig")) if not r["overlay_id"].startswith("2018_geopdf")}
SA = {r["overlay_id"]: r for r in csv.DictReader(open(f"{BP.CODE}/inputs/station_assignment.csv", encoding="utf-8-sig"))}
A = json.load(open(f"{R.WBASE}/item_assets.json")); A.update(json.load(open(f"{R.RS}/item_assets.json")))
CORR_IDS = {o["oid"] for o in R.corrected()}
SEL = list(csv.DictReader(open(f"{R.RS}/final/selection_final_candidate.csv", encoding="utf-8")))
need = {(r["original_overlay_id"], r["cand_id"]) for r in SEL}
CA = {}
for path in (f"{R.WBASE}/candidates_base.csv", f"{R.RS}/candidates.csv"):
    for r in csv.DictReader(open(path, encoding="utf-8")):
        k = (r["overlay_id"], r["cand_id"])
        if k in need and ((r["overlay_id"] in CORR_IDS) == (path.endswith("selection/candidates.csv"))): CA[k] = r
ST = {}
for r in csv.DictReader(open(f"{R.RS}/gate_all/stats_new.csv", encoding="utf-8")):
    ST[(r["overlay_id"], r["unit"])] = r
G2 = {(r["overlay_id"], r["unit"]): r for r in csv.DictReader(open(f"{R.RS}/gate_final/gate_g2.csv", encoding="utf-8")) if not r["error"]}
for k, r in G2.items():
    if k in ST: ST[k] = dict(ST[k], bbox_bad_t3=r["bbox_bad_ocm"], sub_bad_t3=r["sub_bad_ocm"], n_sub_px=r["n_sub_px"], scl10_bbox_pct=r["scl10_bbox_pct"])
PUBH = PUBH + ["scl10_bbox_pct", "tide_method"]
def orbit(it):
    m = re.search(r"_R(\d{3})_", (A.get(it) or {}).get("product_uri") or ""); return m.group(1) if m else "?"
rows = []
for s in SEL:
    o = s["original_overlay_id"]; pub = s["overlay_id"]; c = CA[(o, s["cand_id"])]; st = ST[(o, s["ocm_unit"])]; g = json.load(open(f"{FR}/sat_gidx/{o}.json"))
    assert g["cand_id"] == s["cand_id"] and g["members"] == s["members"].split(";") == c["members"].split(";"), o
    notide = s["notide"] == "True"; sid = None if notide else s["station"]
    if sid: assert sid == SA[pub]["station_code"], pub
    h = float(s["abs_h"]) if s["abs_h"] != "" else None
    out = dict(overlay_id=pub, original_overlay_id=o, gate_pass="True", region=IDXR[pub]["region"], tide_station=(STATION_ASCII[sid] if sid else "none"),
               tide_station_by=("nearest KHOA harmonic-constant station to the sheet centre" if sid else "none (nearest-station spring range < 0.30 m)"), station=(sid or "–"),
               sheet_set_year=s["survey_year"], bbox=s["bbox"], cand_id=s["cand_id"], members=s["members"], n_granules=c["n_granules"],
               relative_orbit=";".join(sorted({orbit(m) for m in s["members"].split(";")})), datetime_utc=c["datetime_utc"], datetime_kst=R.kst(c["datetime_utc"]),
               acq_year=c["year"], acq_month=str(int(c["date"][4:6])), year_gap=c["year_gap"], level_ratio=(s["level_ratio"] if sid else ""), abs_h=(s["abs_h"] if sid else ""),
               abs_h_gt_2h=str(bool(sid) and h is not None and h > 2.0), granule_cloud_wmean=c["granule_cloud_wmean"], granule_cloud_min=c["granule_cloud_min"], granule_cloud_max=c["granule_cloud_max"],
               cover_pct=c["cover_pct"], prefilter_50=c["prefilter_50"], valid_bbox_pct=st["valid_bbox_pct"], n_sub_px=st["n_sub_px"], thick_pct=st["thick_pct"], thin_pct=st["thin_pct"],
               shadow_pct=st["shadow_pct"], bbox_bad_t3=st["bbox_bad_t3"], sub_bad_t3=st["sub_bad_t3"], ocm_unit=s["ocm_unit"], stage=s["stage"], window_k=s["window_k"], window=s["window"],
               window_expanded=str(int(s["window_k"]) > 0), flag={"A": "", "B": "prefilter_relaxed", "C": "no_pass_min_substrate_bad", "none": "no_candidate"}[s["stage"]],
               n_candidates_window=s["n_candidates_window"], n_evaluated_window=s["n_evaluated_window"], n_pass_window=s["n_pass_window"], blacklisted_candidates_removed=s["blacklisted_candidates_removed"],
               downloaded_valid_pct=g["valid_pct"], px_by_granule=json.dumps(g["px_by_granule"]), scl10_bbox_pct=st["scl10_bbox_pct"], tide_method=(s["tide_method_final"] if sid else "none"))
    assert set(out) == set(PUBH), set(out) ^ set(PUBH)
    rows.append({k: out[k] for k in PUBH})
os.makedirs(MF, exist_ok=True)
with open(f"{MF}/scene_selection_final.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=PUBH); w.writeheader(); w.writerows(rows)
shutil.copyfile(f"{IMGF}/tile_scenes_final.csv", f"{MF}/tile_scenes.csv")
rep = dict(rows=len(rows),
           tide_station_counts=dict(collections.Counter(r["tide_station"] for r in rows)), region_counts=dict(collections.Counter(r["region"] for r in rows)),
           romanized_new_names={k: v for k, v in STATION_ASCII.items() if k not in ("DT_0025", "DT_0026", "DT_0016", "DT_0056")},
           tile_scenes_rows=sum(1 for _ in open(f"{MF}/tile_scenes.csv", encoding="utf-8")) - 1)
json.dump(rep, open(f"{R.RS}/logs/r12_report.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(rep, ensure_ascii=False))
