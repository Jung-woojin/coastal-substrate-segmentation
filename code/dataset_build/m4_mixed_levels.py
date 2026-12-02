"""Water level of every candidate: 46-constituent values at the eight stations with KHOA predictions, four-constituent values elsewhere."""
import csv, json, os, sys, time, collections
import build_paths as BP
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, f"{BP.CODE}"); sys.dont_write_bytecode = True
OUT = f"{BP.BUILD_ROOT}/tide_levels"; TIDE = f"{BP.PASS1_ROOT}/tide"
def work(a):
    import tide46; return a, tide46.level(*a)
if __name__ == "__main__":
    t0 = time.time(); import tide46
    rows = []
    for fn in ("candidate_levels.csv", "candidate_levels_extra.csv"):
        for r in csv.DictReader(open(f"{TIDE}/{fn}", encoding="utf-8-sig")): rows.append((fn, r))
    U = sorted({(r["station_code"], r["datetime_utc"][:19]) for _, r in rows if r["station_code"] not in ("", "–")})
    with ProcessPoolExecutor(int(os.environ.get("NPROC", "8"))) as ex: LV = dict(ex.map(work, U, chunksize=32))
    out = []; chk = collections.Counter(); d4r = []; d4h = []
    for fn, r in rows:
        s = r["station_code"]; key = (s, r["datetime_utc"][:19]); rr, hh, m = LV[key]
        r4 = float(r["r"]); h4 = float(r["abs_h"])
        if m == "4":
            d4r.append(abs(rr - r4)); d4h.append(abs(hh - h4)); rm, hm = r4, h4
        else:
            rm, hm = rr, hh
        out.append(dict(overlay_id=r["overlay_id"], cand_id=r["cand_id"], datetime_utc=r["datetime_utc"], station_code=s, year_gap=r["year_gap"], r4=r["r"], abs_h4=r["abs_h"],
                        r_mixed=rm, abs_h_mixed=hm, method=m, source_file=fn))
        chk[f"rows_{fn}"] += 1; chk[f"method_{m}"] += 1
    with open(f"{OUT}/candidate_levels_mixed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
    import numpy as np
    res = dict(rows_total=len(out), counts=dict(chk), distinct_station_times=len(U), runtime_s=round(time.time() - t0, 1),
               fourconst_reproduction=dict(n=len(d4r), max_abs_diff_r=float(max(d4r)), n_r_diff_gt_1e4=int(sum(d > 1.0001e-4 for d in d4r)), max_abs_diff_abs_h=float(max(d4h)), n_h_diff_gt_1e3=int(sum(d > 1.0001e-3 for d in d4h))),
               mixed_minus_r4_on_46_rows=dict(zip(("mean", "median", "p95_abs", "max_abs"), (lambda a: [round(float(a.mean()), 4), round(float(np.median(a)), 4), round(float(np.percentile(np.abs(a), 95)), 4), round(float(np.abs(a).max()), 4)])(np.array([float(o["r_mixed"]) - float(o["r4"]) for o in out if o["method"] == "46"])))),
               abs_h_mixed_minus_abs_h4_on_46_rows=(lambda a: dict(median=round(float(np.median(a)), 3), p95_abs=round(float(np.percentile(np.abs(a), 95)), 3), max_abs=round(float(np.abs(a).max()), 3)))(np.array([float(o["abs_h_mixed"]) - float(o["abs_h4"]) for o in out if o["method"] == "46"])))
    json.dump(res, open(f"{OUT}/mixed_checks.json", "w"), indent=1); print(json.dumps(res, indent=1))
