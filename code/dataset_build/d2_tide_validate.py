import os, sys, csv, json, math
import numpy as np
from datetime import datetime, timedelta, timezone
CM = os.path.join(os.environ.get("BUILD_INPUTS", os.path.join(os.environ.get("BUILD_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "build_work")), "inputs")), "tide")
SPEED = dict(M2=28.9841042, S2=30.0, K1=15.0410686, O1=13.9430356); SPECIES = dict(M2=2, S2=2, K1=1, O1=1)
def load_hc():
    H = {}
    for r in csv.DictReader(open(f"{CM}/khoa_tidebed_harmonic_constants_15145395.utf8.csv", encoding="utf-8")):
        H[r["station_code"].strip()] = dict(name=r["station_name"].strip(), lon=float(r["lon"]), lat=float(r["lat"]), Z0=float(r["mean_sea_level"]), MHWS=float(r["mhws"]),
                                         amp={c: float(r[f"{c}_amplitude"]) for c in SPEED}, pha={c: float(r[f"{c}_phase"]) for c in SPEED})
    return H
def astro(t_utc):
    jd = (t_utc - np.datetime64("2000-01-01T12:00")).astype("timedelta64[s]").astype(np.float64) / 86400.0
    Tc = jd / 36525.0
    s = 218.3164477 + 481267.88123421 * Tc - 0.0015786 * Tc ** 2
    h = 280.46646 + 36000.76983 * Tc + 0.0003032 * Tc ** 2
    p = 83.3532465 + 4069.0137287 * Tc - 0.0103200 * Tc ** 2
    N = 125.04452 - 1934.136261 * Tc + 0.0020708 * Tc ** 2
    day_frac = ((t_utc - t_utc.astype("datetime64[D]")).astype("timedelta64[s]").astype(np.float64)) / 3600.0
    T = 180.0 + 15.0 * day_frac
    return T, s, h, p, N
def VfU(t_utc):
    T, s, h, p, N = astro(t_utc); n = np.radians(N)
    V = dict(M2=2 * T - 2 * s + 2 * h, S2=2 * T, K1=T + h - 90, O1=T - 2 * s + h + 90)
    f = dict(M2=1.0004 - 0.0373 * np.cos(n) + 0.0002 * np.cos(2 * n), S2=np.ones_like(n),
             K1=1.0060 + 0.1150 * np.cos(n) - 0.0088 * np.cos(2 * n) + 0.0006 * np.cos(3 * n),
             O1=1.0089 + 0.1871 * np.cos(n) - 0.0147 * np.cos(2 * n) + 0.0014 * np.cos(3 * n))
    u = dict(M2=-2.14 * np.sin(n), S2=np.zeros_like(n), K1=-8.86 * np.sin(n) + 0.68 * np.sin(2 * n) - 0.07 * np.sin(3 * n),
             O1=10.80 * np.sin(n) - 1.34 * np.sin(2 * n) + 0.19 * np.sin(3 * n))
    return V, f, u
def G_of(st, interp):
    if interp == "A_greenwich": return {c: st["pha"][c] for c in SPEED}
    if interp == "B_135E": return {c: st["pha"][c] - 9.0 * SPEED[c] for c in SPEED}
    if interp == "C_local_meridian": return {c: st["pha"][c] - SPECIES[c] * st["lon"] for c in SPEED}
    raise ValueError(interp)
def predict(st, t_utc, interp):
    V, f, u = VfU(t_utc); G = G_of(st, interp)
    eta = np.full(t_utc.shape, st["Z0"], np.float64)
    for c in SPEED: eta += f[c] * st["amp"][c] * np.cos(np.radians(V[c] + u[c] - G[c]))
    return eta
def extrema(y, w=60, lo=None, hi=None):
    lo = w if lo is None else lo; hi = len(y) - w if hi is None else hi; out = []
    for i in range(lo, hi):
        seg = y[i - w:i + w + 1]
        if y[i] == seg.max() and np.argmax(seg) == w: out.append((i, "HW"))
        elif y[i] == seg.min() and np.argmin(seg) == w: out.append((i, "LW"))
    return out
def kst_minutes(day):
    d0 = np.datetime64(f"{day[:4]}-{day[4:6]}-{day[6:]}T00:00")
    return d0 + np.arange(1440).astype("timedelta64[m]")
if __name__ == "__main__":
    day = "20261013"; HC = load_hc(); res = {}
    stations = ["DT_0011", "DT_0016", "DT_0056", "DT_0026", "SO_0574", "DT_0025"]
    for code in stations:
        st = HC[code]; path = f"{CM}/raw_d2/s1_{code}_{day}_min1_all.json"
        R = dict(name=st["name"], amp=st["amp"], Z0=st["Z0"], spring_range=round(2 * (st["amp"]["M2"] + st["amp"]["S2"]), 2))
        R["rmse_threshold"] = round(max(15.0, 0.1 * R["spring_range"]), 2)
        if not os.path.exists(path): R["status"] = "① no API data (result code 99 UNKNOWN_ERROR twice, stopped)"; res[code] = R; continue
        rows = json.load(open(path)); kst = np.array([np.datetime64(r["obsrvnDt"].replace(" ", "T")) for r in rows]).astype("datetime64[m]")
        assert (kst == kst_minutes(day)).all()
        api = np.array([r["tdlvHgt"] for r in rows], np.float64); utc = kst - np.timedelta64(9, "h")
        apiX = extrema(api, 60)
        for interp in ("A_greenwich", "B_135E", "C_local_meridian"):
            ext_t = np.arange(-360, 1440 + 360).astype("timedelta64[m]") + kst_minutes(day)[0] - np.timedelta64(9, "h")
            pe = predict(st, ext_t, interp); p = pe[360:360 + 1440]
            d = p - api; rmse = float(np.sqrt((d ** 2).mean())); bias = float(d.mean()); rmse_c = float(np.sqrt(((d - bias) ** 2).mean()))
            prX = extrema(pe, 60)
            pairs = []
            for i, k in apiX:
                cand = [(abs((j - 360) - i), j - 360) for j, kk in prX if kk == k and abs((j - 360) - i) <= 180]
                if cand:
                    _, j = min(cand); pairs.append(dict(type=k, api_kst=str(kst[i])[11:16], api_cm=round(float(api[i]), 1), pred_offset_min=int(j - i), pred_cm=round(float(pe[j + 360]), 1)))
                else: pairs.append(dict(type=k, api_kst=str(kst[i])[11:16], api_cm=round(float(api[i]), 1), pred_offset_min=None, pred_cm=None))
            dts = [abs(q["pred_offset_min"]) for q in pairs if q["pred_offset_min"] is not None]
            ok_time = bool(pairs) and all(q["pred_offset_min"] is not None and abs(q["pred_offset_min"]) <= 30 for q in pairs)
            R[interp] = dict(rmse_cm=round(rmse, 2), bias_cm=round(bias, 2), rmse_debiased_cm=round(rmse_c, 2), max_abs_dt_min=(max(dts) if dts else None),
                             n_extrema_api=len(apiX), pass_time=ok_time, pass_rmse=rmse <= R["rmse_threshold"], extrema=pairs)
        res[code] = R
    avail = [c for c in stations if "A_greenwich" in res[c]]
    score = {k: (sum(res[c][k]["pass_time"] for c in avail), -sum(res[c][k]["rmse_cm"] for c in avail)) for k in ("A_greenwich", "B_135E")}
    chosen = max(score, key=score.get)
    res["_chosen_interpretation"] = dict(chosen=chosen, score_pass_time_and_neg_rmse_sum=score, rule="A or B, whichever has more stations passing the timing criterion; if equal, the smaller RMSE sum. C is an auxiliary diagnostic")
    json.dump(res, open(f"{CM}/D2_tide_validation.json", "w"), ensure_ascii=False, indent=1)
    for code in stations:
        R = res[code]; print(f"== {code} {R['name']} | spring range {R['spring_range']} cm, RMSE threshold {R['rmse_threshold']} cm")
        if "status" in R: print("   ", R["status"]); continue
        for k in ("A_greenwich", "B_135E", "C_local_meridian"):
            x = R[k]; print(f"   {k:17s} RMSE {x['rmse_cm']:7.2f} (bias {x['bias_cm']:+7.2f}, debiased {x['rmse_debiased_cm']:6.2f}) | extrema {x['n_extrema_api']} | max |Δt| {x['max_abs_dt_min']} min | timing {'pass' if x['pass_time'] else 'fail'} | RMSE {'pass' if x['pass_rmse'] else 'fail'}")
    print("chosen:", res["_chosen_interpretation"])
