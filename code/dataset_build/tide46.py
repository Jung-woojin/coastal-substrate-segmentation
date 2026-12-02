"""Tide level for the scene selection: 46-constituent fit at the eight stations with KHOA predictions, four-constituent model elsewhere."""
import json, os, sys
import numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); sys.dont_write_bytecode = True
import harm                                   # noqa: E402
import common_mosaic as CMOS                      # noqa: E402  (imported by harm)
COEF = json.load(open(os.path.join(_D, "inputs", "tide46_coef.json")))["stations"]
STATIONS_46 = sorted(COEF)
def curve(sid, t_utc):
    """Level (cm, KHOA datum) on a datetime64[m] array; returns (array, method)."""
    if sid in COEF:
        c = COEF[sid]; return harm.design(t_utc, c["cons"], c["const"]) @ np.asarray(c["beta"]), "46"
    return CMOS.predict(CMOS.HC[sid], t_utc, "B_135E"), "4"
def level(station_code, datetime_utc_str):
    st = CMOS.HC[station_code]; t0 = np.datetime64(datetime_utc_str[:19]).astype("datetime64[m]"); tt = t0 + np.arange(-14 * 60, 14 * 60 + 1).astype("timedelta64[m]")
    y, method = curve(station_code, tt); c = 14 * 60; h = float(y[c]); lws = [i - c for i, k in CMOS.extrema(y, 60) if k == "LW"]
    near = min(lws, key=abs) if lws else None; sh = (-near / 60) if near is not None else float("nan")
    R = 2 * (st["amp"]["M2"] + st["amp"]["S2"]); L = st["Z0"] - (st["amp"]["M2"] + st["amp"]["S2"])
    return round((h - L) / R, 4), round(abs(sh), 3), method
