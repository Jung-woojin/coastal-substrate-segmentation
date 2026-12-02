"""Mosaic and tide helpers: nine-band asset keys, the first-valid granule merge in item-id order and the four-constituent tide model for any KHOA station."""
import csv, json, os, re, sys, math
import build_paths as BP
import numpy as np
sys.path.insert(0, f"{BP.CODE}"); sys.dont_write_bytecode = True
import common_base as CBASE
V2 = CBASE.V2; WBASE = CBASE.WORK; WB9 = BP.WORK_BUILD; CODE = CBASE.CODE; os.makedirs(WB9, exist_ok=True)
BANDS9 = ["red", "green", "blue", "nir", "rededge1", "rededge2", "rededge3", "swir16", "swir22"]
def merge_valid9(arrs):
    """arrs: list of (9, H, W) arrays in item-id order -> (merged nine bands, granule index per pixel (255 = none), valid). Valid = all nine bands > 0."""
    out = np.zeros_like(arrs[0]); gidx = np.full(arrs[0].shape[1:], 255, np.uint8); filled = np.zeros(arrs[0].shape[1:], bool)
    for k, a in enumerate(arrs):
        v = np.all(a > 0, axis=0) & ~filled; out[:, v] = a[:, v]; gidx[v] = k; filled |= v
    return out, gidx, filled
from d2_tide_validate import load_hc, predict, extrema
HC = load_hc(); D2 = json.load(open(f"{CBASE.CM}/D2_tide_validation.json"))
def corr(sid):
    v = D2.get(sid, {}); vb = v.get("B_135E") if isinstance(v, dict) else None
    if not vb or vb.get("bias_cm") is None: return 0.0, 0.0, False
    dts = [e["pred_offset_min"] for e in vb["extrema"] if e["type"] == "LW" and e.get("pred_offset_min") is not None]
    return vb["bias_cm"], (float(np.mean(dts)) if dts else 0.0), True
def tide_any(sid, t_utc):
    """Same formula as common_base.tide (r = frac_after, |h| = hours to the nearest low water) for any station."""
    st = HC[sid]; t0 = np.datetime64(t_utc[:19]).astype("datetime64[m]"); tt = t0 + np.arange(-14 * 60, 14 * 60 + 1).astype("timedelta64[m]")
    y = predict(st, tt, "B_135E"); c = 14 * 60; h = float(y[c]); lws = [i - c for i, k in extrema(y, 60) if k == "LW"]
    near = min(lws, key=abs) if lws else None; sh = (-near / 60) if near is not None else float("nan")
    R = 2 * (st["amp"]["M2"] + st["amp"]["S2"]); Lw = st["Z0"] - (st["amp"]["M2"] + st["amp"]["S2"]); b, dt, ok = corr(sid)
    return dict(h_from_LW_after=round(sh + dt / 60, 3), frac_after=round((h - b - Lw) / R, 4), h_cm=round(h, 1), corrected=ok)
def haversine_km(lon1, lat1, lon2, lat2):
    p1, p2 = math.radians(lat1), math.radians(lat2); dl = math.radians(lon2 - lon1); dp = p2 - p1
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2; return 2 * 6371.0088 * math.asin(math.sqrt(a))
def nearest_station(bbox):
    lon = (bbox[0] + bbox[2]) / 2; lat = (bbox[1] + bbox[3]) / 2
    return min(((haversine_km(lon, lat, s["lon"], s["lat"]), sid) for sid, s in HC.items()))
