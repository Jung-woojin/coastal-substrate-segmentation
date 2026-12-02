"""Cloud-screening statistics of every evaluated (sheet, candidate) pair with the substrate mask of the labels."""
import csv, glob, json, os, sys, time, collections
import build_paths as BP
sys.path.insert(0, f"{BP.CODE}"); sys.dont_write_bytecode = True
import numpy as np
from scipy.ndimage import binary_dilation
from concurrent.futures import ProcessPoolExecutor
import r_common as R
C = R.C; WBASE = R.WBASE; OUT = os.environ.get("GATE_OUT", f"{R.RS}/gate_all"); os.makedirs(OUT, exist_ok=True)
PREMASK = os.environ.get("PREMASK_DIR", f"{BP.BUILD_ROOT}/build_A/premask10")
READY = os.environ.get("PREMASK_READY", f"{BP.BUILD_ROOT}/build_A/PREMASK_READY")
ST3 = np.ones((3, 3), bool)


def stats(cls, valid, inb, sub):                                                   # same as t3_ocm.stats
    out = {}
    v_b = valid & inb; nb = int(v_b.sum()); v_s = valid & sub & inb; ns = int(v_s.sum())
    out.update(valid_bbox_pct=round(100 * nb / max(1, int(inb.sum())), 3), n_sub_px=ns,
               thick_pct=round(100 * int(((cls == 1) & v_b).sum()) / max(1, nb), 4), thin_pct=round(100 * int(((cls == 2) & v_b).sum()) / max(1, nb), 4), shadow_pct=round(100 * int(((cls == 3) & v_b).sum()) / max(1, nb), 4))
    for thin in (True, False):
        base = (cls == 1) | (cls == 3) | ((cls == 2) if thin else False)
        for dil in (0, 3, 6):
            bad = binary_dilation(base, structure=ST3, iterations=dil) if dil else base
            tag = f"{'t' if thin else 'nt'}{dil}"
            out[f"bbox_bad_{tag}"] = round(100 * int((bad & v_b).sum()) / max(1, nb), 4); out[f"sub_bad_{tag}"] = round(100 * int((bad & v_s).sum()) / ns, 4) if ns else 0.0
    return out


KEYS = ["valid_bbox_pct", "n_sub_px", "thick_pct", "thin_pct", "shadow_pct"] + [f"{w}_bad_{t}{d}" for t in ("t", "nt") for d in (0, 3, 6) for w in ("bbox", "sub")]
CORR = R.corrected(); CORR_IDS = {o["oid"] for o in CORR}
_z = np.load(f"{WBASE}/overlay_windows.npz", allow_pickle=True)
OIDS = _z["overlay_ids"].tolist(); OIX = {o: i for i, o in enumerate(OIDS)}; WB = np.asarray(_z["bounds"], float); WS = np.asarray(_z["shape"]).astype(int)
INB = list(_z["inbbox"]); _z.close()
_y = np.load(f"{R.RS}/overlay_windows.npz", allow_pickle=True)
COIDS = _y["overlay_ids"].tolist(); CIX = {o: i for i, o in enumerate(COIDS)}; CB = np.asarray(_y["bounds"], float); CS = np.asarray(_y["shape"]).astype(int); CINB = list(_y["inbbox"]); _y.close()
SUBM = {}; CSUBM = {}; PARTIAL = {}


def job_base(unit):
    """All pairs of one OCM unit of work/ocm: statistics with the substrate mask of the labels."""
    rows = list(csv.DictReader(open(f"{WBASE}/ocm_stats/{unit}.csv", encoding="utf-8"))); Z = np.load(f"{WBASE}/ocm/{unit}.npz"); out = []
    for r in rows:
        o = r["overlay_id"]
        if not o or r.get("error") or o in CORR_IDS: continue
        i = OIX[o]; cls = Z[f"o{i}"]; inb = np.asarray(INB[i], bool)
        if float(r["valid_bbox_pct"]) < 100:
            pc, pf = PARTIAL[(o, unit)]; assert np.array_equal(pc, cls), (o, unit); valid = pf; src = "recomputed"
        else: valid = np.ones(cls.shape, bool); src = "all_true_in_bbox"
        sn = stats(cls, valid, inb, SUBM[o])
        out.append(dict(overlay_id=o, unit=unit, window="base", valid_src=src, **{k: sn[k] for k in KEYS}))
    return out


def job_corr(p):
    unit = os.path.basename(p)[:-4]; rows = list(csv.DictReader(open(p, encoding="utf-8"))); Z = np.load(f"{p[:-4]}.npz"); out = []
    for r in rows:
        o = r["overlay_id"]
        if not o: continue
        if r.get("error"): out.append(dict(overlay_id=o, unit=unit, window="corrected", error=r["error"])); continue
        i = CIX[o]; cls = Z[f"o{i}_cls"]; H, W = cls.shape; valid = np.unpackbits(Z[f"o{i}_filled"], count=H * W).reshape(H, W).astype(bool)
        sn = stats(cls, valid, np.asarray(CINB[i], bool), CSUBM[o]); out.append(dict(overlay_id=o, unit=unit, window="corrected", valid_src="recomputed", **{k: sn[k] for k in KEYS}))
    return out




def wait_premask():
    WM = int(os.environ.get("WAIT_MIN", "300"))
    for k in range(WM + 1):
        fs = glob.glob(f"{PREMASK}/*.npz")
        if os.path.exists(READY) and len(fs) >= len(R.INTER_T): return len(fs)
        print(f"{time.strftime('%T')} waiting for {READY}: {len(fs)}/{len(R.INTER_T)} files in {PREMASK}", flush=True)
        if k == WM: raise SystemExit(f"premask10 not ready after {WM} min — NOT substituting old labels; stop")
        time.sleep(60)


if __name__ == "__main__":
    T0 = time.time(); npm = wait_premask(); print("premask10 files", npm, flush=True)
    for o in OIDS: SUBM[o] = R.sub_mask(tuple(WB[OIX[o]]), tuple(WS[OIX[o]]), PREMASK)[0] & np.asarray(INB[OIX[o]], bool)      # own-bbox substrate only
    for o in COIDS: CSUBM[o] = R.sub_mask(tuple(CB[CIX[o]]), tuple(CS[CIX[o]]), PREMASK)[0] & np.asarray(CINB[CIX[o]], bool)
    for o, u in json.load(open(f"{R.RS}/ocm_partial/pairs.json")):
        pz = np.load(f"{R.RS}/ocm_partial/ocm/{u.rsplit('__', 1)[0]}__p00.npz"); pw = np.load(f"{R.RS}/ocm_partial/win.npz", allow_pickle=True); k = pw["overlay_ids"].tolist().index(o)
        cls = pz[f"o{k}_cls"]; H, W = cls.shape; PARTIAL[(o, u)] = (cls, np.unpackbits(pz[f"o{k}_filled"], count=H * W).reshape(H, W).astype(bool))
    units = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{WBASE}/ocm_stats/*.csv"))
    with ProcessPoolExecutor(int(os.environ.get("NPROC", "48"))) as ex:
        RO = [x for L in ex.map(job_base, units, chunksize=8) for x in L]
        RC = [x for L in ex.map(job_corr, sorted(glob.glob(f"{R.RS}/ocm/*.csv")) + sorted(glob.glob(f"{R.RS}/ocm/extra/*.csv"))) for x in L]
    t1 = time.time()
    keys = list(dict.fromkeys(k for r in RO + RC for k in r))
    with open(f"{OUT}/stats_new.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(RO + RC)
    rep = dict(premask_dir=PREMASK, premask_files=npm, pairs_base=len(RO), pairs_recomputed_valid=sum(r["valid_src"] == "recomputed" for r in RO), pairs_corrected=len(RC), seconds=round(t1 - T0))
    json.dump(rep, open(f"{OUT}/r3_report.json", "w"), indent=1); print(json.dumps(rep), flush=True)
