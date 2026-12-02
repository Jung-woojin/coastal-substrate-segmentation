"""Cloud-screening shares (OCM on the bounding box and on the substrate, SCL thin cirrus) of every evaluated (sheet, candidate) pair with the substrate of the dataset labels."""
import os, sys, csv, json, glob, time
import build_paths as BP
os.environ.setdefault("GATE_OUT", f"{BP.BUILD_ROOT}/selection/_r3_import_out")
os.environ.setdefault("SELECTION_DIR", f"{BP.PASS1_ROOT}/selection"); sys.path.insert(0, BP.CODE); sys.dont_write_bytecode = True
import numpy as np
from scipy.ndimage import binary_dilation
from concurrent.futures import ProcessPoolExecutor
import r3_gate_select as G
R = G.R; SCLD = f"{BP.BUILD_ROOT}/selection/scl_all"; OUT = os.environ["OUT"]; os.makedirs(OUT, exist_ok=True)
SOIX = json.load(open(f"{SCLD}/scl_oix.json"))["oix"]
STN = [r for r in csv.DictReader(open(f"{R.RS}/gate_all/stats_new.csv", encoding="utf-8")) if not r.get("error") and r["overlay_id"] in SOIX]
NEED = {r["overlay_id"] for r in STN}
t0 = time.time()
for o in NEED:
    if o in G.CORR_IDS:
        if o in G.CIX: G.CSUBM[o] = R.sub_mask(tuple(G.CB[G.CIX[o]]), tuple(G.CS[G.CIX[o]]), G.PREMASK)[0] & np.asarray(G.CINB[G.CIX[o]], bool)
    else: G.SUBM[o] = R.sub_mask(tuple(G.WB[G.OIX[o]]), tuple(G.WS[G.OIX[o]]), G.PREMASK)[0] & np.asarray(G.INB[G.OIX[o]], bool)
for o, u in json.load(open(f"{R.RS}/ocm_partial/pairs.json")):
    pz = np.load(f"{R.RS}/ocm_partial/ocm/{u.rsplit('__', 1)[0]}__p00.npz"); pw = np.load(f"{R.RS}/ocm_partial/win.npz", allow_pickle=True); k = pw["overlay_ids"].tolist().index(o)
    cls = pz[f"o{k}_cls"]; H, W = cls.shape; G.PARTIAL[(o, u)] = (cls, np.unpackbits(pz[f"o{k}_filled"], count=H * W).reshape(H, W).astype(bool))
print("premask", G.PREMASK, "sub masks", f"{time.time()-t0:.0f}s", flush=True)
ST3 = np.ones((3, 3), bool)
BYU = {}
for r in STN: BYU.setdefault(r["unit"], []).append(r)
def job(unit):
    rows = []; cid = unit.rsplit("__", 1)[0]; zp = f"{SCLD}/{cid}.npz"; Z = np.load(zp) if os.path.exists(zp) else None
    for s in BYU[unit]:
        o = s["overlay_id"]
        if o in G.CORR_IDS:
            base = f"{R.RS}/ocm/{unit}.npz"
            if not os.path.exists(base): base = f"{R.RS}/ocm/extra/{unit}.npz"
            Y = np.load(base); i = G.CIX[o]; cls = Y[f"o{i}_cls"]; H, W = cls.shape; valid = np.unpackbits(Y[f"o{i}_filled"], count=H * W).reshape(H, W).astype(bool); inb = np.asarray(G.CINB[i], bool); sub = G.CSUBM[o]
        else:
            Y = np.load(f"{G.WBASE}/ocm/{unit}.npz"); i = G.OIX[o]; cls = Y[f"o{i}"]; inb = np.asarray(G.INB[i], bool); sub = G.SUBM[o]
            valid = G.PARTIAL[(o, unit)][1] if float(s["valid_bbox_pct"]) < 100 else np.ones(cls.shape, bool)
        key = f"o{SOIX[o]}"
        if Z is None or key not in Z.files: rows.append(dict(overlay_id=o, cand_id=cid, unit=unit, error="no SCL")); continue
        scl10 = Z[key] == 10; assert scl10.shape == cls.shape, (o, unit)
        v_b = valid & inb; nb = int(v_b.sum()); v_s = valid & sub & inb; ns = int(v_s.sum()); out = {}
        bad_ocm = binary_dilation((cls == 1) | (cls == 2) | (cls == 3), structure=ST3, iterations=3)
        for tag, bad in (("ocm", bad_ocm),):
            out[tag] = (round(100 * int((bad & v_b).sum()) / max(1, nb), 4), round(100 * int((bad & v_s).sum()) / ns, 4) if ns else 0.0)
        rows.append(dict(overlay_id=o, cand_id=cid, unit=unit, error="", bbox_bad_ocm=out["ocm"][0], sub_bad_ocm=out["ocm"][1],
                         scl10_bbox_pct=round(100 * int((scl10 & v_b).sum()) / max(1, nb), 4), n_sub_px=ns, valid_bbox_pct=s["valid_bbox_pct"]))
    return rows
if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("NPROC", "64"))) as ex: RO = [x for L in ex.map(job, sorted(BYU), chunksize=2) for x in L]
    keys = list(dict.fromkeys(k for r in RO for k in r))
    with open(f"{OUT}/gate_g2.csv", "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(RO)
    ok = [r for r in RO if not r["error"]]
    rep = dict(premask=G.PREMASK, pairs=len(RO), no_scl=len(RO) - len(ok),
               pass_ocm_scl=sum(r["bbox_bad_ocm"] <= 2.0 and r["sub_bad_ocm"] <= 0.5 and r["scl10_bbox_pct"] <= 20.0 for r in ok), seconds=round(time.time() - t0))
    json.dump(rep, open(f"{OUT}/gate_g2_report.json", "w"), indent=1); print(json.dumps(rep), flush=True)
    BL = set(R.BLACKLIST); rep["no_scl_all_blacklisted"] = all(r["cand_id"][:8] in BL for r in RO if r["error"])
    json.dump(rep, open(f"{OUT}/gate_g2_report.json", "w"), indent=1)
