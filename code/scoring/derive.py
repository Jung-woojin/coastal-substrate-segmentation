# -*- coding: utf-8 -*-
"""Per-run matrices from the stored five-class prediction, written to DERIVED_DIR/<run_id>.npz (usage: derive.py <run dir> [<run dir> ...])."""
import os, sys, re, time, json, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
CTX = None; TIX = None
CODEIX = np.full(256, -1, np.int64)
for _j, _c in enumerate(C.CODES): CODEIX[_c] = _j
SPLIT_RE = re.compile(r"^(L_F1_west_taean|L_F2_south_west|L_F3_south_east|L_F4_east|random_s91(0[1-9]|10)|block_s91(0[1-9]|10)|random_sizematched_s91(0[1-9]|10))$")
LAYOUT = {"train": dict(done="RUN_COMPLETE.json", tile_cm="test_tile_cm.npz", oracle="test_tile_oracle_cm.npz", pred5="test_pred5.npz", pred4="test_pred4.npz"),
          "rf": dict(done="ARTIFACT_COMPLETE.json", tile_cm="tile_cm.npz", oracle="tile_oracle_cm.npz", pred5="pred5.npz", pred4="pred4.npz")}


def check_run_id(rid):
    p = rid.split("__")
    if len(p) != 3 or not SPLIT_RE.match(p[0]) or not re.match(r"^seed\d+$", p[2]): raise ValueError(f"run_id not <split>__<configuration>__seed<n>: {rid}")
    return p[0], p[1], int(p[2][4:])


def init():
    global CTX, TIX
    CTX = C.build_ctx(); TIX = {str(t): i for i, t in enumerate(CTX["tiles"])}


def one(adir):
    adir = adir.rstrip("/"); rid = os.path.basename(adir); check_run_id(rid)
    out = f"{C.DER}/{rid}.npz"
    if os.path.exists(out): return rid, "exists"
    L = LAYOUT["rf"] if os.path.exists(f"{adir}/ARTIFACT_COMPLETE.json") else LAYOUT["train"]
    if not os.path.exists(f"{adir}/{L['done']}"): return rid, "not complete"
    z = np.load(f"{adir}/{L['tile_cm']}"); tiles = [str(t) for t in z["tiles"]]; cm_art = z["cm"].reshape(len(tiles), 25).astype(np.int64)
    miss = [t for t in tiles if t not in TIX]
    if miss: raise RuntimeError(f"{rid}: {len(miss)} tiles not in the dataset: {miss[:5]}")
    orc = np.load(f"{adir}/{L['oracle']}"); assert [str(t) for t in orc["tiles"]] == tiles; oracle = orc["cm"].reshape(len(tiles), 16).astype(np.int64)
    res = dict(tiles=np.array(tiles), oracle=oracle, cm_art=cm_art)
    if os.path.exists(f"{adir}/{L['pred5']}"):
        P5 = np.load(f"{adir}/{L['pred5']}"); assert [str(t) for t in P5["tiles"]] == tiles; p5 = P5["pred"]
        P4 = np.load(f"{adir}/{L['pred4']}"); p4 = P4["pred"]
        T = len(tiles); cr = np.zeros((T, 25), np.int64); crd = np.zeros((T, 6, 25), np.int64); comr = np.zeros((T, 8), np.int64)
        strata = np.zeros((3, 6, 4), np.int64); H5, H4 = [], []
        for i, t in enumerate(tiles):
            k = TIX[t]; g = CTX["G"][k].astype(np.int64); db = CTX["DB"][k].astype(np.int64); raw = CTX["RAW"][k]
            p = p5[i].astype(np.int64); p[p == 255] = 0; p = np.clip(p, 0, 4)
            v = g >= 0; idx = g[v] * 5
            cr[i] = np.bincount(idx + p[v], minlength=25)
            crd[i] = np.bincount(db[v] * 25 + idx + p[v], minlength=150).reshape(6, 25)
            bg = v & (g == 0); ci = CODEIX[raw[bg]]; ok = ci >= 0
            comr[i] = np.bincount(ci[ok & (p[bg] >= 1)], minlength=8)
            sub = (g >= 1) & (g <= 4); sb = CTX["SB"][k]                  # distance strata: 1, 2, 3-5, 6-10, 11-64, > 64 (255)
            m = sub & (sb >= 0); ix = sb[m].astype(np.int64) * 4 + (g[m] - 1); gm = g[m]
            strata[0] += np.bincount(ix, minlength=24).reshape(6, 4); strata[1] += np.bincount(ix[p4[i][m] == gm], minlength=24).reshape(6, 4)
            strata[2] += np.bincount(ix[p5[i][m] == gm], minlength=24).reshape(6, 4)
            H5.append(p5[i][sub].astype(np.int8)); H4.append(p4[i][sub].astype(np.int8))
        res.update(cm_raw=cr, cm_raw_db=crd, comm_raw=comr, strata=strata, hard=np.concatenate(H5), sub4=np.concatenate(H4),
                   raw_eq=bool(np.array_equal(cr, cm_art)), raw_absdiff=int(np.abs(cr - cm_art).sum()))
    os.makedirs(C.DER, exist_ok=True); tmp = f"{out}.tmp.npz"; np.savez_compressed(tmp, **res); os.replace(tmp, out)
    return rid, ("done" if res.get("raw_eq", True) else f"recount differs {res['raw_absdiff']}")


def run(dirs, nproc=8):
    init()
    with ProcessPoolExecutor(nproc, initializer=init) as ex:
        return dict(ex.map(one, dirs, chunksize=4))


if __name__ == "__main__":
    t0 = time.time(); res = run(sys.argv[1:], int(os.environ.get("NPROC", "8")))
    print(dict(collections.Counter(v if not v.startswith("recount differs") else "recount differs" for v in res.values())), len(res), f"{time.time() - t0:.0f}s")
    bad = {k: v for k, v in res.items() if v not in ("done", "exists")}
    if bad: print("problems:", json.dumps(bad)[:3000]); sys.exit(3)
