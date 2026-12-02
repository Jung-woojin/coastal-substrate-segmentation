import os as _ros, sys as _rsys
_rcd = _ros.path.dirname(_ros.path.abspath(__file__))
while not _ros.path.exists(_ros.path.join(_rcd, "runcfg.py")) and _rcd != "/": _rcd = _ros.path.dirname(_rcd)
_rsys.path.insert(0, _rcd); import runcfg as _RC
import os, sys, json, time, argparse, hashlib
from pathlib import Path
import numpy as np, rasterio
from scipy.ndimage import uniform_filter
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training" / "src_frozen"))
from dataset import load_label_tif, IGNORE_INDEX
SAT = Path(_RC.DATASET_ROOT) / "images"; LAB = Path(_RC.DATASET_ROOT) / "labels_raw"; DIST_DIR = Path(_RC.CACHE_ROOT) / "dist_to_water"
FC = Path(_RC.CACHE_ROOT) / "ctx_feats"; MAXPX = 2_000_000; WINS = (3, 7, 15)
def build_feats(t):
    fp, vp = FC / f"{t}.npy", FC / f"{t}_valid.npy"
    if fp.exists() and vp.exists(): return
    with rasterio.open(SAT / f"{t}_sat.tif") as s: x = s.read()[:9].astype(np.float32); nod = s.nodata
    v = np.any(x != nod, axis=0) if nod is not None else ~np.all(x == 0, axis=0)
    g, nir, red, sw = x[1], x[3], x[0], x[7]
    def nd(a, b):
        d = a + b; return np.where(d != 0, (a - b) / np.where(d == 0, 1, d), 0).astype(np.float32)
    ndwi, ndvi, mndwi = nd(g, nir), nd(nir, red), nd(g, sw)
    dd = np.load(DIST_DIR / f"{t}.npz")["d"].astype(np.float32); dd[dd >= 64] = 64.0
    ch = np.concatenate([x, ndwi[None]], 0); vf = v.astype(np.float32)
    means, stds = [], []
    for w in WINS:
        uv = uniform_filter(vf, size=w, mode="reflect")
        for c in ch:
            m1 = uniform_filter(c * vf, size=w, mode="reflect"); m2 = uniform_filter(c * c * vf, size=w, mode="reflect")
            mu = np.where(uv > 0, m1 / np.where(uv > 0, uv, 1), 0); var = np.where(uv > 0, m2 / np.where(uv > 0, uv, 1), 0) - mu * mu
            means.append(mu.astype(np.float32)); stds.append(np.sqrt(np.maximum(var, 0)).astype(np.float32))
    F = np.concatenate([x, ndwi[None], ndvi[None], mndwi[None], dd[None], np.stack(means), np.stack(stds)], 0).astype(np.float32)
    assert F.shape == (73, 256, 256), F.shape
    tmp = str(fp) + f".{os.getpid()}.tmp.npy"; np.save(tmp, F); os.replace(tmp, fp)
    tmpv = str(vp) + f".{os.getpid()}.tmp.npy"; np.save(tmpv, v); os.replace(tmpv, vp)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run-id", required=True); ap.add_argument("--split", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-dir", required=True); ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--max-depth", default="None"); ap.add_argument("--min-samples-leaf", type=int, default=1)
    ap.add_argument("--eval", default="test,val"); ap.add_argument("--max-train-px", type=int, default=None, help="preflight only")
    a = ap.parse_args(); rd = Path(a.run_dir); rd.mkdir(parents=True, exist_ok=True)
    if (rd / "RUN_COMPLETE.json").exists(): print("already complete; exiting"); sys.exit(0)
    from sklearn.ensemble import RandomForestClassifier; import sklearn
    sp_path = Path(_RC.split_json(a.split)); sp = json.load(open(sp_path)); assert sp["dataset_id"] == _RC.DATASET_ID
    tiles = {k: sorted(sp["tiles"][k]) for k in ("train", "val", "test")}; MD = None if a.max_depth == "None" else int(a.max_depth)
    gt = lambda t: load_label_tif(LAB / f"{t}_gt_watermasked.tif")
    t0 = time.time(); meta = dict(run_id=a.run_id, config="rf_context", split=a.split, split_sha256=hashlib.sha256(open(sp_path, "rb").read()).hexdigest(), seed=a.seed,
                                  sklearn=sklearn.__version__, numpy=np.__version__, script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), max_depth=MD,
                                  min_samples_leaf=a.min_samples_leaf, n_features=73, sampling="proportional_random")
    for t in tiles["train"] + tiles["val"] + tiles["test"]: build_feats(t)
    masks = []; n_tot = 0
    for t in tiles["train"]:
        m = np.load(FC / f"{t}_valid.npy") & (gt(t) != IGNORE_INDEX); masks.append(m); n_tot += int(m.sum())
    cap = a.max_train_px or MAXPX; rng = np.random.default_rng(a.seed)
    sel = np.sort(rng.choice(n_tot, cap, replace=False)) if n_tot > cap else np.arange(n_tot)
    Xs, ys, off = [], [], 0
    for t, m in zip(tiles["train"], masks):
        n = int(m.sum()); k = sel[(sel >= off) & (sel < off + n)] - off; off += n
        if not len(k): continue
        F = np.load(FC / f"{t}.npy", mmap_mode="r"); idx = np.flatnonzero(m.ravel())[k]
        Xs.append(F.reshape(73, -1)[:, idx].T.astype(np.float32)); ys.append(gt(t).ravel()[idx].astype(np.int64))
    X = np.concatenate(Xs, 0); y = np.concatenate(ys, 0); del Xs, ys
    meta.update(n_train_px=int(len(y)), n_valid_train_px=n_tot, train_class_counts={str(c): int((y == c).sum()) for c in range(5)}, t_sample_s=round(time.time() - t0, 1))
    t1 = time.time()
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", max_features="sqrt", max_depth=MD, min_samples_leaf=a.min_samples_leaf, n_jobs=a.jobs, random_state=a.seed)
    clf.fit(X, y); meta["t_fit_s"] = round(time.time() - t1, 1); del X, y
    t2 = time.time(); RES = {}
    for split_name in [s for s in a.eval.split(",") if s]:
        T = tiles[split_name]; cms = np.zeros((len(T), 5, 5), np.int64); keep = split_name == "test"
        if keep: pred = np.full((len(T), 256, 256), 255, np.uint8); proba = np.zeros((len(T), 5, 256, 256), np.float16)
        for i, t in enumerate(T):
            g = gt(t); m = np.load(FC / f"{t}_valid.npy") & (g != IGNORE_INDEX)
            if not m.any(): continue
            F = np.load(FC / f"{t}.npy", mmap_mode="r"); Xt = F.reshape(73, -1)[:, np.flatnonzero(m.ravel())].T.astype(np.float32)
            pr = clf.predict_proba(Xt); p = clf.classes_[pr.argmax(1)]
            if keep:
                pred[i][m] = p.astype(np.uint8)
                for ci, c in enumerate(clf.classes_): proba[i, c][m] = pr[:, ci].astype(np.float16)
            np.add.at(cms[i], (g[m], p), 1)
        np.savez_compressed(rd / f"{split_name}_tile_cm.npz", cm=cms, tiles=np.array(T))
        if keep: np.savez_compressed(rd / "test_pred_uint8.npz", pred=pred, tiles=np.array(T)); np.save(rd / "test_proba_fp16.npy", proba)
        cm = cms.sum(0); iou = np.full(5, np.nan)
        for c in range(5):
            tp = cm[c, c]; den = cm[c].sum() + cm[:, c].sum() - tp; iou[c] = tp / den if den else np.nan
        RES[split_name] = dict(sub_miou=float(np.nanmean(iou[1:5])), miou5=float(np.nanmean(iou)), iou=[None if np.isnan(x) else float(x) for x in iou], n_eval_px=int(cm.sum()))
    meta["t_pred_s"] = round(time.time() - t2, 1)
    fsha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    json.dump(dict(meta, status="complete", eval=RES, t_total_s=round(time.time() - t0, 1), files={p.name: fsha(p) for p in rd.iterdir() if p.suffix in (".npz", ".npy")},
                   finished=time.strftime("%F %T")), open(rd / "RUN_COMPLETE.json", "w"), ensure_ascii=False, indent=1)
    print(f"[{a.run_id}] done {round(time.time() - t0, 1)}s", flush=True)
