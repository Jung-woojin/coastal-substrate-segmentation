import os as _ros, sys as _rsys
_rcd = _ros.path.dirname(_ros.path.abspath(__file__))
while not _ros.path.exists(_ros.path.join(_rcd, "runcfg.py")) and _rcd != "/": _rcd = _ros.path.dirname(_rcd)
_rsys.path.insert(0, _rcd); import runcfg as _RC
import os, sys, json, time, argparse, hashlib
from pathlib import Path
import numpy as np, rasterio
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training" / "src_frozen"))
from dataset import load_label_tif, IGNORE_INDEX
from sklearn.ensemble import RandomForestClassifier
import sklearn
SAT = Path(_RC.DATASET_ROOT) / "images"; LAB = Path(_RC.DATASET_ROOT) / "labels_raw"; DIST_DIR = Path(_RC.CACHE_ROOT) / "dist_to_water"
MAXPX = 2_000_000
ap = argparse.ArgumentParser()
ap.add_argument("--run-id", required=True); ap.add_argument("--config", default="rf_tuned", choices=["rf_tuned"])
ap.add_argument("--max-depth", default="None"); ap.add_argument("--min-samples-leaf", type=int, default=1); ap.add_argument("--eval", default="test")
ap.add_argument("--split", required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--run-dir", required=True)
ap.add_argument("--jobs", type=int, default=24); ap.add_argument("--max-train-px", type=int, default=None, help="optional cap on the number of training pixels (not used)")
a = ap.parse_args()
rd = Path(a.run_dir); rd.mkdir(parents=True, exist_ok=True)
if (rd / "RUN_COMPLETE.json").exists(): print("already complete; exiting"); sys.exit(0)
sp_path = Path(_RC.split_json(a.split)); sp = json.load(open(sp_path)); assert sp["dataset_id"] == _RC.DATASET_ID
tiles = {k: sorted(sp["tiles"][k]) for k in ("train", "val", "test")}
MD = None if a.max_depth == "None" else int(a.max_depth)
gt = lambda t: load_label_tif(LAB / f"{t}_gt_watermasked.tif")


def feats_full(t):
    with rasterio.open(SAT / f"{t}_sat.tif") as s:
        x = s.read()[:9].astype(np.float32); nod = s.nodata
    v = np.any(x != nod, axis=0) if nod is not None else ~np.all(x == 0, axis=0)
    g, nir, red = x[1], x[3], x[0]
    dw = g + nir; dv = nir + red
    ndwi = np.where(dw != 0, (g - nir) / np.where(dw == 0, 1, dw), 0).astype(np.float32)
    ndvi = np.where(dv != 0, (nir - red) / np.where(dv == 0, 1, dv), 0).astype(np.float32)
    return np.concatenate([x, ndwi[None], ndvi[None]], 0), v


def feats_sub(t):
    z = np.load(DIST_DIR / f"{t}.npz")
    with rasterio.open(SAT / f"{t}_sat.tif") as s:
        b = s.read()[:9].astype(np.float32)
    dd = z["d"].astype(np.int16).astype(np.float32); dd[z["d"] == 255] = 65.0
    ndwi = np.where(z["ndwi_valid"], z["ndwi"], np.nan).astype(np.float32); ndvi = np.where(z["ndvi_valid"], z["ndvi"], np.nan).astype(np.float32)
    return np.concatenate([dd[None], ndwi[None], ndvi[None], b], 0)


t0 = time.time(); meta = dict(run_id=a.run_id, config=a.config, split=a.split, split_sha256=hashlib.sha256(open(sp_path, "rb").read()).hexdigest(), seed=a.seed,
                              sklearn=sklearn.__version__, numpy=np.__version__, n_jobs=a.jobs, script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
                              max_train_px_override=a.max_train_px, host=os.uname().nodename, max_depth=MD, min_samples_leaf=a.min_samples_leaf, sampling="proportional_random")
rng = np.random.default_rng(a.seed); Xs, ys = [], []
for t in tiles["train"]:
    F, v = feats_full(t); g = gt(t); m = v & (g != IGNORE_INDEX)
    if not m.any(): continue
    Xs.append(F[:, m].T.astype(np.float32)); ys.append(g[m].astype(np.int64))
X = np.concatenate(Xs, 0); y = np.concatenate(ys, 0); del Xs, ys
cnt = {c: int((y == c).sum()) for c in range(5)}
cap = a.max_train_px or MAXPX
if len(y) > cap:
    k = np.sort(rng.choice(len(y), cap, replace=False)); X, y = X[k], y[k]
classes = list(range(5))
meta.update(n_train_px=int(len(y)), train_class_counts={str(c): int((y == c).sum()) for c in range(5)}, source_class_counts={str(c): int(v) for c, v in cnt.items()},
            n_train_nan_rows=int(np.isnan(X).any(1).sum()), t_sample_s=round(time.time() - t0, 1))
print(f"[{a.run_id}] training sample {X.shape} NaN rows {meta['n_train_nan_rows']} ({meta['t_sample_s']}s)", flush=True)
t1 = time.time()
clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", max_features="sqrt", max_depth=MD, min_samples_leaf=a.min_samples_leaf, n_jobs=a.jobs, random_state=a.seed)
clf.fit(X, y); meta["t_fit_s"] = round(time.time() - t1, 1); del X, y
print(f"[{a.run_id}] fit {meta['t_fit_s']}s classes {clf.classes_.tolist()}", flush=True)
t2 = time.time(); RES = {}
for split_name in [x for x in a.eval.split(",") if x]:
    T = tiles[split_name]; cms = np.zeros((len(T), 5, 5), np.int64)
    keep = split_name == "test"
    if keep: pred = np.full((len(T), 256, 256), 255, np.uint8); proba = np.zeros((len(T), 5, 256, 256), np.float16)
    for k, t in enumerate(T):
        g = gt(t); F, v = feats_full(t); m = v & (g != IGNORE_INDEX)
        if not m.any(): continue
        Xt = F[:, m].T.astype(np.float32)
        if keep:
            pr = clf.predict_proba(Xt); p = clf.classes_[pr.argmax(1)]
            for ci, c in enumerate(clf.classes_): proba[k, c][m] = pr[:, ci].astype(np.float16)
            pred[k][m] = p.astype(np.uint8)
        else: p = clf.predict(Xt)
        np.add.at(cms[k], (g[m], p), 1)
    np.savez_compressed(rd / f"{split_name}_tile_cm.npz", cm=cms, tiles=np.array(T))
    if keep: np.savez_compressed(rd / "test_pred_uint8.npz", pred=pred, tiles=np.array(T)); np.save(rd / "test_proba_fp16.npy", proba)
    cm = cms.sum(0); iou = np.full(5, np.nan)
    for c in classes:
        tp = cm[c, c]; den = cm[c].sum() + cm[:, c].sum() - tp
        iou[c] = tp / den if den else np.nan
    sup = cm.sum(1)[1:5].astype(float)
    RES[split_name] = dict(sub_miou=float(np.nanmean(iou[1:5])), sub_fwiou=float(np.nansum(iou[1:5] * sup / max(sup.sum(), 1))), miou5=float(np.nanmean(iou)),
                           iou=[None if np.isnan(x) else float(x) for x in iou], n_eval_px=int(cm.sum()))
meta["t_pred_s"] = round(time.time() - t2, 1); test = RES.get("test", {})
fsha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
done = dict(meta, status="complete", eval=RES, t_total_s=round(time.time() - t0, 1), files={p.name: fsha(p) for p in rd.iterdir() if p.suffix in (".npz", ".npy")},
            finished=time.strftime("%Y-%m-%d %H:%M:%S"))
json.dump(done, open(rd / "RUN_COMPLETE.json", "w"), ensure_ascii=False, indent=1)
print(f"[{a.run_id}] done, total {done['t_total_s']}s", flush=True)
