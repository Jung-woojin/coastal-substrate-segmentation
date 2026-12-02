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
ap.add_argument("--run-id", required=True); ap.add_argument("--config", required=True, choices=["rf_pixel", "rf_substrate_only"])
ap.add_argument("--split", required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--run-dir", required=True)
ap.add_argument("--jobs", type=int, default=24); ap.add_argument("--max-train-px", type=int, default=None, help="optional cap on the number of training pixels (not used)")
a = ap.parse_args()
rd = Path(a.run_dir); rd.mkdir(parents=True, exist_ok=True)
if (rd / "RUN_COMPLETE.json").exists(): print("already complete; exiting"); sys.exit(0)
sp_path = Path(_RC.split_json(a.split)); sp = json.load(open(sp_path)); assert sp["dataset_id"] == _RC.DATASET_ID
tiles = {k: sorted(sp["tiles"][k]) for k in ("train", "test")}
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
                              max_train_px_override=a.max_train_px, host=os.uname().nodename)
if a.config == "rf_pixel":
    rng = np.random.default_rng(a.seed); per = {c: [] for c in range(5)}
    for t in tiles["train"]:
        F, v = feats_full(t); g = gt(t); m = v & (g != IGNORE_INDEX)
        if not m.any(): continue
        X = F[:, m].T.astype(np.float32); y = g[m]
        for c in range(5):
            i = np.nonzero(y == c)[0]
            if i.size: per[c].append(X[i])
    cnt = {c: (sum(len(x) for x in per[c]) if per[c] else 0) for c in range(5)}; present = [c for c in range(5) if cnt[c] > 0]
    quota = (a.max_train_px or MAXPX) // len(present); Xs, ys = [], []
    for c in present:
        Z = np.concatenate(per[c], 0); per[c] = None
        if len(Z) > quota: Z = Z[rng.choice(len(Z), quota, replace=False)]
        Xs.append(Z); ys.append(np.full(len(Z), c, np.int64))
    X = np.concatenate(Xs, 0); y = np.concatenate(ys, 0); del Xs, ys
    classes = list(range(5))
else:
    Xs, ys = [], []
    for t in tiles["train"]:
        g = gt(t); sub = (g >= 1) & (g <= 4)
        if not sub.any(): continue
        Xs.append(feats_sub(t)[:, sub].T); ys.append(g[sub].astype(np.int64))
    X = np.concatenate(Xs, 0).astype(np.float32); y = np.concatenate(ys, 0); del Xs, ys
    if a.max_train_px and len(y) > a.max_train_px:
        k = np.random.default_rng(a.seed).choice(len(y), a.max_train_px, replace=False); X, y = X[k], y[k]
    cnt = {c: int((y == c).sum()) for c in range(5)}; classes = [1, 2, 3, 4]
meta.update(n_train_px=int(len(y)), train_class_counts={str(c): int((y == c).sum()) for c in range(5)}, source_class_counts={str(c): int(v) for c, v in cnt.items()},
            n_train_nan_rows=int(np.isnan(X).any(1).sum()), t_sample_s=round(time.time() - t0, 1))
print(f"[{a.run_id}] training sample {X.shape} NaN rows {meta['n_train_nan_rows']} ({meta['t_sample_s']}s)", flush=True)
t1 = time.time()
clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", max_features="sqrt", n_jobs=a.jobs, random_state=a.seed)
clf.fit(X, y); meta["t_fit_s"] = round(time.time() - t1, 1); del X, y
print(f"[{a.run_id}] fit {meta['t_fit_s']}s classes {clf.classes_.tolist()}", flush=True)
t2 = time.time(); T = tiles["test"]; nC = len(clf.classes_)
cms = np.zeros((len(T), 5, 5), np.int64); pred = np.full((len(T), 256, 256), 255, np.uint8); proba = np.zeros((len(T), 5, 256, 256), np.float16)
for k, t in enumerate(T):
    g = gt(t)
    if a.config == "rf_pixel":
        F, v = feats_full(t); m = v & (g != IGNORE_INDEX)
    else:
        F = feats_sub(t); m = (g >= 1) & (g <= 4)
    if not m.any(): continue
    Xt = F[:, m].T.astype(np.float32); p = clf.predict(Xt); pr = clf.predict_proba(Xt)
    np.add.at(cms[k], (g[m], p), 1); pred[k][m] = p.astype(np.uint8)
    for ci, c in enumerate(clf.classes_): proba[k, c][m] = pr[:, ci].astype(np.float16)
meta["t_pred_s"] = round(time.time() - t2, 1)
np.savez_compressed(rd / "test_tile_cm.npz", cm=cms, tiles=np.array(T)); np.savez_compressed(rd / "test_pred_uint8.npz", pred=pred, tiles=np.array(T))
np.save(rd / "test_proba_fp16.npy", proba)
cm = cms.sum(0); iou = np.full(5, np.nan)
for c in classes:
    tp = cm[c, c]; den = cm[c].sum() + cm[:, c].sum() - tp
    iou[c] = tp / den if den else np.nan
sup = cm.sum(1)[1:5].astype(float)
test = dict(sub_miou=float(np.nanmean(iou[1:5])), sub_fwiou=float(np.nansum(iou[1:5] * sup / max(sup.sum(), 1))),
            miou5=float(np.nanmean(iou)) if a.config == "rf_pixel" else None, iou=[None if np.isnan(x) else float(x) for x in iou], n_eval_px=int(cm.sum()))
fsha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
done = dict(meta, status="complete", test=test, t_total_s=round(time.time() - t0, 1), files={p.name: fsha(p) for p in rd.iterdir() if p.suffix in (".npz", ".npy")},
            finished=time.strftime("%Y-%m-%d %H:%M:%S"))
json.dump(done, open(rd / "RUN_COMPLETE.json", "w"), ensure_ascii=False, indent=1)
print(f"[{a.run_id}] done, evaluated pixels {test['n_eval_px']}, total {done['t_total_s']}s", flush=True)
