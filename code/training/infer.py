"""Re-run the best checkpoint of a finished run on the test tiles and compare with its stored test_tile_cm.npz (exit code 3 if they differ)."""
import os as _ros, sys as _rsys
_rcd = _ros.path.dirname(_ros.path.abspath(__file__))
while not _ros.path.exists(_ros.path.join(_rcd, "runcfg.py")) and _rcd != "/": _rcd = _ros.path.dirname(_rcd)
_rsys.path.insert(0, _rcd); import runcfg as _RC
import os, sys, json, csv, hashlib, argparse, shutil, importlib.util
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
O = Path(__file__).resolve().parent; DS = Path(_RC.DATASET_ROOT)
ap = argparse.ArgumentParser(); ap.add_argument("--run-id", required=True); ap.add_argument("--ckpt-dir", required=True); ap.add_argument("--config", required=True)
ap.add_argument("--split", required=True); ap.add_argument("--out-dir", required=True); ap.add_argument("--trainer", required=True); a = ap.parse_args()
sys.argv = ["x"]; spec = importlib.util.spec_from_file_location("tv", O / a.trainer); tv = importlib.util.module_from_spec(spec); spec.loader.exec_module(tv)
from dataset_aug import CoastSegDatasetAug
T = tv.T; NC = tv.NC
opts = tv.CONFIG_OPTS.get(a.config, {}); refl = opts.get("input_norm") == "reflectance"
od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
if (od / "ARTIFACT_COMPLETE.json").exists(): print("already complete"); sys.exit(0)
sp = json.load(open(_RC.split_json(a.split))); assert sp["dataset_id"] == _RC.DATASET_ID; tiles = sorted(sp["tiles"]["test"])
ck = torch.load(Path(a.ckpt_dir) / "best.pth", map_location="cpu", weights_only=False)
model = tv.build(a.config); model.load_state_dict(ck["model_state"]); dev = torch.device("cuda"); model = model.to(dev).eval()
d = CoastSegDatasetAug(str(DS / "images"), str(DS / "labels_raw"), mean=(None if refl else ck["mean"]), std=(None if refl else ck["std"]), augment=False, img_size=T.IMG_SIZE,
                       cutmix_prob=0.3, grid_distortion_prob=0.3, gravel_paste_prob=0.0, label_smooth_size=0, merge_gravel_rock=False)
d.img_paths = [DS / "images" / f"{t}_sat.tif" for t in tiles]; d.lab_paths = [DS / "labels_raw" / f"{t}_gt_watermasked.tif" for t in tiles]
L = DataLoader(d, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)
cm5, cmo, p5, p4 = [], [], [], []
with torch.inference_mode():
    for imgs, labs in L:
        out = model(imgs.to(dev)); out = out[0] if isinstance(out, (tuple, list)) else out
        pr = out.argmax(1).cpu().numpy().astype(np.int64); s4 = (1 + out[:, 1:5].argmax(1)).cpu().numpy().astype(np.int64); g = labs.numpy().astype(np.int64)
        for b in range(g.shape[0]):
            v = g[b] >= 0; cm5.append(np.bincount(g[b][v] * NC + pr[b][v], minlength=NC * NC).reshape(NC, NC))
            s = (g[b] >= 1) & (g[b] <= 4); cmo.append(np.bincount((g[b][s] - 1) * 4 + (s4[b][s] - 1), minlength=16).reshape(4, 4))
            p5.append(pr[b].astype(np.uint8)); p4.append(s4[b].astype(np.uint8))
cm5 = np.stack(cm5); cmo = np.stack(cmo); assert len(cm5) == len(tiles)
zs = np.load(Path(a.ckpt_dir) / "test_tile_cm.npz"); assert [str(t) for t in zs["tiles"]] == tiles, "tile order differs from the stored test_tile_cm"
sc = zs["cm"].reshape(cm5.shape).astype(np.int64); absdiff = int(np.abs(sc - cm5).sum()); teq = int((np.abs(sc - cm5).reshape(len(tiles), -1).sum(1) == 0).sum())
M = cm5.sum(0).astype(float); tp = np.diag(M); col = M.sum(0); row = M.sum(1)
with np.errstate(invalid="ignore", divide="ignore"):
    iou = np.where(row + col - tp > 0, tp / (row + col - tp), np.nan); prec = np.where(col > 0, tp / col, np.nan); rec = np.where(row > 0, tp / row, np.nan)
sup = row[1:5]; nan2none = lambda x: [None if np.isnan(v) else float(v) for v in x]
met = dict(run_id=a.run_id, config=a.config, split=a.split, n_tiles=len(tiles), n_eval_px=int(M.sum()), n_sub_px=int(sup.sum()),
           sub_miou=float(np.nanmean(iou[1:5])), miou5=float(np.nanmean(iou)), sub_fwiou=float(np.nansum(iou[1:5] * sup / sup.sum())), iou=nan2none(iou), prec=nan2none(prec), rec=nan2none(rec),
           ckpt_epoch=int(ck["epoch"]), best_sha256=hashlib.sha256(open(Path(a.ckpt_dir) / "best.pth", "rb").read()).hexdigest(), infer_script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
           trainer=a.trainer, trainer_sha256=hashlib.sha256(open(O / a.trainer, "rb").read()).hexdigest(), input_norm=("reflectance" if refl else "zscore"),
           stored_cm_absdiff=absdiff, stored_cm_tiles_equal=teq)
json.dump(met, open(od / "metrics.json", "w"), indent=1)
np.savez_compressed(od / "tile_cm.npz", cm=cm5, tiles=np.array(tiles)); np.savez_compressed(od / "tile_oracle_cm.npz", cm=cmo, tiles=np.array(tiles))
np.savez_compressed(od / "pred5.npz", pred=np.stack(p5), tiles=np.array(tiles)); np.savez_compressed(od / "pred4.npz", pred=np.stack(p4), tiles=np.array(tiles))
shutil.copy2(Path(a.ckpt_dir) / "train_log.csv", od / "train_log.csv")
Lg = list(csv.DictReader(open(od / "train_log.csv")))
json.dump(dict(best_epoch=int(Lg[-1]["best_epoch"]), stop_epoch=int(Lg[-1]["epoch"]), val_sub_miou_by_epoch=[float(r["val_sub_miou"]) for r in Lg],
               train_loss_all_finite=all(np.isfinite(float(r["train_loss"])) for r in Lg), n_skip_total=sum(int(r.get("n_skip") or 0) for r in Lg)), open(od / "train_summary.json", "w"))
fsha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if absdiff:
    json.dump(dict(run_id=a.run_id, stored_cm_absdiff=absdiff, stored_cm_tiles_equal=teq, n_tiles=len(tiles)), open(od / "ARTIFACT_MISMATCH.json", "w"), indent=1)
    print(f"[{a.run_id}] differs from the stored confusion matrices: sum of absolute cell differences {absdiff}, identical tiles {teq}/{len(tiles)}", flush=True); sys.exit(3)
json.dump(dict(run_id=a.run_id, files={p.name: fsha(p) for p in od.iterdir() if p.name != "ARTIFACT_COMPLETE.json"}), open(od / "ARTIFACT_COMPLETE.json", "w"), indent=1)
print(f"[{a.run_id}] outputs complete | identical to the stored confusion matrices on {teq}/{len(tiles)} tiles", flush=True)
