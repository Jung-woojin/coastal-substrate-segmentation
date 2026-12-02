# -*- coding: utf-8 -*-
"""Write the test outputs of finished random-forest runs in the layout that derive.py reads, without refitting (usage: rf_outputs.py --out-root <dir> <rf run dir> ...)."""
import os, sys, json, hashlib, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

FULL = ("rf_pixel", "rf_tuned", "rf_context")


def load_target(t):
    import rasterio
    with rasterio.open(f"{C.DS}/labels_raw/{t}_gt_watermasked.tif") as s: return C.label_target(s.read(1)).astype(np.int64)


def one(args):
    rd, out_root = Path(args[0]), Path(args[1]); rid = rd.name; od = out_root / rid
    if (od / "ARTIFACT_COMPLETE.json").exists() or not (rd / "RUN_COMPLETE.json").exists(): return None
    od.mkdir(parents=True, exist_ok=True); d = json.load(open(rd / "RUN_COMPLETE.json")); cfg = d["config"]
    assert cfg in FULL + ("rf_substrate_only",), cfg
    z = np.load(rd / "test_tile_cm.npz"); tiles = [str(t) for t in z["tiles"]]
    cm5 = z["cm"].astype(np.int64); pred = np.load(rd / "test_pred_uint8.npz")["pred"]
    cmo = np.zeros((len(tiles), 4, 4), np.int64); p4 = np.zeros_like(pred)
    if cfg in FULL: PB = np.load(rd / "test_proba_fp16.npy", mmap_mode="r")
    for i, t in enumerate(tiles):
        g = load_target(t); s = (g >= 1) & (g <= 4)
        s4 = (1 + np.asarray(PB[i], np.float32)[1:5].argmax(0)) if cfg in FULL else pred[i].astype(np.int64)
        if cfg == "rf_substrate_only": assert ((s4[s] >= 1) & (s4[s] <= 4)).all()
        cmo[i] = np.bincount((g[s] - 1) * 4 + (s4[s] - 1), minlength=16).reshape(4, 4); p4[i] = np.where(cfg in FULL, s4, pred[i]).astype(np.uint8)
    M = cm5.sum(0).astype(float); tp = np.diag(M); col = M.sum(0); row = M.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"): iou = np.where(row + col - tp > 0, tp / (row + col - tp), np.nan); prec = np.where(col > 0, tp / col, np.nan); rec = np.where(row > 0, tp / row, np.nan)
    if cfg == "rf_substrate_only": iou[0] = prec[0] = rec[0] = np.nan
    sup = row[1:5]; nn = lambda x: [None if np.isnan(v) else float(v) for v in x]
    stored = d.get("test") or (d.get("eval") or {}).get("test") or {}
    json.dump(dict(run_id=rid, config=cfg, split=d.get("split"), n_tiles=len(tiles), n_eval_px=int(M.sum()), n_sub_px=int(sup.sum()), sub_miou=float(np.nanmean(iou[1:5])),
                   miou5=(float(np.nanmean(iou)) if cfg in FULL else None), sub_fwiou=float(np.nansum(iou[1:5] * sup / sup.sum())), iou=nn(iou), prec=nn(prec), rec=nn(rec),
                   stored_sub_miou=stored.get("sub_miou")), open(od / "metrics.json", "w"), indent=1)
    np.savez_compressed(od / "tile_cm.npz", cm=cm5, tiles=np.array(tiles)); np.savez_compressed(od / "tile_oracle_cm.npz", cm=cmo, tiles=np.array(tiles))
    np.savez_compressed(od / ("pred5.npz" if cfg in FULL else "pred_sub.npz"), pred=pred, tiles=np.array(tiles)); np.savez_compressed(od / "pred4.npz", pred=p4, tiles=np.array(tiles))
    fsha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    json.dump(dict(run_id=rid, files={p.name: fsha(p) for p in od.iterdir() if p.name != "ARTIFACT_COMPLETE.json"}), open(od / "ARTIFACT_COMPLETE.json", "w"), indent=1)
    return rid


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out-root", required=True); ap.add_argument("--nproc", type=int, default=8); ap.add_argument("run_dirs", nargs="+")
    a = ap.parse_args()
    with ProcessPoolExecutor(a.nproc) as ex: done = [r for r in ex.map(one, [(r, a.out_root) for r in a.run_dirs]) if r]
    print("written", len(done), "| complete", sum((Path(a.out_root) / Path(r).name / "ARTIFACT_COMPLETE.json").exists() for r in a.run_dirs), "/", len(a.run_dirs))
