# -*- coding: utf-8 -*-
"""Write results/ (README.md, runs.csv, tile_confusion/) from the per-run matrices of derive.py (usage: repo_results.py <output folder>)."""
import os, sys, csv, io, gzip, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
CW = C.CW
OUT = sys.argv[1]; os.makedirs(f"{OUT}/tile_confusion", exist_ok=True)
DER = C.DER; S10 = C.S10
FOLDS = C.FOLDS4
MODEL10 = ["r50_upp_imagenet", "r50_upp_ssl4eo", "r50_upp_random", "r50_dlv3p_imagenet", "r50_dlv3p_ssl4eo", "r50_dlv3p_random", "cnxt_dlv3p_imagenet", "cnxt_dlv3p_random", "segf_b2_imagenet", "segf_b2_random"]
SENS = ["s1_r50_upp_random_enclr_x5", "s2_r50_upp_imagenet_enclr_x0.1", "s3_r50_upp_ssl4eo_enclr_x0.1", "s4_r50_upp_ssl4eo_reflectance"]
RF4 = C.RF4
UPP = MODEL10[:3]; NM = C.NM
PUBC = lambda b: b if b.startswith("rf") else f"{b}_{CW}"      # model configurations carry the class-weight suffix of code/training/train.py
def MODEL(b):
    b = re.sub(r"^s\d_", "", b)
    if b.startswith("r50_upp"): return "ResNet-50–UNet++"
    if b.startswith("r50_dlv3p"): return "ResNet-50–DeepLabv3+"
    if b.startswith("cnxt"): return "ConvNeXt-T–DeepLabv3+"
    if b.startswith("segf"): return "MiT-B2–SegFormer"
    return {"rf_pixel": "Pixel-wise RF", "rf_tuned": "Tuned RF", "rf_context": "Context RF", "rf_substrate_only": "Substrate-only RF"}[b]
def INIT(b): return "" if b.startswith("rf") else ("ImageNet" if "imagenet" in b else "SSL4EO" if "ssl4eo" in b else "Scratch")
def SETTING(b): return {"s1": "encoder learning rate x 5", "s2": "encoder learning rate x 0.1", "s3": "encoder learning rate x 0.1", "s4": "reflectance input"}.get(b[:2], "") if re.match(r"s\d_", b) else ""
REGN = C.PUB4
JOBS = [("loro", f, b, PUBC(b), s) for b in MODEL10 + SENS for f in FOLDS for s in S10] + [("loro", f, b, b, s) for b in RF4 for f in FOLDS for s in S10]
JOBS += [(k, f"{k}_s{s}", b, PUBC(b), s) for k in ("random", "random_sizematched", "block") for b in UPP for s in S10]
def m5(M):
    M = M.astype(float); tp = np.diag(M); den = M.sum(0) + M.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"): return np.where(den > 0, tp / den, np.nan)
def fmt(x): return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.4f}"
RUNS = []; TC = {}
for prot, tsn, b, cfg, s in JOBS:
    with np.load(f"{DER}/{tsn}__{cfg}__seed{s}.npz") as zf: z = {k: zf[k] for k in zf.files}
    tiles = [str(t) for t in z["tiles"]]; pub = f"{tsn}__{PUBC(b)}__seed{s}"
    row = dict(run_id=pub, protocol=prot, configuration=PUBC(b), model=MODEL(b), initialization=INIT(b), setting=SETTING(b), split=tsn, training_code_split_name=tsn,
               held_out_region=REGN.get(tsn, ""), seed=s, n_test_tiles=len(tiles))
    if b == "rf_substrate_only":
        O = z["oracle"].reshape(-1, 4, 4).sum(0).astype(float); tp = np.diag(O); den = O.sum(0) + O.sum(1) - tp; iou = tp / np.where(den > 0, den, np.nan)
        row.update(substrate_miou=fmt(np.nanmean(iou)), miou_5class="", iou_background="", **{f"iou_{n}": fmt(iou[k]) for k, n in enumerate(NM[1:])})
        cmr = z["cm_art"].reshape(-1, 25)
    else:
        iou = m5(z["cm_raw"].reshape(-1, 5, 5).sum(0))
        row.update({"substrate_miou": fmt(np.nanmean(iou[1:5])), "miou_5class": fmt(np.nanmean(iou)), **{f"iou_{n}": fmt(iou[k]) for k, n in enumerate(NM)}})
        cmr = z["cm_raw"].reshape(-1, 25)
    RUNS.append(row)
    for i, t in enumerate(tiles): TC.setdefault((prot, PUBC(b)), []).append([pub, t] + [int(x) for x in cmr[i]])
cols = ["run_id", "protocol", "configuration", "model", "initialization", "setting", "split", "training_code_split_name", "held_out_region", "seed", "n_test_tiles",
        "substrate_miou", "miou_5class", "iou_background", "iou_sand", "iou_gravel", "iou_mud", "iou_rock"]
RUNS.sort(key=lambda r: r["run_id"]); assert len({r["run_id"] for r in RUNS}) == len(RUNS)
with open(f"{OUT}/runs.csv", "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(RUNS)
hdr = ["run_id", "tile"] + [f"t{i}_p{j}" for i in range(5) for j in range(5)]
for (prot, c), rows in sorted(TC.items()):
    os.makedirs(f"{OUT}/tile_confusion/{prot}", exist_ok=True); b_ = io.StringIO(); w = csv.writer(b_, lineterminator="\n"); w.writerow(hdr); w.writerows(sorted(rows, key=lambda x: (x[0], x[1])))
    with open(f"{OUT}/tile_confusion/{prot}/{c}.csv.gz", "wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as g: g.write(b_.getvalue().encode("utf-8"))
npr = {p: sum(1 for r in RUNS if r["protocol"] == p) for p in ("loro", "random", "random_sizematched", "block")}
open(f"{OUT}/README.md", "w", encoding="utf-8").write(f"""# Results

Per-run results of the configurations used in the article. Configuration names are the names accepted by `code/training/train.py` and the random-forest code (see `code/README.md`); the model, initialization and setting columns give the names used in the article.

The folder holds, for every run:

- the identity of the run: configuration, split (`training_code_split_name`), held-out region, seed;
- the per-tile 5 × 5 confusion matrices of the test tiles (rows = target, columns = prediction; background, sand, gravel, mud, rock) of the model output;
- the scores computed from them: substrate mIoU, five-class mIoU and the class IoU.

Covered: the leave-one-region-out (LORO) runs (four region folds × ten seeds) of the ten model configurations, the four sensitivity settings of ResNet-50–UNet++ and the four random forests, and the ten random, ten size-matched random and ten block splits of the three ResNet-50–UNet++ initializations.

## Files

| File | Content |
|---|---|
| `runs.csv` | One row per run ({len(RUNS):,} runs): identity of the run and its scores. |
| `tile_confusion/<protocol>/<configuration>.csv.gz` | One row per run and test tile: `run_id`, `tile`, then `tI_pJ`, the pixel counts with target class I and predicted class J (0 background, 1 sand, 2 gravel, 3 mud, 4 rock). |

`protocol` is `loro` (the four region folds, {npr['loro']:,} runs), `random` ({npr['random']} runs), `random_sizematched` ({npr['random_sizematched']} runs) or `block` ({npr['block']} runs). `split` is the file name in `dataset/splits/` and `training_code_split_name` the split name used by the code. `run_id` is `<training_code_split_name>__<configuration>__seed<seed>`.

Scores are percentages with four decimals, computed from the sum of the run's tile matrices: the IoU of a class is TP / (TP + FP + FN), substrate mIoU is the mean IoU of sand, gravel, mud and rock, and five-class mIoU the mean over all five classes. The model matrices are those written by the training run from its best checkpoint (full-precision forward pass on the test tiles). The substrate-only random forest scores substrate pixels only; its five-class and background columns are empty.
""")
print(len(RUNS), npr, len(TC))
