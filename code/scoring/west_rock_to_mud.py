# -*- coding: utf-8 -*-
"""West (Taean) held-out region: target rock predicted as mud among rock predicted as a substrate, and rock predicted as background."""
import os, sys, csv
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
CW = C.CW; DER = C.DER; TB = f"{C.OUT_ROOT}/tables"; S10 = C.S10; os.makedirs(TB, exist_ok=True)
MODEL10 = [f"r50_upp_imagenet_{CW}", f"r50_upp_ssl4eo_{CW}", f"r50_upp_random_{CW}", f"r50_dlv3p_imagenet_{CW}", f"r50_dlv3p_ssl4eo_{CW}", f"r50_dlv3p_random_{CW}",
           f"cnxt_dlv3p_imagenet_{CW}", f"cnxt_dlv3p_random_{CW}", f"segf_b2_imagenet_{CW}", f"segf_b2_random_{CW}"]
RF4 = ["rf_pixel", "rf_tuned", "rf_context", "rf_substrate_only"]
def cm(cfg, fold, s, key="cm_raw"):
    with np.load(f"{DER}/{fold}__{cfg}__seed{s}.npz") as z:
        if cfg == "rf_substrate_only":                                     # target substrate 4 x predicted substrate 4 -> substrate cells of a 5 x 5 matrix
            M = np.zeros((5, 5), np.int64); M[1:, 1:] = z["oracle"].reshape(-1, 4, 4).sum(0); return M
        return z[key].reshape(-1, 5, 5).sum(0).astype(np.int64)
def ms(v): v = np.asarray(v, float); return f"{np.nanmean(v):.2f} ± {np.nanstd(v, ddof=1):.2f}"
RM = []
for c in MODEL10 + RF4:
    v_mud, v_bg, n_sub = [], [], []
    for s in S10:
        M = cm(c, "L_F1_west_taean", s); r = M[4].astype(float); sub = r[1:5].sum()
        v_mud.append(100 * r[3] / sub); v_bg.append(100 * r[0] / r.sum() if c != "rf_substrate_only" else np.nan); n_sub.append(sub)
    RM.append(dict(config=c, basis="target rock predicted as a substrate (predicted sand, gravel, mud or rock)", rock_to_mud_pct_of_substrate_pred=ms(v_mud),
                   rock_to_background_pct_of_gt_rock=("" if c == "rf_substrate_only" else ms(v_bg)), substrate_pred_rock_px_mean=round(float(np.mean(n_sub)), 1),
                   gt_rock_px=int(cm(c, "L_F1_west_taean", 9101)[4].sum())))
with open(f"{TB}/loro_west_rock_to_mud.csv", "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, fieldnames=list(RM[0])); w.writeheader(); w.writerows(RM)
for r in RM: print(r["config"], r["rock_to_mud_pct_of_substrate_pred"], r["rock_to_background_pct_of_gt_rock"])
