# -*- coding: utf-8 -*-
"""Collect the article tables from the output of aggregate.py and add gt_conditions.csv and INDEX.csv (usage: paper_tables.py [TABLES_DIR])."""
import os, sys, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if len(sys.argv) > 1: TB = sys.argv[1]
else:
    import common as C; TB = f"{C.OUT_ROOT}/tables"
def rd(p): return list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else None
SUB = ["sand", "gravel", "mud", "rock"]
T4 = rd(f"{TB}/loro_scores.csv"); T6 = rd(f"{TB}/loro_oracle_operating.csv"); F4 = rd(f"{TB}/split_scores.csv"); F4O = rd(f"{TB}/split_operating_oracle.csv"); G = []
if T4 and T6:
    t4 = {(r["config"], r["scope"]): r for r in T4}; t6 = {(r["config"], r["condition"], r["scope"]): r for r in T6}
    for c, scope in dict.fromkeys((r["config"], r["scope"]) for r in T6):
        op, orc, ft = t6.get((c, "operating", scope)), t6.get((c, "oracle-gated", scope)), t4.get((c, scope))
        if c == "rf_substrate_only": ft = {k: "–" for k in ["miou5", "sub_miou"] + [f"iou_{x}" for x in SUB]}   # its 5 x 5 matrix covers target substrate rows only: no full-task score
        G.append(dict(protocol="LORO", config=c, group=(orc or op or {}).get("group", ""), scope=scope, n=10,
                      full_task_miou5=(ft or {}).get("miou5", ""), full_task_sub_miou=(ft or {}).get("sub_miou", ""),
                      operating_sub_miou=(op or {}).get("macro_iou", "–"), oracle_sub_miou=(orc or {}).get("macro_iou", ""),
                      **{f"full_task_iou_{k}": (ft or {}).get(f"iou_{k}", "") for k in SUB}, **{f"operating_iou_{k}": (op or {}).get(f"iou_{k}", "–") for k in SUB},
                      **{f"oracle_iou_{k}": (orc or {}).get(f"iou_{k}", "") for k in SUB},
                      note=("no five-class prediction (predicts target substrate pixels only): oracle-gated condition only" if c == "rf_substrate_only" else "")))
if F4 and F4O:
    f4 = {(r["split"], r["config"]): r for r in F4}
    for r in F4O:
        ft = f4.get((r["split"], r["config"]), {})
        G.append(dict(protocol=r["split"], config=r["config"], group="UNet++ R50", scope="pooled", n=10, full_task_miou5=ft.get("split_miou5", ""), full_task_sub_miou=ft.get("split_sub_miou", ""),
                      operating_sub_miou=r["operating_macro_iou"], oracle_sub_miou=r["oracle_macro_iou"], **{f"full_task_iou_{k}": ft.get(f"split_iou_{k}", "") for k in SUB},
                      **{f"operating_iou_{k}": r[f"operating_iou_{k}"] for k in SUB}, **{f"oracle_iou_{k}": r[f"oracle_iou_{k}"] for k in SUB}, note="10 splits (mean ± sample SD)"))
if G:
    keys = list(dict.fromkeys(k for r in G for k in r))
    with open(f"{TB}/gt_conditions.csv", "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(G)
CONTENT = {
    "loro_scores.csv": "LORO scores per configuration, pooled over the four held-out regions and per region, and the simple mean of the four folds",
    "loro_config_by_fold.csv": "substrate mIoU and five-class mIoU per configuration and held-out region",
    "loro_contrasts.csv": "contrasts between configurations with tile-level and 4 x 4 block-level bootstrap intervals",
    "loro_sensitivity.csv": "sensitivity settings S1-S4 minus their base configuration",
    "loro_config_fold_decomposition.csv": "sum-of-squares decomposition into configuration, fold, configuration x fold and seed",
    "loro_error_balance.csv": "omission, commission and confusion errors",
    "loro_boundary_budget.csv": "substrate-background error share with bootstrap intervals",
    "loro_confusion_pairs_by_region.csv": "sand-to-mud and mud-to-sand confusion by region",
    "loro_band_interior.csv": "errors in the waterline band (outside W, <= 2 px) and the interior",
    "loro_error_by_water_distance.csv": "errors by distance to the NDWI water mask W",
    "loro_commission_by_map_category.csv": "commission errors by raw legend code of the target-background pixels",
    "loro_oracle_operating.csv": "operating and oracle-gated conditions on the target substrate pixels",
    "loro_oracle_contrasts.csv": "contrasts in the oracle-gated condition",
    "loro_boundary_decomposition.csv": "full task, operating and oracle-gated substrate mIoU per configuration",
    "loro_distance_strata_recall.csv": "recall of the target substrate pixels by distance stratum",
    "loro_class_analysis_best.csv": "class analysis of the ResNet-50-UNet++ ImageNet configuration",
    "split_scores.csv": "scores on the comparison splits and of the LORO models on the same test tiles",
    "split_gap_vs_loro.csv": "gap between each split and LORO with bootstrap intervals",
    "split_pair_differences.csv": "differences of the gaps between split kinds",
    "split_within_init_contrasts.csv": "initialisation contrasts within each split kind",
    "split_gap_by_region.csv": "gap between each split and LORO by region",
    "split_operating_oracle.csv": "operating and oracle-gated conditions on the comparison splits",
    "split_block_west_sand_recovery.csv": "sand IoU and recall on the West (Taean) test tiles of the block splits",
    "gt_conditions.csv": "full task, operating and oracle-gated conditions in one table (LORO and comparison splits)",
}
IDX = []
for f in sorted(os.listdir(TB)):
    if not f.endswith(".csv") or f == "INDEX.csv": continue
    IDX.append(dict(file=f, rows=sum(1 for _ in open(f"{TB}/{f}", encoding="utf-8")) - 1,
                    content=CONTENT.get(f, "row-wise 5 x 5 confusion matrix of the configuration summed over seeds and held-out regions" if f.startswith("loro_confusion_") else "")))
with open(f"{TB}/INDEX.csv", "w", newline="", encoding="utf-8") as fh: w = csv.DictWriter(fh, ["file", "rows", "content"]); w.writeheader(); w.writerows(IDX)
print(f"gt_conditions rows {len(G)}; INDEX {len(IDX)} tables")
