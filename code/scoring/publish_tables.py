# -*- coding: utf-8 -*-
"""Copy the article tables to results/tables/ with the article labels; numbers and identifiers are kept (usage: publish_tables.py <tables dir> <output dir>)."""
import os, sys, csv, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
TABLES = [  # file: what it supports in the article
    "loro_scores.csv", "loro_config_by_fold.csv", "split_scores.csv", "split_gap_vs_loro.csv", "split_pair_differences.csv",
    "loro_contrasts.csv", "split_within_init_contrasts.csv", "gt_conditions.csv", "loro_config_fold_decomposition.csv",
    "loro_confusion_pairs_by_region.csv", "loro_west_rock_to_mud.csv", "split_block_west_sand_recovery.csv", "loro_sensitivity.csv",
    "loro_error_balance.csv", "loro_boundary_budget.csv", "loro_commission_by_map_category.csv", "loro_oracle_contrasts.csv",
    "loro_confusion_r50_upp_imagenet_W0.csv"]
R50U, R50D, CNXD, SEGF = "ResNet-50–UNet++", "ResNet-50–DeepLabv3+", "ConvNeXt-T–DeepLabv3+", "MiT-B2–SegFormer"
LABELS = {
    "(a) tile": "tile", "(b) 4x4 block": "4x4 block",
    "UNet++ R50": R50U, "DeepLabv3+ R50": R50D, "DeepLabv3+ ConvNeXt-T": CNXD, "SegFormer MiT-B2": SEGF,
    "UNet++ 3 (Holm family)": f"{R50U}, three initialisations (Holm family)",
    "UNet++ initialisation (Holm)": f"{R50U} initialisation (Holm)", "DeepLabv3+ R50 initialisation": f"{R50D} initialisation",
    "other encoders initialisation": f"{CNXD} and {SEGF} initialisation",
    "UNet++ ImageNet − Scratch": f"{R50U}: ImageNet − Scratch", "UNet++ SSL4EO − Scratch": f"{R50U}: SSL4EO − Scratch", "UNet++ SSL4EO − ImageNet": f"{R50U}: SSL4EO − ImageNet",
    "DeepLabv3+ R50 ImageNet − Scratch": f"{R50D}: ImageNet − Scratch", "DeepLabv3+ R50 SSL4EO − Scratch": f"{R50D}: SSL4EO − Scratch", "DeepLabv3+ R50 SSL4EO − ImageNet": f"{R50D}: SSL4EO − ImageNet",
    "ConvNeXt-T ImageNet − Scratch": f"{CNXD}: ImageNet − Scratch", "SegFormer ImageNet − Scratch": f"{SEGF}: ImageNet − Scratch",
    "DeepLabv3+ R50 − UNet++": f"{R50D} − {R50U}", "ConvNeXt-T − R50 (DeepLabv3+)": f"{CNXD} − {R50D}", "SegFormer − UNet++": f"{SEGF} − {R50U}",
    "UNet++ SSL4EO(oracle) − ImageNet(oracle)": f"{R50U}: SSL4EO (oracle) − ImageNet (oracle)",
    "representative configuration fixed (UNet++ ImageNet)": f"representative configuration fixed ({R50U} ImageNet)",
    "UNet++ 3": f"{R50U} (3 configurations)", "UNet++ 3 (5 classes)": f"{R50U} (3 configurations, 5 classes)",
    "models 10": "all models (10 configurations)", "models 10 (5 classes)": "all models (10 configurations, 5 classes)",
}
HANGUL = re.compile("[\\u1100-\\u11ff\\u3130-\\u318f\\uac00-\\ud7a3]")


def publish(src, out):
    os.makedirs(out, exist_ok=True); changed = {}
    for f in TABLES:
        rows = list(csv.reader(open(f"{src}/{f}", encoding="utf-8", newline="")))
        assert "score" not in rows[0], f
        for r in rows[1:]:
            for j, v in enumerate(r):
                if v in LABELS: changed[(f, rows[0][j], v)] = LABELS[v]; r[j] = LABELS[v]
        for r in rows:
            for v in r: assert not HANGUL.search(v), (f, v)
        with open(f"{out}/{f}", "w", encoding="utf-8", newline="") as fh: csv.writer(fh).writerows(rows)
    removed = sorted(x for x in os.listdir(out) if x.endswith(".csv") and x not in TABLES)
    for x in removed: os.remove(f"{out}/{x}")
    return changed, removed


if __name__ == "__main__":
    if len(sys.argv) > 2: src, out = sys.argv[1], sys.argv[2]
    else:
        import common as C; src, out = f"{C.OUT_ROOT}/tables", "results/tables"
    changed, removed = publish(src, out)
    for (f, col, v), n in sorted(changed.items()): print(f"{f} [{col}] {v!r} -> {n!r}")
    print(f"published {len(TABLES)} tables to {out}; removed {removed}")
