"""Split files of the tile grid with the rules and seeds of code/pipeline/make_splits.py (usage: f4_splits.py <OUT> <BUFFER_KM> <DATASET_ID>)."""
import os, sys, csv, json, hashlib, importlib.util, re
import build_paths as BP
sys.dont_write_bytecode = True
OUT, BKM, DSID = sys.argv[1], float(sys.argv[2]), sys.argv[3]
sp = importlib.util.spec_from_file_location("ms", f"{BP.PIPELINE}/make_splits.py"); MS = importlib.util.module_from_spec(sp); sp.loader.exec_module(MS)
FOLD_OF = {nm: fid for fid, nm, _ in MS.FOLDS}
T = list(csv.DictReader(open(os.environ.get("TILES_CSV", f"{BP.BUILD_ROOT}/grid_final/tiles_final.csv"), encoding="utf-8-sig")))
tiles = sorted(r["tile_id"] for r in T); reg = {r["tile_id"]: FOLD_OF[r["region"]] for r in T}
rc = {r["tile_id"]: (int(r["row"]), int(r["col"])) for r in T}; ctr = {r["tile_id"]: (float(r["ulx"]) + 1280.0, float(r["uly"]) - 1280.0) for r in T}
N = len(tiles); NT = int(round(0.2 * N)); NV = int(round(0.2 * (N - NT)))
assert (int(round(0.2 * 743)), int(round(0.2 * (743 - 149)))) == (MS.N_TEST, MS.N_VAL), "constants of make_splits.py differ from the 20 % rule"
MS.N_TEST, MS.N_VAL, MS.BUFFER_KM = NT, NV, BKM
gen = {fid: v for fid, v in MS.loro(tiles, reg, ctr).items()}
bl = MS.block_splits(tiles, reg, rc, n_test=NT, n_val=NV)
gen.update({f"random/{k}": v for k, v in MS.random_splits(tiles, n_test=NT, n_val=NV).items()})
gen.update({f"block/{k}": v for k, v in bl.items()})
gen.update({f"random_sizematched/{k}": v for k, v in MS.sizematched_splits(tiles, bl, n_test=NT, n_val=NV).items()})
MS.check(tiles, gen)
os.makedirs(OUT, exist_ok=True); rep = dict(n_tiles=N, n_test=NT, n_val=NV, buffer_km=BKM, dataset_id=DSID, seeds=list(MS.SEEDS), n_splits=len(gen), files={})
for name, parts in gen.items():
    p = os.path.join(OUT, name + ".json"); os.makedirs(os.path.dirname(p), exist_ok=True)
    ref = json.load(open(os.path.join(os.environ.get("SPLIT_TEMPLATES", f"{BP.REPO}/dataset/splits"), f"{name}.json")))
    nm = os.path.basename(name); rule = ref["rule"]
    if name.startswith("random_sizematched/"):
        nb = len(gen[f"block/block_s{nm.split('_s')[-1]}"]["train"])
        rule = re.sub(r"the first \d+ training tiles", f"the first {nb} training tiles", rule); rule = re.sub(r"\(\d+ = number", f"({nb} = number", rule)
        assert nb == len(parts["train"]), (nm, nb, len(parts["train"]))
    d = dict(name=nm, **({"region": ref["region"]} if "region" in ref else {}), dataset_id=DSID, **({"seed": ref["seed"]} if "seed" in ref else {}), rule=rule,
             **({"buffer_km": BKM} if "buffer_km" in ref else {}), training_code_split_name=nm, counts={k: len(v) for k, v in parts.items()}, tiles=parts)
    json.dump(d, open(p, "w"), indent=1); rep["files"][name] = dict(sha256=hashlib.sha256(open(p, "rb").read()).hexdigest(), **{k: len(v) for k, v in parts.items()})
json.dump(rep, open(os.path.join(OUT, "splits_report.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in rep.items() if k != "files"}), {n: rep["files"][n] for n in list(rep["files"])[:4]})
