import os, sys, json, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rf_context as ctx_rf
import runcfg as C
import csv
TILES = sorted(r["tile_id"] for r in csv.DictReader(open(f"{C.DATASET_ROOT}/metadata/tiles.csv", encoding="utf-8")))
if __name__ == "__main__":
    t0 = time.time(); print(f"[run] dataset_id={C.DATASET_ID} FC={ctx_rf.FC} DIST_DIR={ctx_rf.DIST_DIR} SAT={ctx_rf.SAT} n={len(TILES)}", flush=True)
    with Pool(int(os.environ.get("NPROC", "48"))) as p: p.map(ctx_rf.build_feats, TILES, chunksize=4)
    n = sum((ctx_rf.FC / f"{t}.npy").exists() and (ctx_rf.FC / f"{t}_valid.npy").exists() for t in TILES)
    print(f"done {n}/{len(TILES)} tiles in {time.time() - t0:.0f}s", flush=True)
