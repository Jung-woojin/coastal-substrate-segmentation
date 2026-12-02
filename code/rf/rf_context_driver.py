import os as _ros, sys as _rsys
_rcd = _ros.path.dirname(_ros.path.abspath(__file__))
while not _ros.path.exists(_ros.path.join(_rcd, "runcfg.py")) and _rcd != "/": _rcd = _ros.path.dirname(_rcd)
_rsys.path.insert(0, _rcd); import runcfg as _RC
import os, sys, json, time, subprocess
from concurrent.futures import ThreadPoolExecutor
ST = f"{_RC.RUN_ROOT}/store/rf_context"; os.makedirs(ST, exist_ok=True)
PY = sys.executable; RF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rf_context.py"); LOG = f"{ST}/driver.log"
FOLDS = ["L_F1_west_taean", "L_F2_south_west", "L_F3_south_east", "L_F4_east"]
NPAR = int(os.environ.get("CTX_PAR", "2")); JOBS = int(os.environ.get("CTX_JOBS", "12"))
def log(m):
    with open(LOG, "a") as f: f.write(f"{time.strftime('%F %T')} {m}\n")
def run(rid, split, seed, depth, leaf, ev="test,val"):
    rd = f"{ST}/{rid}"
    if os.path.exists(f"{rd}/RUN_COMPLETE.json"): return rid, 0
    for att in (1, 2):
        os.makedirs(rd, exist_ok=True)
        cmd = [PY, "-u", RF, "--run-id", rid, "--split", split, "--seed", str(seed), "--run-dir", rd, "--jobs", str(JOBS), "--max-depth", str(depth), "--min-samples-leaf", str(leaf), "--eval", ev]
        with open(f"{rd}/stdout_attempt{att}.log", "w") as fo:
            rc = subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")).returncode
        log(f"{rid} attempt{att} rc={rc}")
        if rc == 0 and os.path.exists(f"{rd}/RUN_COMPLETE.json"): return rid, 0
    return rid, 1
DEPTHS = ["None", "32", "16"]; LEAVES = [1, 5, 20]
if __name__ == "__main__":
    log(f"start pid {os.getpid()} parallel {NPAR} × n_jobs {JOBS} (grid search)")
    g = [(f"{f}__rf_context__d{d}_l{l}__seed9101", f, 9101, d, l) for f in FOLDS for d in DEPTHS for l in LEAVES]
    with ThreadPoolExecutor(NPAR) as ex: R1 = list(ex.map(lambda a: run(*a), g))
    bad = [r for r, rc in R1 if rc]; log(f"stage 1 done: {len(g) - len(bad)}/{len(g)} complete, failed {bad}")
    sel = {}
    for f in FOLDS:
        cand = []
        for d in DEPTHS:
            for l in LEAVES:
                rid = f"{f}__rf_context__d{d}_l{l}__seed9101"; p = f"{ST}/{rid}/RUN_COMPLETE.json"
                if os.path.exists(p): cand.append((json.load(open(p))["eval"]["val"]["sub_miou"], l, -(10 ** 9 if d == "None" else int(d)), d, rid))
        cand.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True); best = cand[0]
        sel[f] = dict(max_depth=best[3], min_samples_leaf=best[1], run_id=best[4], val_sub_miou_all={c[4]: c[0] for c in cand})
        log(f"selected {f}: max_depth {best[3]}, min_samples_leaf {best[1]}")
    json.dump(dict(sel, dataset_id=_RC.DATASET_ID), open(f"{ST}/_selection.json", "w"), ensure_ascii=False, indent=1)
    for f in FOLDS:
        src = f"{ST}/{sel[f]['run_id']}"; dst = f"{ST}/{f}__rf_context__seed9101"
        if not os.path.exists(dst):
            os.makedirs(dst); [os.link(f"{src}/{x}", f"{dst}/{x}") for x in os.listdir(src) if os.path.isfile(f"{src}/{x}")]
    g2 = [(f"{f}__rf_context__seed{s}", f, s, sel[f]["max_depth"], sel[f]["min_samples_leaf"]) for f in FOLDS for s in range(9102, 9111)]
    with ThreadPoolExecutor(NPAR) as ex: R2 = list(ex.map(lambda a: run(*a, ev="test"), g2))
    bad2 = [r for r, rc in R2 if rc]; log(f"stage 2 done: {len(g2) - len(bad2)}/{len(g2)} complete, failed {bad2}")
    open(f"{ST}/CTX_DONE", "w").write(time.strftime('%F %T'))
