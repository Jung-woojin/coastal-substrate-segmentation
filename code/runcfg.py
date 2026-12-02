import glob, json, os, sys
DATASET_ROOT = os.environ["DATASET_ROOT"].rstrip("/"); CACHE_ROOT = os.environ["CACHE_ROOT"].rstrip("/")
RUN_ROOT = os.environ.get("RUN_ROOT", os.path.dirname(CACHE_ROOT)).rstrip("/")
DATASET_ID = os.environ.get("DATASET_ID") or json.load(open(f"{DATASET_ROOT}/splits/L_F1_west_taean.json"))["dataset_id"]
CACHES = {"stats_cache", "dist_to_water", "ctx_feats"}
def guard_dir(d, create=True):
    m = os.path.join(d, "_dataset_id.json")
    if os.path.exists(m):
        got = json.load(open(m)).get("dataset_id")
        if got != DATASET_ID: raise RuntimeError(f"cache {d}: dataset_id {got} != current {DATASET_ID}")
    elif os.path.isdir(d) and any(f != "_dataset_id.json" for _r, _ds, fs in os.walk(d, followlinks=True) for f in fs):
        raise RuntimeError(f"cache {d}: has content but no dataset_id marker; it may belong to another dataset, stopping")
    elif create:
        os.makedirs(d, exist_ok=True); tmp = f"{m}.{os.getpid()}.tmp"; json.dump(dict(dataset_id=DATASET_ID, dataset_root=DATASET_ROOT), open(tmp, "w")); os.replace(tmp, m)
def check_json(obj, where=""):
    got = obj.get("dataset_id") if isinstance(obj, dict) else None
    if got != DATASET_ID: raise RuntimeError(f"cache {where}: dataset_id {got} != current {DATASET_ID}")
    return obj
def split_json(name):
    for p in sorted(glob.glob(f"{DATASET_ROOT}/splits/**/*.json", recursive=True)):
        if json.load(open(p)).get("training_code_split_name") == name: return p
    raise FileNotFoundError(f"no split with training_code_split_name {name} under {DATASET_ROOT}/splits")
def split_names():
    return sorted({n for p in glob.glob(f"{DATASET_ROOT}/splits/**/*.json", recursive=True) for n in [json.load(open(p)).get("training_code_split_name")] if n})


for _c in sorted(CACHES): guard_dir(f"{CACHE_ROOT}/{_c}")
sys.stderr.write(f"[run] dataset_id={DATASET_ID} DATASET_ROOT={DATASET_ROOT} CACHE_ROOT={CACHE_ROOT} argv0={sys.argv[0] if sys.argv else ''}\n")
