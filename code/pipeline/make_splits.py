"""Regenerate dataset/splits from dataset/metadata/tiles.csv with the split rules of the article and compare them with the released files."""
import argparse, collections, csv, json, os
import numpy as np
SEEDS = range(9101, 9111)
N_TEST, N_VAL = 149, 119            # 20% of 743, then 20% of the 594 non-test tiles (rounded)
FOLDS = [("L_F1_west_taean", "West (Taean)", "west_taean"), ("L_F2_south_west", "South-West", "south_west"),
         ("L_F3_south_east", "South-East", "south_east"), ("L_F4_east", "East", "east")]
def load(repo):
    T = list(csv.DictReader(open(os.path.join(repo, "dataset/metadata/tiles.csv"), encoding="utf-8")))
    reg = {r["tile_id"]: r["fold"] for r in T}; rc = {r["tile_id"]: (int(r["row"]), int(r["col"])) for r in T}
    ctr = {r["tile_id"]: (float(r["ulx"]) + 1280.0, float(r["uly"]) - 1280.0) for r in T}       # tile centre (m, EPSG:32652)
    return sorted(reg), reg, rc, ctr
BUFFER_KM = 10.24
def buffer_of(tiles, test, ctr, km=None):
    km = BUFFER_KM if km is None else km
    te = np.array([ctr[t] for t in tiles if t in test]); out = set()
    for t in tiles:
        if t in test: continue
        if np.sqrt(((te - np.array(ctr[t])) ** 2).sum(1)).min() / 1000.0 < km: out.add(t)
    return out
def loro(tiles, reg, ctr):
    out = {}
    for fid, _, _ in FOLDS:
        a = {t: ("test" if reg[t] == fid else "train") for t in tiles}
        for f2, _, _ in FOLDS:
            if f2 == fid: continue
            idx = [t for t in tiles if reg[t] == f2]; order = [idx[i] for i in np.argsort(-np.array([ctr[t][1] for t in idx]), kind="stable")]
            for t in order[:int(round(len(order) * 0.2))]: a[t] = "val"
        test = {t for t in tiles if a[t] == "test"}
        for t in buffer_of(tiles, test, ctr): a[t] = "buffer"
        out[fid] = {p: sorted(t for t in tiles if a[t] == p) for p in ("train", "val", "buffer", "test")}
    return out
def perm(tiles, s): return [tiles[i] for i in np.random.default_rng(s).permutation(len(tiles))]
def random_splits(tiles, n_test=N_TEST, n_val=N_VAL):
    out = {}
    for s in SEEDS:
        p = perm(tiles, s)
        out[f"random_s{s}"] = dict(test=sorted(p[:n_test]), val=sorted(p[n_test:n_test + n_val]), train=sorted(p[n_test + n_val:]))
    return out
def sizematched_splits(tiles, blocks, n_test=N_TEST, n_val=N_VAL):
    out = {}
    for s in SEEDS:
        p = perm(tiles, s); n = len(blocks[f"block_s{s}"]["train"]); tr = p[n_test + n_val:]
        out[f"random_sizematched_s{s}"] = dict(test=sorted(p[:n_test]), val=sorted(p[n_test:n_test + n_val]), train=sorted(tr[:n]), excluded=sorted(tr[n:]))
    return out
def alloc(n, counts):
    q = {r: n * c / sum(counts.values()) for r, c in counts.items()}; a = {r: int(np.floor(x)) for r, x in q.items()}
    for r in sorted(q, key=lambda r: (-(q[r] - a[r]), r))[:n - sum(a.values())]: a[r] += 1
    return a
def pick_blocks(pool, target, rng, rc):
    if target == 0 or not pool: return []
    P = np.array([rc[t] for t in pool], float); c = P.mean(0); u = np.linalg.svd(P - c, full_matrices=False)[2][0]
    bl = collections.defaultdict(list)
    for t in pool: bl[(rc[t][0] // 4, rc[t][1] // 4)].append(t)
    keys = sorted(bl, key=lambda k: float(((np.array(k, float) * 4 + 1.5) - c) @ u)); i0 = int(rng.integers(len(keys))); out = []
    for k in keys[i0:] + keys[:i0]:
        ts = sorted(bl[k], key=lambda t: float((np.array(rc[t], float) - c) @ u)); out += ts[:target - len(out)]
        if len(out) >= target: break
    return out
def block_splits(tiles, reg, rc, n_test=N_TEST, n_val=N_VAL):
    short = {fid: s for fid, _, s in FOLDS}; R = {t: short[reg[t]] for t in tiles}; cnt = collections.Counter(R.values()); out = {}
    for s in SEEDS:
        rng = np.random.default_rng(s); at = alloc(n_test, cnt); test = []
        for r in sorted(cnt): test += pick_blocks([t for t in tiles if R[t] == r], at[r], rng, rc)
        test = set(test)
        T = np.array([rc[t] for t in test], float)
        buf = {t for t in tiles if t not in test and np.sqrt(((T - np.array(rc[t], float)) ** 2).sum(1)).min() * 2.56 < BUFFER_KM}
        rest = [t for t in tiles if t not in test and t not in buf]; av = alloc(n_val, cnt); val = []
        for r in sorted(cnt): val += pick_blocks([t for t in rest if R[t] == r], av[r], rng, rc)
        val = set(val); out[f"block_s{s}"] = dict(train=sorted(t for t in rest if t not in val), val=sorted(val), test=sorted(test), buffer=sorted(buf))
    return out
def generate(tiles, reg, rc, ctr):
    gen = {f"{fid}": v for fid, v in loro(tiles, reg, ctr).items()}
    bl = block_splits(tiles, reg, rc)
    gen.update({f"random/{k}": v for k, v in random_splits(tiles).items()})
    gen.update({f"block/{k}": v for k, v in bl.items()})
    gen.update({f"random_sizematched/{k}": v for k, v in sizematched_splits(tiles, bl).items()})
    return gen
def check(tiles, gen):
    """Every split: parts are disjoint; LORO, random and block parts cover all tiles; size-matched train is a prefix-subset of the random train."""
    for name, parts in gen.items():
        sets = [set(v) for v in parts.values()]
        assert sum(len(x) for x in sets) == len(set().union(*sets)), f"{name}: overlapping parts"
        assert set().union(*sets) == set(tiles), f"{name}: parts do not cover the {len(tiles)} tiles"
        if name.startswith(("random/", "block/", "random_sizematched/")): assert len(parts["test"]) == N_TEST and len(parts["val"]) == N_VAL, name
        if name.startswith("random_sizematched/"):
            s = name.split("_s")[-1]; r = gen[f"random/random_s{s}"]; b = gen[f"block/block_s{s}"]
            assert set(parts["train"]) <= set(r["train"]) and len(parts["train"]) == len(b["train"]) and parts["test"] == r["test"] and parts["val"] == r["val"], name
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", default="."); ap.add_argument("--write", default=""); a = ap.parse_args()
    tiles, reg, rc, ctr = load(a.repo); S = os.path.join(a.repo, "dataset/splits")
    gen = generate(tiles, reg, rc, ctr); check(tiles, gen)
    ok = 0
    for name, parts in gen.items():
        p = os.path.join(S, name + ".json")
        ref = json.load(open(p))["tiles"] if os.path.exists(p) else {}
        same = bool(ref) and all(sorted(ref.get(k, [])) == sorted(v) for k, v in parts.items()) and set(ref) <= set(parts)
        ok += same
        if not same: print("differs:", name)
        if a.write:
            os.makedirs(os.path.dirname(os.path.join(a.write, name + ".json")) or a.write, exist_ok=True)
            json.dump(parts, open(os.path.join(a.write, name + ".json"), "w"), indent=1)
    print(f"regenerated {len(gen)} split definitions; identical to dataset/splits: {ok}/{len(gen)}")
if __name__ == "__main__": main()
