"""Assemble the dataset folder (images, labels, water masks, metadata, splits, manifest.json) from the build outputs (usage: N_TILES=<n> f6_assemble.py <OUT_DATASET_DIR>)."""
import os, sys, csv, json, hashlib, shutil
import build_paths as BP
sys.dont_write_bytecode = True
import numpy as np, rasterio
from multiprocessing import Pool
OUT = sys.argv[1]; W = f"{BP.BUILD_ROOT}"; PUB = f"{BP.REPO}/dataset"
B = f"{W}/build_final"; IMG = f"{W}/images_final"; MD = f"{W}/metadata_final"
FOLD = {"West (Taean)": "L_F1_west_taean", "South-West": "L_F2_south_west", "South-East": "L_F3_south_east", "East": "L_F4_east"}
for d in ("images", "labels_raw", "labels_target5", "water_mask", "metadata"): os.makedirs(f"{OUT}/{d}", exist_ok=True)
G = {r["tile_id"]: r for r in csv.DictReader(open(f"{W}/grid_final/tiles_final.csv", encoding="utf-8"))}
LA = {r["tile_id"]: r for r in csv.DictReader(open(f"{MD}/label_attrib.csv", encoding="utf-8"))}
IS = {r["tile_id"]: r for r in csv.DictReader(open(f"{MD}/tile_image_stats.csv", encoding="utf-8-sig"))}
T = sorted(G); assert len(T) == int(os.environ["N_TILES"]) and set(T) == set(LA) == set(IS)


def link(src, dst):
    if os.path.exists(dst): os.remove(dst)
    try: os.link(src, dst)
    except OSError: shutil.copy2(src, dst)


def one(t):
    link(f"{IMG}/{t}_sat.tif", f"{OUT}/images/{t}_sat.tif"); link(f"{B}/labels_raw/{t}_gt_watermasked.tif", f"{OUT}/labels_raw/{t}_gt_watermasked.tif")
    link(f"{B}/labels_target5/{t}_target5.tif", f"{OUT}/labels_target5/{t}_target5.tif")
    with rasterio.open(f"{IMG}/{t}_sat.tif") as s: a = s.read(); prof = s.profile; tr = s.transform
    g = a[1].astype(np.float32); n = a[3].astype(np.float32); den = g + n; v = den != 0
    nd = np.full(g.shape, np.nan, np.float32); nd[v] = (g[v] - n[v]) / den[v]
    wm = np.zeros(g.shape, np.uint8); wm[v & (nd >= 0)] = 1; wm[np.any(a == 0, axis=0)] = 255
    p = dict(driver="GTiff", height=256, width=256, count=1, dtype="uint8", crs=prof["crs"], transform=tr, nodata=255, compress="lzw")
    with rasterio.open(f"{OUT}/water_mask/{t}_water.tif", "w", **p) as d: d.write(wm, 1)
    with rasterio.open(f"{B}/labels_target5/{t}_target5.tif") as s: t5 = s.read(1)
    with rasterio.open(f"{B}/labels_raw/{t}_gt_watermasked.tif") as s: raw = s.read(1)
    chk = bool(np.array_equal(raw == 254, (wm == 1))) and bool(((wm == 255) <= (raw == 255)).all())
    g_ = G[t]; la = LA[t]; im = IS[t]
    row = dict(tile_id=t, row=int(g_["row"]), col=int(g_["col"]), crs="EPSG:32652", transform=f"{tr.a} {tr.b} {tr.c} {tr.d} {tr.e} {tr.f}", ulx=float(g_["ulx"]), uly=float(g_["uly"]),
               pixel_size=10, width=256, height=256, region=g_["region"], fold=FOLD[g_["region"]], sheet_set_years=la["sheet_set_years"],
               n_contributing_overlays=la["n_contributing_overlays"], contributing_overlays=la["contributing_overlays"], contributing_overlay_px=la["contributing_overlay_px"], px_no_sheet=la["px_no_sheet"],
               dominant_overlay=la["dominant_overlay"], px_background=int((t5 == 0).sum()), px_sand=int((t5 == 1).sum()), px_gravel=int((t5 == 2).sum()), px_mud=int((t5 == 3).sum()),
               px_rock=int((t5 == 4).sum()), px_ignore=int((t5 == 255).sum()), px_substrate=int(((t5 >= 1) & (t5 <= 4)).sum()),
               ocm_bad_pct=im["ocm_bad_pct"], ocm_thick_pct=im["ocm_thick_pct"], ocm_thin_pct=im["ocm_thin_pct"], ocm_shadow_pct=im["ocm_shadow_pct"], scl_cloud_pct=im["scl_cloud_pct"],
               scl_cld_med=im["scl_cld_med"], scl_cld_high=im["scl_cld_high"], scl_cirrus=im["scl_cirrus"])
    return row, chk, abs(float(g_["ulx"]) - tr.c) < 1e-6 and abs(float(g_["uly"]) - tr.f) < 1e-6


if __name__ == "__main__":
    with Pool(32) as p: R = p.map(one, T, chunksize=4)
    rows = [r for r, _, _ in R]; bad_w = [r["tile_id"] for r, c, _ in R if not c]; bad_g = [r["tile_id"] for r, _, g in R if not g]
    with open(f"{OUT}/metadata/tiles.csv", "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    shutil.copy2(f"{PUB}/metadata/band_order.json", f"{OUT}/metadata/band_order.json")
    cb = json.load(open(f"{PUB}/metadata/class_codebook.json"))
    cnt = np.zeros(256, np.int64)
    for t in T:
        with rasterio.open(f"{B}/labels_raw/{t}_gt_watermasked.tif") as s: cnt += np.bincount(s.read(1).ravel(), minlength=256)
    assert set(np.flatnonzero(cnt).tolist()) <= {int(k) for k in cb["raw_codes"]}, "label value not in the codebook"
    for k in cb["raw_codes"]: cb["raw_codes"][k]["pixels"] = int(cnt[int(k)])
    assert sum(v["pixels"] for v in cb["raw_codes"].values()) == 65536 * len(T)
    json.dump(cb, open(f"{OUT}/metadata/class_codebook.json", "w"), ensure_ascii=False, indent=1)
    shutil.copy2(f"{MD}/tile_scenes.csv", f"{OUT}/metadata/tile_scenes.csv"); shutil.copy2(f"{MD}/scene_selection_final_named.csv", f"{OUT}/metadata/scene_selection.csv")   # scene table with the station_code and station_name_en columns
    if os.path.exists(f"{OUT}/splits"): shutil.rmtree(f"{OUT}/splits")
    shutil.copytree(f"{W}/splits_final", f"{OUT}/splits", ignore=shutil.ignore_patterns("splits_report.json"))
    import re, glob as _g
    bad = []
    for p in sorted(_g.glob(f"{OUT}/splits/**/*.json", recursive=True)):
        d = json.load(open(p)); c = d["counts"]; r = d["rule"]; nm = d["name"]
        if any(len(v) != c[k] for k, v in d["tiles"].items()): bad.append((nm, "counts != tiles"))
        if sum(len(v) for v in d["tiles"].values()) != len(T): bad.append((nm, "sum of tiles != all tiles"))
        if "buffer_km" in d and f"{d['buffer_km']:g} km" not in r: bad.append((nm, "buffer_km text"))
        if nm.startswith("random_s") and not nm.startswith("random_sizematched"):
            if f"of the {len(T)} tile IDs" not in r or f"first {c['test']} test" not in r or f"next {c['val']} validation" not in r or f"remaining {c['train']} training" not in r: bad.append((nm, "random text"))
        if nm.startswith("block_s") and (f"{c['test']} test and then {c['val']} validation" not in r): bad.append((nm, "block text"))
        if nm.startswith("random_sizematched_s"):
            m = re.search(r"the first (\d+) training tiles .*\((\d+) = number", r); bt = json.load(open(f"{OUT}/splits/block/block_s{nm.split('_s')[-1]}.json"))["counts"]["train"]
            if not m or int(m.group(1)) != c["train"] or int(m.group(2)) != bt: bad.append((nm, "sizematched text"))
    cbv = json.load(open(f"{OUT}/metadata/class_codebook.json"))["raw_codes"]; tc = list(csv.DictReader(open(f"{OUT}/metadata/tiles.csv", encoding="utf-8")))
    for k, col in (("1", "px_sand"), ("2", "px_gravel"), ("3", "px_mud"), ("4", "px_rock")):
        if cbv[k]["pixels"] != sum(int(r[col]) for r in tc): bad.append(("class_codebook", f"{col} sum mismatch"))
    for r in tc:
        if sum(int(x) for x in r["contributing_overlay_px"].split(";") if x) + int(r["px_no_sheet"]) != 65536: bad.append((r["tile_id"], "sheet attribution sum"))
    assert not bad, bad[:10]
    print("count checks passed: 34 split files, codebook, tiles.csv")
    files = []
    for root, _, fs in os.walk(OUT):
        for fn in sorted(fs):
            p = os.path.join(root, fn); rel = os.path.relpath(p, OUT)
            if rel == "manifest.json": continue
            files.append(dict(path=rel, bytes=os.path.getsize(p), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest()))
    files.sort(key=lambda d: d["path"])
    json.dump(dict(dataset="coastal-substrate-segmentation", dataset_id=os.environ.get("PUBLIC_DATASET_ID", "coastal-substrate-segmentation-v1"), n_tiles=len(T), n_files=len(files), files=files), open(f"{OUT}/manifest.json", "w"), indent=1)
    print(json.dumps(dict(tiles=len(T), n_files=len(files), water_label_mismatch=bad_w[:5], n_water_mismatch=len(bad_w), grid_mismatch=bad_g[:5],
                          substrate_px=sum(r["px_substrate"] for r in rows), by_region={g: sum(1 for r in rows if r["region"] == g) for g in FOLD}), ensure_ascii=False))
