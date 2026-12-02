"""Tile images of the tile grid from the sheet mosaics, merged in overlay order with the rule of r5_tiles.py."""
import csv, glob, hashlib, json, os, sys, time
import build_paths as BP
sys.argv = [sys.argv[0], "custom"]; os.environ.setdefault("SAT_DIR", f"{BP.BUILD_ROOT}/selection/mosaics_final/sat"); os.environ.setdefault("TILE_TAG", "final_unused")
sys.path.insert(0, f"{BP.CODE}"); sys.dont_write_bytecode = True
import numpy as np, rasterio
from multiprocessing import Pool
import r5_tiles as T5
import r_common as R
GRID = os.environ.get("GRID", f"{BP.BUILD_ROOT}/grid_final/tiles_final.csv"); IMGF = f"{BP.BUILD_ROOT}/images_final"
SEL = f"{R.RS}/final/selection_final_candidate.csv"; FOCUS = ["tile_r00119_c00083", "tile_r00120_c00084", "tile_r00121_c00082", "tile_r00121_c00083", "tile_r00121_c00084"]


def one(r):
    t = r["tile_id"]; tile, src, gix, idx, tr = T5.merge(r)
    prof = T5.T4.get_output_profile(256, 256, 9, "uint16", T5.T4.TARGET_CRS, tr, T5.T4.SAT_DEFAULT_NODATA)
    tmp = f"{IMGF}/{t}_sat.tif.{os.getpid()}.tmp"
    with rasterio.open(tmp, "w", driver="GTiff", **{k: v for k, v in prof.items() if k != "driver"}) as d: d.write(tile)
    os.replace(tmp, f"{IMGF}/{t}_sat.tif")
    ref, _ = T5.T4.merge_satellite_tile([T5.INFOS[i] for i in idx], tr, 9, "uint16", (256, 256), T5.T4.TARGET_CRS)
    return t, src, gix, bool(np.array_equal(ref, tile)), int((~np.any(tile != 0, axis=0)).sum()), int(np.any(tile == 0, axis=0).sum())


if __name__ == "__main__":
    T0 = time.time()
    for k in range(181):
        if os.path.exists(GRID): break
        if k == 180: raise SystemExit(f"{GRID} not there after 3 h — stop")
        print(time.strftime("%T"), "waiting for", GRID, flush=True); time.sleep(60)
    time.sleep(5)
    G = list(csv.DictReader(open(GRID, encoding="utf-8-sig"))); assert {"tile_id", "row", "col", "ulx", "uly", "region"} <= set(G[0]), list(G[0])
    for r in G: r["transform"] = f"10.0 0.0 {float(r['ulx'])} 0.0 -10.0 {float(r['uly'])}"
    T5.TILES = G
    sel = {r["original_overlay_id"]: r for r in csv.DictReader(open(SEL, encoding="utf-8"))}
    assert sorted(T5.OVIDS) == sorted(sel) and len(T5.OVIDS) == len(sel) == int(os.environ.get("N_SHEETS", "709")),  (len(T5.OVIDS), len(sel), sorted(set(sel) ^ set(T5.OVIDS))[:5])
    for o in T5.OVIDS:
        j = json.load(open(f"{T5.GDIR[T5.OVIDS.index(o)]}/{o}.json")); assert j["cand_id"] == sel[o]["cand_id"] and j["members"] == sel[o]["members"].split(";"), o
    NB, DTY = T5.T4.validate_satellite_scenes(T5.INFOS); assert (NB, DTY) == (9, "uint16"), (NB, DTY)
    os.makedirs(IMGF, exist_ok=True)
    with Pool(int(os.environ.get("NPROC", "64"))) as p: RR = p.map(one, G, chunksize=2)
    MEM = {}; CAND = {}
    for g, o in zip(T5.GDIR, T5.OVIDS): j = json.load(open(f"{g}/{o}.json")); MEM[o] = j["members"]; CAND[o] = j["cand_id"]
    META = {k: v["datetime"] for k, v in json.load(open(f"{BP.WORK_BUILD}/item_assets9.json")).items()}
    META.update({k: v["datetime"] for k, v in json.load(open(f"{R.RS}/item_assets.json")).items()})
    GR = sorted({g for v in MEM.values() for g in v}); miss = [g for g in GR if g not in META]
    if miss: META.update({k: f["properties"]["datetime"][:19] for k, f in R.C.stac_items(miss).items()})
    GI = {g: k for k, g in enumerate(GR)}; rows = []; gsrc = []
    for t, src, gix, same, n0, nany0 in RR:
        gs = np.full((256, 256), -1, np.int32); c = {}
        for i in np.unique(src[src >= 0]):
            m = src == i; mem = MEM[T5.OVIDS[int(i)]]
            for k in np.unique(gix[m]):
                assert k != 255, (t, T5.OVIDS[int(i)])
                mm = m & (gix == k); g = mem[int(k)]; gs[mm] = GI[g]; c[g] = c.get(g, 0) + int(mm.sum())
        gsrc.append(gs); sc = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
        rows.append(dict(tile_id=t, n_scenes=len(sc), scene_ids=";".join(k for k, _ in sc), acquisition_utc=";".join(META[k].replace("T", " ") for k, _ in sc),
                         acquisition_kst=";".join(str(np.datetime64(META[k]) + np.timedelta64(9, "h")).replace("T", " ") for k, _ in sc), scene_px=";".join(str(v) for _, v in sc)))
    with open(f"{IMGF}/tile_scenes_final.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(f"{IMGF}/provenance_final.npz", tiles=np.array([x[0] for x in RR]), src=np.stack([x[1] for x in RR]), overlays_public=np.array([T5.IDX[o] for o in T5.OVIDS]),
                        overlays_original=np.array(T5.OVIDS), granule_src=np.stack(gsrc), granules=np.array(GR), cand=np.array([CAND[o] for o in T5.OVIDS]),
                        order_rule=np.array("overlay_order.py order_key: sheet_set_year desc, public overlay_id asc; first valid (any of 9 bands != 0) wins"))
    for t, *_ in RR:
        with rasterio.open(f"{IMGF}/{t}_sat.tif") as s: pp = dict(s.profile)
    focus = {x[0]: dict(noimage_px=x[4], any_band0_px=x[5]) for x in RR if x[0] in FOCUS}
    rep = dict(grid=GRID, tiles=len(RR), mosaics=len(T5.OVIDS), mosaic_dir=os.environ["SAT_DIR"], same_as_04_merge_satellite_tile=f"{sum(x[3] for x in RR)}/{len(RR)}",
               granules=len(GR),
               noimage_px_total=sum(x[4] for x in RR), any_band0_px_total=sum(x[5] for x in RR), tiles_all_noimage=[x[0] for x in RR if x[4] == 65536],
               focus_south_east=focus, focus_missing_from_grid=[t for t in FOCUS if t not in focus], seconds=round(time.time() - T0),
               rasterio=rasterio.__version__, gdal=rasterio.__gdal_version__, numpy=np.__version__)
    json.dump(rep, open(f"{IMGF}/images_final_report.json", "w"), indent=1, ensure_ascii=False); json.dump(rep, open(f"{R.RS}/logs/r10_tiles_final_report.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False), flush=True)
    assert all(x[3] for x in RR), "04 mismatch — IMAGES_READY not written"
    with open(f"{R.RS}/IMAGES_READY", "w") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}\nimages: {IMGF}/<tile>_sat.tif ({len(RR)} tiles from {GRID})\nprovenance: {IMGF}/provenance_final.npz\ntile_scenes: {IMGF}/tile_scenes_final.csv\n"
                f"mosaics: {os.environ['SAT_DIR']}\norder: overlay_order.py\nreport: {IMGF}/images_final_report.json\n")
