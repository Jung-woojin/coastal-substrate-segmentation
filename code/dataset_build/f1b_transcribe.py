"""Transcribe the KHOA map sheets into label rasters on the 200 dpi render grid (usage: f1b_transcribe.py <OUT> [NPROC] [variants]; the dataset uses allcat7)."""
import os, sys, csv, json, time, hashlib
import build_paths as BP
from multiprocessing import Pool
import numpy as np
W = BP.PASS1_ROOT; PUB = BP.PIPELINE; SRC = BP.SOURCE_MAPS
OUT = sys.argv[1]; NP = int(sys.argv[2]) if len(sys.argv) > 2 else 64
VAR = (sys.argv[3] if len(sys.argv) > 3 else "old,new,nogrow,noclose,ow").split(",")
M = None; KD = None; KDC = None


def init():
    global M, KD, KDC
    os.chdir(PUB); sys.path.insert(0, PUB); sys.dont_write_bytecode = True
    import importlib.util
    sp = importlib.util.spec_from_file_location("pdf2label", f"{PUB}/01_pdf2label.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
    from scipy.spatial import cKDTree
    from PIL import Image
    KD = {}
    for cid, rgb in M.LAND_RGB_MEANS.items():
        cols = [tuple(int(v) for v in rgb)] + [tuple(c) for c in M.LAND_EXTRA_COLORS.get(cid, [])]
        KD[cid] = cKDTree(np.array(cols, np.float64))
    for cid, paths in M.SEA_SWATCH_PATHS.items():
        cols = set()
        for p in paths:
            u = np.unique(np.array(Image.open(p).convert("RGB")).reshape(-1, 3), axis=0)
            for r, g, b in u.tolist():
                if cid != "sea_sand" and r >= 254 and g >= 254 and b >= 254: continue
                if cid == "sea_sand" and (r, g, b) == (255, 255, 255): continue
                cols.add((r, g, b))
        KD[cid] = cKDTree(np.array(sorted(cols), np.float64))
    KDC = {}
    for f, (_, lids, sids) in M.FINAL_CLASS_DEFS.items():
        for x in lids + sids: KDC[x] = f


def write_tif(path, lab, bbox):
    import rasterio
    from rasterio.transform import from_bounds
    H, Wd = lab.shape
    tr = from_bounds(bbox["lon_left"], bbox["lat_bottom"], bbox["lon_right"], bbox["lat_top"], Wd, H)
    with rasterio.open(path, "w", driver="GTiff", height=H, width=Wd, count=1, dtype="uint8", crs="EPSG:4326", transform=tr, nodata=M.IGNORE, compress="lzw") as d: d.write(lab, 1)


def one(r):
    oid = r["overlay_id"]; p = f"{SRC}/{r['relative_path']}"; t0 = time.time()
    row = dict(overlay_id=oid, sha_ok=(hashlib.sha256(open(p, "rb").read()).hexdigest() == r["sha256"]), index_used_in_labels=r["used_in_labels"])
    try:
        full = M.render_pdf_first_page(p, dpi=M.RENDER_DPI); map_img = M.crop_to_material_map_region(full)
        arr = np.array(map_img).astype(np.uint8); H, Wd, _ = arr.shape
        if Wd < 3000 or H < 3500: row.update(status="skip_small_crop", W=Wd, H=H); return row
        bbox = M.extract_bbox_from_pdf(p)
        if bbox is None: row.update(status="skip_bbox"); return row
        ls, lo = bbox["lat_top"] - bbox["lat_bottom"], bbox["lon_right"] - bbox["lon_left"]
        if not (0.02 <= ls <= 0.03 and 0.02 <= lo <= 0.03): row.update(status="skip_span", lat_span=ls, lon_span=lo); return row
        nw = M.build_near_white_mask(arr, val_thr=240, diff_thr=3)
        land = M.classify_land_on_map_rgb(map_img, M.LAND_RGB_MEANS, extra_colors=M.LAND_EXTRA_COLORS, tol_default=M.LAND_RGB_TOL_DEFAULT, per_class_tol=M.LAND_RGB_TOL_PER_CLASS)
        sea = M.classify_sea_on_map_rgb(map_img, M.SEA_COLOR_SETS)
        CO = M.CLASS_ORDER; CI = M.CLASS_TO_INDEX; NC = len(CO)
        sea_union = np.zeros((H, Wd), bool)
        for m in sea.values(): sea_union |= m
        bg = sea_union | nw
        land_o = {c: m & ~bg for c, m in land.items()}; sea_o = {c: m & ~nw for c, m in sea.items()}
        def final_masks(grow=True, close=True, lmask=land_o, smask=sea_o):
            fm = {}
            for f, (_, lids, sids) in M.FINAL_CLASS_DEFS.items():
                m = np.zeros((H, Wd), bool)
                for x in lids:
                    if x in lmask: m |= lmask[x]
                for x in sids:
                    if x in smask: m |= smask[x]
                fm[f] = m
            pre = {k: v.copy() for k, v in fm.items()}
            if grow: fm["sand"] = M.grow_sand_into_non_green(arr, fm["sand"])
            grown = fm["sand"].copy()
            if close:
                fm["sand"] = M.smooth_mask_to_area(fm["sand"], k=7, min_area=80); fm["rock"] = M.smooth_mask_to_area(fm["rock"], k=5, min_area=80)
            return pre, grown, fm
        def paint(fm):
            lab = np.full((H, Wd), M.IGNORE, np.uint8)
            for c in CO: lab[fm[c]] = CI[c]
            return lab
        pre_o, grown_o, fm_o = final_masks(); L_old = paint(fm_o)
        land_d = {c: m & ~nw for c, m in land.items()}; sea_d = {c: m & ~nw for c, m in sea.items()}
        cnt = np.zeros((H, Wd), np.uint8); hitc = {}
        for f, (_, lids, sids) in M.FINAL_CLASS_DEFS.items():
            m = np.zeros((H, Wd), bool)
            for x in lids: m |= land_d.get(x, False)
            for x in sids: m |= sea_d.get(x, False)
            hitc[f] = m; cnt += m
        D = np.full((H, Wd), M.IGNORE, np.uint8)
        for f in CO: D[hitc[f] & (cnt == 1)] = CI[f]
        multi = cnt >= 2; ties = 0
        if multi.any():
            px = arr[multi].astype(np.float64); best = np.full(len(px), np.inf); bcls = np.full(len(px), 255, np.uint8)
            for f in CO:
                hm = hitc[f][multi]
                if not hm.any(): continue
                _, lids, sids = M.FINAL_CLASS_DEFS[f]; dmin = np.full(len(px), np.inf)
                for x in lids:
                    if x in land_d: sel = hm & land_d[x][multi]; dmin[sel] = np.minimum(dmin[sel], KD[x].query(px[sel])[0]) if sel.any() else dmin[sel]
                for x in sids:
                    if x in sea_d: sel = hm & sea_d[x][multi]; dmin[sel] = np.minimum(dmin[sel], KD[x].query(px[sel])[0]) if sel.any() else dmin[sel]
                ties += int(((dmin == best) & np.isfinite(dmin)).sum())
                up = dmin < best; best[up] = dmin[up]; bcls[up] = CI[f]
            D[multi] = bcls
        U = D == M.IGNORE
        sand_d = D == CI["sand"]; rock_d = D == CI["rock"]
        G = M.grow_sand_into_non_green(arr, sand_d); grow_add = G & ~sand_d & U
        S = M.smooth_mask_to_area(sand_d | grow_add, k=7, min_area=80); R = M.smooth_mask_to_area(rock_d, k=5, min_area=80)
        sand_fill = (grow_add | S) & U & ~sand_d; rock_fill = R & U & ~rock_d
        both = sand_fill & rock_fill
        L_new = D.copy(); L_new[sand_fill] = CI["sand"]; L_new[rock_fill] = CI["rock"]
        if both.any():
            px = arr[both].astype(np.float64)
            ds = np.minimum(KD["land_sand_beach"].query(px)[0], KD["sea_sand"].query(px)[0]); dr = np.minimum(KD["land_rock"].query(px)[0], KD["sea_rock"].query(px)[0])
            L_new[both] = np.where(dr < ds, CI["rock"], CI["sand"]).astype(np.uint8)
        out = {"old": L_old, "new": L_new}
        if "nogrow" in VAR: out["nogrow"] = paint(final_masks(grow=False)[2])
        if "noclose" in VAR: out["noclose"] = paint(final_masks(close=False)[2])
        if "ow" in VAR: Lw = L_old.copy(); Lw[multi] = D[multi]; out["ow"] = Lw
        def allfill(kof):
            cv2 = M.cv2; covn = np.zeros((H, Wd), np.uint8); cov1 = np.full((H, Wd), M.IGNORE, np.uint8)
            for f in CO:
                k = kof(f)
                cl = cv2.morphologyEx((D == CI[f]).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), iterations=1).astype(bool) & U
                covn += cl; cov1[cl] = CI[f]
            fill = U & (covn == 1); L = D.copy(); L[fill] = cov1[fill]; return L, covn, fill
        AV = {}
        if "allcat" in VAR: AV["allcat"] = allfill(lambda f: 7 if f == "sand" else 5)
        if "allcat7" in VAR: AV["allcat7"] = allfill(lambda f: 7)
        for v, (L, _, _) in AV.items(): out[v] = L
        for v in VAR: write_tif(f"{OUT}/{v}/{oid}_label.tif", out[v], bbox)
        def pairs(a, b, m):
            x = a[m].astype(np.int64) * 256 + b[m]; u, c = np.unique(x, return_counts=True)
            return {f"{(k // 256) if k // 256 != 255 else 'none'}->{(k % 256) if k % 256 != 255 else 'none'}": int(n) for k, n in zip(u.tolist(), c.tolist())}
        g_old = grown_o & ~pre_o["sand"]
        C = dict(render_px=int(H * Wd), near_white=int(nw.sum()), direct_matched=int((~U).sum()), multi_match=int(multi.sum()), nearest_ties=ties,
                 old_land_removed_by_sea=int(sum((land[c] & ~nw & sea_union).sum() for c in land)),
                 old_grow_added=int(g_old.sum()), old_grow_added_on_unmatched=int((g_old & U).sum()), old_grow_added_on_matched_by_class={CO[k]: int((g_old & (D == k)).sum()) for k in range(NC) if (g_old & (D == k)).any()},
                 old_close_sand_added=int((fm_o["sand"] & ~grown_o).sum()), old_close_sand_removed=int((grown_o & ~fm_o["sand"]).sum()), old_close_sand_removed_direct=int((pre_o["sand"] & ~fm_o["sand"]).sum()),
                 old_close_rock_added=int((fm_o["rock"] & ~pre_o["rock"]).sum()), old_close_rock_removed=int((pre_o["rock"] & ~fm_o["rock"]).sum()),
                 old_close_added_on_matched=int(((fm_o["sand"] & ~grown_o) | (fm_o["rock"] & ~pre_o["rock"])).__and__(~U).sum()),
                 new_grow_added=int(grow_add.sum()), new_sand_fill=int(sand_fill.sum()), new_rock_fill=int(rock_fill.sum()), new_sand_rock_both=int(both.sum()),
                 direct_to_old=pairs(D, L_old, (D != L_old) & ~U), unmatched_to_old=pairs(D, L_old, U & (L_old != M.IGNORE)),
                 old_to_new=pairs(L_old, L_new, L_old != L_new), direct_to_new_changed=int(((D != L_new) & ~U).sum()))
        if AV: C.update(unmatched=int(U.sum()), new_fill_by_class={CO[k]: int((U & (L_new == k)).sum()) for k in range(NC)})
        for v, (L, covn, fill) in AV.items():
            C.update({f"{v}_fill_by_class": {CO[k]: int((fill & (L == k)).sum()) for k in range(NC)},
                      f"{v}_U_cov0": int((U & (covn == 0)).sum()), f"{v}_U_cov1": int(fill.sum()), f"{v}_U_cov2plus": int((U & (covn >= 2)).sum()),
                      f"new_to_{v}": pairs(L_new, L, L_new != L), f"direct_to_{v}_changed": int(((D != L) & ~U).sum())})
        if "allcat" in AV and "allcat7" in AV: C["allcat_to_allcat7"] = pairs(AV["allcat"][0], AV["allcat7"][0], AV["allcat"][0] != AV["allcat7"][0])
        json.dump(C, open(f"{OUT}/counts/{oid}.json", "w"))
        row.update(status="ok", W=Wd, H=H, lat_top=bbox["lat_top"], lat_bottom=bbox["lat_bottom"], lon_left=bbox["lon_left"], lon_right=bbox["lon_right"],
                   **{f"sha_{v}": hashlib.sha256(open(f"{OUT}/{v}/{oid}_label.tif", "rb").read()).hexdigest() for v in VAR})
    except Exception as e:
        import traceback; row.update(status=f"error {type(e).__name__}: {str(e)[:200]}", tb=traceback.format_exc()[-600:])
    row["seconds"] = round(time.time() - t0, 1); return row


if __name__ == "__main__":
    for v in VAR + ["counts"]: os.makedirs(f"{OUT}/{v}", exist_ok=True)
    R = [r for r in csv.DictReader(open(f"{SRC}/index.csv", encoding="utf-8-sig")) if r["relative_path"] and not r["overlay_id"].startswith("2018_geopdf_")]
    only = os.environ.get("ONLY"); R = [r for r in R if not only or r["overlay_id"] in only.split(",")]
    R.sort(key=lambda r: -int(r["bytes"]))
    with Pool(NP, initializer=init) as p: rows = p.map(one, R, chunksize=1)
    rows.sort(key=lambda r: r["overlay_id"])
    with open(f"{OUT}/transcribe_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
    print(json.dumps(dict(n=len(rows), ok=sum(r["status"] == "ok" for r in rows), err=[r["overlay_id"] for r in rows if r["status"].startswith("error")][:10]), ensure_ascii=False))
