import argparse
import os
import sys

import numpy as np

BANDS = [("B04", "red", 665), ("B03", "green", 560), ("B02", "blue", 490), ("B08", "NIR", 842),
         ("B05", "red edge 1", 705), ("B06", "red edge 2", 740), ("B07", "red edge 3", 783),
         ("B11", "SWIR 1", 1610), ("B12", "SWIR 2", 2190)]
RAW = {1: ("sand", "#f0e442"), 2: ("gravel", "#e69f00"), 3: ("mud", "#0072b2"), 4: ("rock", "#cc79a7"),
       5: ("river", "#56b4e9"), 6: ("road", "#4d4d4d"), 7: ("tetrapod (TTP)", "#999999"),
       8: ("bare soil", "#d2b48c"), 9: ("building", "#8b1a1a"), 10: ("farmland", "#9acd32"),
       11: ("forest", "#1b7837"), 254: ("water on the image", "#a6cee3"), 255: ("ignore", "#ffffff")}
TARGET5 = {0: ("background", "#dddddd"), 1: ("sand", "#f0e442"), 2: ("gravel", "#e69f00"),
           3: ("mud", "#0072b2"), 4: ("rock", "#cc79a7"), 255: ("ignore", "#ffffff")}
WATER = {0: ("NDWI < 0", "#efe9da"), 1: ("NDWI >= 0", "#a6cee3"), 255: ("nodata", "#ffffff")}


def read_tif(path):
    try:
        import tifffile
    except ImportError:
        tifffile = None
    if tifffile is not None:
        try:
            with tifffile.TiffFile(path) as tf:
                a = tf.asarray()
                g = tf.pages[0].geotiff_tags or {}
        except ValueError as e:
            if "imagecodecs" in str(e):
                sys.exit("tifffile needs imagecodecs for these files: pip install imagecodecs")
            raise
        epsg = g.get("ProjectedCSTypeGeoKey")
        epsg = getattr(epsg, "value", epsg)
        tie = g.get("ModelTiepoint") or [0, 0, 0, None, None, 0]
        scale = g.get("ModelPixelScale") or [None, None, 0]
        info = {"epsg": epsg, "x0": tie[3], "y0": tie[4], "pixel": scale[0]}
    else:
        try:
            import rasterio
        except ImportError:
            sys.exit("Install a GeoTIFF reader: pip install tifffile imagecodecs (or: pip install rasterio)")
        with rasterio.open(path) as r:
            a = r.read()
            a = a[0] if a.shape[0] == 1 else a
            info = {"epsg": r.crs.to_epsg() if r.crs else None, "x0": r.transform.c, "y0": r.transform.f,
                    "pixel": r.transform.a}
    if a.ndim == 3 and a.shape[0] == len(BANDS) and a.shape[-1] != len(BANDS):
        a = np.moveaxis(a, 0, -1)
    return a, info


def paths(root, tile):
    return {"image": os.path.join(root, "images", tile + "_sat.tif"),
            "raw": os.path.join(root, "labels_raw", tile + "_gt_watermasked.tif"),
            "target5": os.path.join(root, "labels_target5", tile + "_target5.tif"),
            "water": os.path.join(root, "water_mask", tile + "_water.tif")}


def load(root, tile):
    p = paths(root, tile)
    img, info = read_tif(p["image"])
    raw, _ = read_tif(p["raw"])
    y5, _ = read_tif(p["target5"])
    water = read_tif(p["water"])[0] if os.path.exists(p["water"]) else None
    return img, info, raw, y5, water


def describe(tile, img, info, raw, y5, water, valid):
    print(f"\n{tile}")
    print(f"  image  shape {img.shape}  {img.dtype}  EPSG:{info['epsg']}  pixel {info['pixel']} m  "
          f"upper left ({info['x0']}, {info['y0']})  valid pixels {int(valid.sum()):,} of {valid.size:,}")
    print("  band  name          nm     min  median     max   (stored value; reflectance = value / 10000)")
    for i, (b, nm, wl) in enumerate(BANDS):
        v = img[..., i][valid]
        lo, med, hi = (int(v.min()), int(np.median(v)), int(v.max())) if v.size else ("-", "-", "-")
        print(f"  {b:<5} {nm:<12} {wl:>5} {lo:>7} {med:>7} {hi:>7}")
    for name, lab, table in (("labels_raw", raw, RAW), ("labels_target5", y5, TARGET5), ("water_mask", water, WATER)):
        if lab is None:
            continue
        print(f"  {name}  {lab.shape}  {lab.dtype}")
        for k, n in zip(*np.unique(lab, return_counts=True)):
            print(f"    {int(k):>4}  {table.get(int(k), ('unknown', ''))[0]:<20} {n:>8,}")


def stretch(x, valid):
    v = x[valid]
    if v.size == 0:
        return np.zeros_like(x)
    lo, hi = np.percentile(v, 2), np.percentile(v, 98)
    return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)


def paint(label, table):
    import matplotlib.colors as mc
    out = np.ones(label.shape + (3,))
    for k, (_, c) in table.items():
        out[label == k] = mc.to_rgb(c)
    return out


def legend(ax, table, present, title):
    from matplotlib.patches import Patch
    ax.axis("off")
    handles = [Patch(facecolor=table[k][1], edgecolor="k", linewidth=0.4, label=f"{k}  {table[k][0]}")
               for k in table if k in present]
    ax.legend(handles=handles, loc="center left", fontsize=9, frameon=False, title=title, title_fontsize=9)


def plot(tile, img, raw, y5, water, valid, out_dir, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = img.astype(np.float32)
    fig, ax = plt.subplots(3, 6, figsize=(18, 9.6))
    for i, (b, nm, wl) in enumerate(BANDS):
        ax.flat[i].imshow(stretch(x[..., i], valid), cmap="gray")
        ax.flat[i].set_title(f"{b} ({nm}, {wl} nm)", fontsize=10)
    ax.flat[9].imshow(np.dstack([stretch(x[..., i], valid) for i in (0, 1, 2)]))
    ax.flat[9].set_title("True colour (B04, B03, B02)", fontsize=10)
    ax.flat[10].imshow(np.dstack([stretch(x[..., i], valid) for i in (3, 0, 1)]))
    ax.flat[10].set_title("False colour (B08, B04, B03)", fontsize=10)
    with np.errstate(invalid="ignore", divide="ignore"):
        ndwi = (x[..., 1] - x[..., 3]) / (x[..., 1] + x[..., 3])
    ndwi[~valid] = np.nan
    im = ax.flat[11].imshow(ndwi, cmap="RdBu", vmin=-1, vmax=1)
    ax.flat[11].contour(np.nan_to_num(ndwi, nan=-1), [0], colors="k", linewidths=0.5)
    ax.flat[11].set_title("NDWI (line: NDWI = 0)", fontsize=10)
    fig.colorbar(im, ax=ax.flat[11], fraction=0.046, pad=0.02)
    ax.flat[12].imshow(paint(raw, RAW))
    ax.flat[12].set_title("labels_raw (legend codes)", fontsize=10)
    ax.flat[13].imshow(paint(y5, TARGET5))
    ax.flat[13].set_title("labels_target5", fontsize=10)
    if water is not None:
        ax.flat[14].imshow(paint(water, WATER))
        ax.flat[14].set_title("water_mask", fontsize=10)
    else:
        ax.flat[14].axis("off")
    legend(ax.flat[15], RAW, set(np.unique(raw).tolist()), "labels_raw")
    legend(ax.flat[16], TARGET5, set(np.unique(y5).tolist()), "labels_target5")
    if water is not None:
        legend(ax.flat[17], WATER, set(np.unique(water).tolist()), "water_mask")
    else:
        ax.flat[17].axis("off")
    for a in ax.flat[:15]:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(tile, fontsize=12)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, tile + ".png")
    fig.savefig(path, dpi=100)
    print(f"  figure: {path}")
    if show:
        plt.show()
    plt.close(fig)


def export(tile, img, raw, y5, water, valid, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    refl = np.clip(img, 0, 10000).astype(np.float32) / 10000.0
    refl[~valid] = np.nan
    np.save(os.path.join(out_dir, tile + "_reflectance.npy"), refl)
    np.save(os.path.join(out_dir, tile + "_labels_raw.npy"), raw)
    np.save(os.path.join(out_dir, tile + "_labels_target5.npy"), y5)
    if water is not None:
        np.save(os.path.join(out_dir, tile + "_water_mask.npy"), water)
    print(f"  arrays: {out_dir}/{tile}_*.npy")


def main():
    p = argparse.ArgumentParser(description="Print the content of dataset tiles and save one figure per tile.")
    p.add_argument("tiles", nargs="*", help="tile ids, e.g. tile_r00117_c00103 (default: tiles found under --root)")
    p.add_argument("--root", default="dataset", help="unpacked dataset folder (default: dataset)")
    p.add_argument("--max", type=int, default=20, help="maximum number of tiles when none are given (default: 20)")
    p.add_argument("--out", default="plots", help="figure folder (default: plots)")
    p.add_argument("--show", action="store_true", help="also open each figure in a window")
    p.add_argument("--export-npy", metavar="DIR", help="also save float32 reflectance and the labels as .npy in DIR")
    a = p.parse_args()
    img_dir = os.path.join(a.root, "images")
    if not os.path.isdir(img_dir):
        sys.exit(f"{img_dir} not found. Unpack the data or sample asset in the repository root, or set --root.")
    tiles = a.tiles or sorted(f[:-len("_sat.tif")] for f in os.listdir(img_dir) if f.endswith("_sat.tif"))
    if not a.tiles and len(tiles) > a.max:
        print(f"{len(tiles)} tiles found; showing the first {a.max} (set --max or name tiles).")
        tiles = tiles[:a.max]
    if not tiles:
        sys.exit(f"no *_sat.tif in {img_dir}")
    for t in tiles:
        img, info, raw, y5, water = load(a.root, t)
        valid = (img > 0).all(-1)
        describe(t, img, info, raw, y5, water, valid)
        plot(t, img, raw, y5, water, valid, a.out, a.show)
        if a.export_npy:
            export(t, img, raw, y5, water, valid, a.export_npy)


if __name__ == "__main__":
    main()
