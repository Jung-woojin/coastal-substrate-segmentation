import os
import re
from pathlib import Path
import numpy as np

import pandas as pd
from pystac_client import Client
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from rasterio.enums import Resampling

import datetime as dt
from tide_lookup import get_tide_series_around

import csv

STAC_API_URL = "https://earth-search.aws.element84.com/v1"
STAC_COLLECTION = "sentinel-2-l2a"


def infer_year_from_pdf(pdf_path: str, source_dir: str | None = None) -> int | None:
    # year folder directly under the source map folder, e.g. <KHOA_SOURCE_DIR>/2017/...
    if source_dir:
        rel = os.path.relpath(pdf_path, source_dir).split(os.sep)
        if len(rel) > 1 and re.fullmatch(r"\d{4}", rel[0]):
            return int(rel[0])

    m2 = re.search(r"(19|20)\d{2}", pdf_path)
    if m2:
        return int(m2.group(0))

    return None


def _scale_to_uint8(band, min_percent=2, max_percent=98):
    band = band.astype(np.float32)

    valid = band > 0
    if np.count_nonzero(valid) < 10:
        vmin, vmax = band.min(), band.max()
    else:
        vmin, vmax = np.percentile(band[valid], [min_percent, max_percent])

    if vmax <= vmin:
        vmax = vmin + 1.0

    band_scaled = (band - vmin) / (vmax - vmin)
    band_scaled = np.clip(band_scaled, 0.0, 1.0) * 255.0
    band_scaled[~valid] = 0

    return band_scaled.astype(np.uint8)


def bbox_from_row(row) -> list[float]:
    lat_min = min(row["lat_ll"], row["lat_lr"])
    lat_max = max(row["lat_ul"], row["lat_ur"])
    lon_min = min(row["lon_ul"], row["lon_ll"])
    lon_max = max(row["lon_ur"], row["lon_lr"])
    return [lon_min, lat_min, lon_max, lat_max]


def search_sentinel2_items(
    client: Client,
    bbox_lonlat: list[float],
    year: int | None,
    max_cloud: float = 15.0,
    expand_years: int = 0,
    max_items: int = 30,
):
    if year is not None:
        start_year = year - expand_years
        end_year = year + expand_years
        dt_range = f"{start_year}-01-01/{end_year}-12-31"
    else:
        dt_range = None

    search_kwargs = dict(
        collections=[STAC_COLLECTION],
        bbox=bbox_lonlat,
        max_items=max_items,
    )
    if dt_range:
        search_kwargs["datetime"] = dt_range

    search = client.search(**search_kwargs)
    items = list(search.items())
    print(f"  -> pass 1 (no cloud filter) scenes found: {len(items)}")

    items = [it for it in items if it.properties.get("eo:cloud_cover", 100) < max_cloud]
    print(f"  -> pass 2 (cloud < {max_cloud}%) scenes left: {len(items)}")

    if not items:
        items = list(search.items())

    return items


def pick_best_item(items):
    def score(item):
        props = item.properties
        cloud = props.get("eo:cloud_cover", 100.0)
        nodata = props.get("s2:nodata_pixel_percentage", 0.0)
        return cloud * 0.7 + nodata * 0.3

    return sorted(items, key=score)[0]


def get_tide_series_around(scene_local: dt.datetime):
    from tide_lookup import get_tide_series_around as _inner
    return _inner(scene_local)


def find_nearest_low_tide_from_csv(scene_time_utc: dt.datetime):
    if scene_time_utc.tzinfo is not None:
        scene_time_utc = scene_time_utc.astimezone(dt.timezone.utc).replace(tzinfo=None)

    scene_local = scene_time_utc + dt.timedelta(hours=9)

    df = get_tide_series_around(scene_local)
    if df is None or df.empty:
        return None

    df = df.sort_values("time").reset_index(drop=True)
    levels = df["tide_level"].values
    n = len(df)

    idxs = []
    for i in range(1, n - 1):
        left = levels[i - 1]
        mid = levels[i]
        right = levels[i + 1]
        is_local_min = (
            (mid <= left and mid < right) or
            (mid < left and mid <= right)
        )
        if is_local_min:
            idxs.append(i)

    if not idxs:
        min_val = levels.min()
        idxs = [i for i, v in enumerate(levels) if v == min_val]

    lows = df.iloc[idxs].copy()
    lows["delta_min"] = (lows["time"] - scene_local).abs().dt.total_seconds() / 60.0

    best = lows.sort_values("delta_min").iloc[0]

    return {
        "best_low_time_local": best["time"],
        "best_low_level_cm": float(best["tide_level"]),
        "delta_minute": float(best["delta_min"]),
    }


def pick_best_item_by_tide(items, cloud_thresholds=[5, 10, 20, 50]):
    filtered = None
    for th in cloud_thresholds:
        tmp = [it for it in items if it.properties.get("eo:cloud_cover", 999) <= th]
        if tmp:
            filtered = tmp
            print(f"  -> kept {len(tmp)} scenes with cloud <= {th}%")
            break

    if filtered is None:
        print("  -> (warning) cloud filtering failed, using all candidates")
        filtered = items

    scored = []
    for it in filtered:
        scene_dt_utc = it.datetime
        if scene_dt_utc is None:
            dt_str = it.properties.get("datetime")
            if dt_str is None:
                continue
            scene_dt_utc = pd.to_datetime(dt_str).to_pydatetime()

        tide_info = find_nearest_low_tide_from_csv(scene_dt_utc)
        if tide_info is None:
            continue

        cloud = it.properties.get("eo:cloud_cover", 999)

        scored.append({
            "item": it,
            "tide_info": tide_info,
            "delta_minute": tide_info["delta_minute"],
            "cloud": cloud,
        })

    if not scored:
        return None, None

    best = sorted(scored, key=lambda x: (x["delta_minute"], x["cloud"]))[0]
    return best["item"], best["tide_info"]


def download_s2_multiband_10m(item, bbox_lonlat, out_path: Path):

    TARGET_BANDS = [
        "red", "green", "blue", "nir",
        "rededge1", "rededge2", "rededge3",
        "swir16", "swir22",
    ]

    assets = item.assets

    hrefs = []
    for key in TARGET_BANDS:
        if key not in assets:
            print(f"  -> warning: the STAC item has no '{key}' asset, skipping.")
            continue
        hrefs.append((key, assets[key].href))

    if not hrefs:
        raise RuntimeError("No band was selected. Check the asset keys of the STAC item.")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    ref_key, ref_href = hrefs[0]
    with rasterio.open(ref_href) as ref_src:
        bbox_src = transform_bounds(
            "EPSG:4326",
            ref_src.crs,
            *bbox_lonlat,
            densify_pts=21,
        )

        float_window = from_bounds(*bbox_src, transform=ref_src.transform)

        fixed_window = rasterio.windows.Window(
            col_off=np.floor(float_window.col_off),
            row_off=np.floor(float_window.row_off),
            width=np.ceil(float_window.width),
            height=np.ceil(float_window.height),
        )

        height = int(fixed_window.height)
        width = int(fixed_window.width)

        profile = ref_src.profile
        profile.update(
            height=height,
            width=width,
            count=len(hrefs),
            driver="GTiff",
            tiled=True,
            transform=ref_src.window_transform(fixed_window),
        )

        ref_res_x = abs(ref_src.transform.a)
        ref_res_y = abs(ref_src.transform.e)

    band_list = []

    for band_idx, (key, href) in enumerate(hrefs, start=1):
        with rasterio.open(href) as src:
            res_x = abs(src.transform.a)
            res_y = abs(src.transform.e)

            bbox_src = transform_bounds(
                "EPSG:4326",
                src.crs,
                *bbox_lonlat,
                densify_pts=21,
            )
            float_window = from_bounds(*bbox_src, transform=src.transform)

            band_window = rasterio.windows.Window(
                col_off=np.floor(float_window.col_off),
                row_off=np.floor(float_window.row_off),
                width=np.ceil(float_window.width),
                height=np.ceil(float_window.height),
            )

            same_res = (
                np.isclose(res_x, ref_res_x, rtol=1e-3, atol=1e-6)
                and np.isclose(res_y, ref_res_y, rtol=1e-3, atol=1e-6)
            )

            if same_res:
                arr = src.read(
                    1,
                    window=band_window,
                    boundless=True,
                    fill_value=0,
                    out_shape=(height, width),
                    resampling=Resampling.nearest,
                )
            else:
                arr = src.read(
                    1,
                    window=band_window,
                    boundless=True,
                    fill_value=0,
                    out_shape=(height, width),
                    resampling=Resampling.bilinear,
                )

            band_list.append(arr)

    arr = np.stack(band_list, axis=0)
    profile.update(dtype=arr.dtype)

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr)

        for i, (key, _) in enumerate(hrefs, start=1):
            dst.set_band_description(i, key)

    print(f"  -> saved multiband GeoTIFF: {out_path}")
    print(f"     band order: {[key for key, _ in hrefs]}")
    print(f"     final pixel size: width={width}, height={height}")


def run(csv_path: str, out_root: str,
        source_dir: str | None = None,
        max_rows: int | None = None,
        start_row: int = 0):
    df = pd.read_csv(csv_path)
    client = Client.open(STAC_API_URL)

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if "image_file" not in df.columns:
        raise ValueError("overlays_meta.csv has no 'image_file' column.")
    png_col = "image_file"
    print(f"[mapping] using '{png_col}' as the PNG column")

    mapping_rows = []

    for idx, row in df.iterrows():

        if idx < start_row:
            continue

        if max_rows is not None and (idx - start_row) >= max_rows:
            break

        pdf_file = row["pdf_file"]
        year = infer_year_from_pdf(pdf_file, source_dir)
        bbox = bbox_from_row(row)
        if np.any(np.isnan(bbox)):
            print("  -> bbox of this row is NaN, skipping.")
            continue

        png_file = row[png_col]
        png_name = Path(png_file).name
        tif_name = Path(png_name).with_suffix(".tif").name

        if "center_lat" in row:
            center_lat = row["center_lat"]
            center_lon = row["center_lon"]
        else:
            center_lat = (row["lat_ul"] + row["lat_ur"] +
                          row["lat_ll"] + row["lat_lr"]) / 4.0
            center_lon = (row["lon_ul"] + row["lon_ur"] +
                          row["lon_ll"] + row["lon_lr"]) / 4.0

        print(f"\n[{idx}] PDF: {pdf_file}")
        print(f"     year={year}, bbox={bbox}")
        print(f"     PNG: {png_file}")
        print(f"     TIF name: {tif_name}")

        items = search_sentinel2_items(
            client,
            bbox_lonlat=bbox,
            year=year,
            max_cloud=50.0,
            expand_years=0,
            max_items=50,
        )

        if not items:
            print("  -> no L2A scene in this year, widening to ±3 years")
            items = search_sentinel2_items(
                client,
                bbox_lonlat=bbox,
                year=year,
                max_cloud=50.0,
                expand_years=3,
                max_items=50,
            )

        if not items:
            print("  -> no scene for this bbox/year")
            continue

        item, tide_info = pick_best_item_by_tide(items)

        if item is None:
            print("  -> low-tide selection failed, selecting by cloud cover")
            item = pick_best_item(items)
            tide_info = None
        else:
            print("  -> low-tide selection succeeded")
            print(f"     low-tide time (local): {tide_info['best_low_time_local']}")
            print(f"     difference from low tide (min): {tide_info['delta_minute']:.1f}")

        cloud = item.properties.get("eo:cloud_cover", None)
        scene_id = item.id
        scene_datetime_utc = item.datetime

        print(f"  -> selected scene ID: {scene_id}")
        print(f"     cloud cover={cloud}")

        out_path = out_root / tif_name
        download_s2_multiband_10m(item, bbox, out_path)

        with rasterio.open(out_path) as src:
            tif_width = src.width
            tif_height = src.height
            tif_crs = src.crs.to_string()
            tif_res_x, tif_res_y = src.res

        mapping_rows.append({
            "pdf_file": pdf_file,
            "png_file": png_file,
            "tif_path": str(out_path),
            "scene_id": scene_id,
            "scene_datetime_utc": scene_datetime_utc.isoformat() if scene_datetime_utc else None,
            "cloud_cover": cloud,
            "tide_low_time_local": tide_info["best_low_time_local"] if tide_info else None,
            "tide_low_delta_min": tide_info["delta_minute"] if tide_info else None,
            "bbox_min_lon": bbox[0],
            "bbox_min_lat": bbox[1],
            "bbox_max_lon": bbox[2],
            "bbox_max_lat": bbox[3],
            "tif_width": tif_width,
            "tif_height": tif_height,
            "tif_crs": tif_crs,
            "tif_res_x": tif_res_x,
            "tif_res_y": tif_res_y,
            "center_lat": center_lat,
            "center_lon": center_lon,
        })

    mapping_df = pd.DataFrame(mapping_rows)
    mapping_df.to_csv("mapping.csv", index=False, encoding="utf-8-sig")
    print("\nmapping.csv saved")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Example: python 03_download_sat.py --csv overlays_meta.csv --out-root ./sat_final --source-dir <KHOA_SOURCE_DIR>")
    ap.add_argument("--csv", default="overlays_meta.csv", help="overlay table with image_file and pdf_file columns")
    ap.add_argument("--out-root", default="./sat_final")
    ap.add_argument("--source-dir", required=True, help="folder of the KHOA source map PDFs (<KHOA_SOURCE_DIR>), with one folder per year")
    a = ap.parse_args()
    run(a.csv, a.out_root, source_dir=a.source_dir)

    run(CSV_PATH, OUT_ROOT, max_rows=None, start_row=0)