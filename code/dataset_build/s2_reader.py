"""Sentinel-2 nine-band reader of the image mosaics; the 20 m bands are warped bilinearly onto the 10 m window of the red band."""
from pathlib import Path

import numpy as np
import rasterio
import rasterio.windows
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

TARGET_BANDS = [
    "red", "green", "blue", "nir",
    "rededge1", "rededge2", "rededge3",
    "swir16", "swir22",
]


def _fixed_window(bbox_lonlat, src):
    """Window rule of code/pipeline/03_download_sat.py (floor offsets, ceil sizes)."""
    bbox_src = transform_bounds("EPSG:4326", src.crs, *bbox_lonlat, densify_pts=21)
    float_window = from_bounds(*bbox_src, transform=src.transform)
    return rasterio.windows.Window(
        col_off=np.floor(float_window.col_off),
        row_off=np.floor(float_window.row_off),
        width=np.ceil(float_window.width),
        height=np.ceil(float_window.height),
    )


def read_s2_multiband_10m(item, bbox_lonlat):
    assets = item.assets
    hrefs = []
    for key in TARGET_BANDS:
        if key not in assets:
            print(f"  -> warning: the STAC item has no '{key}' asset, skipping.")
            continue
        hrefs.append((key, assets[key].href))
    if not hrefs:
        raise RuntimeError("No band was selected. Check the asset keys of the STAC item.")

    ref_key, ref_href = hrefs[0]
    with rasterio.open(ref_href) as ref_src:
        fixed_window = _fixed_window(bbox_lonlat, ref_src)
        height = int(fixed_window.height)
        width = int(fixed_window.width)
        dst_transform = ref_src.window_transform(fixed_window)
        dst_crs = ref_src.crs
        profile = ref_src.profile
        profile.update(
            height=height,
            width=width,
            count=len(hrefs),
            driver="GTiff",
            tiled=True,
            transform=dst_transform,
        )
        ref_res_x = abs(ref_src.transform.a)
        ref_res_y = abs(ref_src.transform.e)

    band_list = []
    for key, href in hrefs:
        with rasterio.open(href) as src:
            res_x = abs(src.transform.a)
            res_y = abs(src.transform.e)
            same_res = (
                np.isclose(res_x, ref_res_x, rtol=1e-3, atol=1e-6)
                and np.isclose(res_y, ref_res_y, rtol=1e-3, atol=1e-6)
            )
            if same_res:
                band_window = _fixed_window(bbox_lonlat, src)
                arr = src.read(
                    1,
                    window=band_window,
                    boundless=True,
                    fill_value=0,
                    out_shape=(height, width),
                    resampling=Resampling.nearest,
                )
            else:
                # 20 m band: warp onto the 10 m window grid itself (bilinear)
                src_nodata = src.nodata if src.nodata is not None else 0
                with WarpedVRT(
                    src,
                    crs=dst_crs,
                    transform=dst_transform,
                    width=width,
                    height=height,
                    resampling=Resampling.bilinear,
                    src_nodata=src_nodata,
                    nodata=0,
                ) as vrt:
                    arr = vrt.read(1)
            band_list.append(arr)

    arr = np.stack(band_list, axis=0)
    profile.update(dtype=arr.dtype)
    return arr, profile, [k for k, _ in hrefs]


def download_s2_multiband_10m(item, bbox_lonlat, out_path: Path):
    out_path = Path(out_path)
    arr, profile, keys = read_s2_multiband_10m(item, bbox_lonlat)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr)
        for i, key in enumerate(keys, start=1):
            dst.set_band_description(i, key)
    print(f"  -> saved multiband GeoTIFF: {out_path}")
    print(f"     band order: {keys}")
    print(f"     final pixel size: width={arr.shape[2]}, height={arr.shape[1]}")
