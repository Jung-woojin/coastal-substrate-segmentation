from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
from PIL import Image
from rasterio.crs import CRS
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject, transform_bounds


TILE_SIZE = 256
RESOLUTION = 10.0
STRIDE = 256
GT_IGNORE = 255
SAT_DEFAULT_NODATA = 0
DROP_RATIO = 0.60
FINE_FACTOR = 5
FINE_RES = RESOLUTION / FINE_FACTOR
GT_IGNORE_BLOCK_RATIO = 0.50
TARGET_CRS = CRS.from_epsg(32652)

GT_REMAP: Dict[int, int] = {i: i + 1 for i in range(0, 11)}
GT_REMAP[GT_IGNORE] = GT_IGNORE

GT_CLASS_NAMES = {
    0: "background",
    1: "sand",
    2: "gravel",
    3: "mud",
    4: "rock",
    5: "river",
    6: "road",
    7: "ttp",
    8: "soil",
    9: "building",
    10: "farmland",
    11: "forest",
    255: "ignore",
}

GT_PREVIEW_PALETTE = {
    0: (0, 0, 0),
    1: (255, 255, 0),
    2: (160, 82, 45),
    3: (148, 0, 211),
    4: (128, 128, 128),
    5: (0, 191, 255),
    6: (220, 220, 220),
    7: (255, 165, 0),
    8: (210, 105, 30),
    9: (40, 40, 40),
    10: (124, 252, 0),
    11: (34, 139, 34),
    255: (255, 0, 255),
}


@dataclass
class SceneInfo:
    scene_id: str
    file_type: str
    path: str
    crs: str
    width: int
    height: int
    count: int
    dtype: str
    nodata: Optional[float]
    res_x: float
    res_y: float
    left: float
    bottom: float
    right: float
    top: float
    transform_a: float
    transform_b: float
    transform_c: float
    transform_d: float
    transform_e: float
    transform_f: float

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        return (self.left, self.bottom, self.right, self.top)

    @property
    def transform(self) -> Affine:
        return Affine(
            self.transform_a,
            self.transform_b,
            self.transform_c,
            self.transform_d,
            self.transform_e,
            self.transform_f,
        )


@dataclass
class TileInfo:
    tile_id: str
    col: int
    row: int
    left: float
    bottom: float
    right: float
    top: float
    width: int
    height: int
    res_x: float
    res_y: float
    sat_overlap_count: int
    gt_overlap_count: int
    sat_tile_path: str = ""
    gt_tile_path: str = ""
    sat_preview_path: str = ""
    gt_preview_path: str = ""
    sat_nodata_ratio: float = 1.0
    gt_ignore_ratio: float = 1.0

    @property
    def transform(self) -> Affine:
        return from_origin(self.left, self.top, self.res_x, self.res_y)


def scene_id_from_name(path: Path, is_gt: bool) -> str:
    stem = path.stem
    return stem[:-6] if is_gt and stem.endswith("_label") else stem


def overlaps(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    a_left, a_bottom, a_right, a_top = a
    b_left, b_bottom, b_right, b_top = b
    return not (a_right <= b_left or a_left >= b_right or a_top <= b_bottom or a_bottom >= b_top)


def align_floor(v: float, step: float) -> float:
    return math.floor(v / step) * step


def align_ceil(v: float, step: float) -> float:
    return math.ceil(v / step) * step


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_scene_info(path: Path, file_type: str) -> SceneInfo:
    with rasterio.open(path) as src:
        t = src.transform
        return SceneInfo(
            scene_id=scene_id_from_name(path, is_gt=(file_type == "gt")),
            file_type=file_type,
            path=str(path),
            crs=str(src.crs),
            width=src.width,
            height=src.height,
            count=src.count,
            dtype=src.dtypes[0],
            nodata=None if src.nodata is None else float(src.nodata),
            res_x=float(src.res[0]),
            res_y=float(src.res[1]),
            left=float(src.bounds.left),
            bottom=float(src.bounds.bottom),
            right=float(src.bounds.right),
            top=float(src.bounds.top),
            transform_a=float(t.a),
            transform_b=float(t.b),
            transform_c=float(t.c),
            transform_d=float(t.d),
            transform_e=float(t.e),
            transform_f=float(t.f),
        )


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
    if not rows:
        return
    ensure_dir(path.parent)
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_scene_indices(root_dir: Path) -> Tuple[List[SceneInfo], List[SceneInfo]]:
    sat_dir = root_dir / "sat_final"
    gt_dir = root_dir / "label_scene"
    if not sat_dir.exists():
        raise FileNotFoundError(f"sat directory not found: {sat_dir}")
    if not gt_dir.exists():
        raise FileNotFoundError(f"gt directory not found: {gt_dir}")

    sat_files = sorted(sat_dir.rglob("*.tif"))
    gt_files = sorted(gt_dir.rglob("*.tif"))
    sat_infos = [read_scene_info(p, "sat") for p in sat_files]
    gt_infos = [read_scene_info(p, "gt") for p in gt_files]
    return sat_infos, gt_infos


def validate_satellite_scenes(sat_infos: Sequence[SceneInfo]) -> Tuple[int, str]:
    if not sat_infos:
        raise RuntimeError("No satellite scenes found.")

    band_count = sat_infos[0].count
    dtype = sat_infos[0].dtype
    crs = sat_infos[0].crs
    res = (sat_infos[0].res_x, sat_infos[0].res_y)

    for s in sat_infos:
        if s.crs != crs:
            raise RuntimeError(f"Mixed satellite CRS not supported: {s.path} -> {s.crs}, expected {crs}")
        if s.count != band_count:
            raise RuntimeError(f"Mixed satellite band counts not supported: {s.path} -> {s.count}, expected {band_count}")
        if s.dtype != dtype:
            raise RuntimeError(f"Mixed satellite dtype not supported: {s.path} -> {s.dtype}, expected {dtype}")
        if not np.isclose([s.res_x, s.res_y], res).all():
            raise RuntimeError(f"Mixed satellite resolution not supported: {s.path} -> {(s.res_x, s.res_y)}, expected {res}")

    return band_count, dtype


def build_gt_lookup(gt_infos: Sequence[SceneInfo]) -> Dict[str, List[SceneInfo]]:
    lookup: Dict[str, List[SceneInfo]] = {}
    for g in gt_infos:
        lookup.setdefault(g.scene_id, []).append(g)
    return lookup


def build_global_grid(sat_infos: Sequence[SceneInfo]) -> Tuple[float, float, int, int]:
    minx = min(s.left for s in sat_infos)
    miny = min(s.bottom for s in sat_infos)
    maxx = max(s.right for s in sat_infos)
    maxy = max(s.top for s in sat_infos)

    step = RESOLUTION
    minx = align_floor(minx, step)
    miny = align_floor(miny, step)
    maxx = align_ceil(maxx, step)
    maxy = align_ceil(maxy, step)

    tile_span = TILE_SIZE * RESOLUTION
    ncols = math.ceil((maxx - minx) / tile_span)
    nrows = math.ceil((maxy - miny) / tile_span)
    return minx, maxy, ncols, nrows


def select_overlapping_scenes(
    scenes: Sequence[SceneInfo],
    tile_bounds: Tuple[float, float, float, float],
) -> List[SceneInfo]:
    return [s for s in scenes if overlaps(s.bounds, tile_bounds)]


def get_output_profile(
    width: int,
    height: int,
    count: int,
    dtype: str,
    crs: CRS,
    transform: Affine,
    nodata: Optional[float],
) -> dict:
    return {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": count,
        "dtype": dtype,
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }


def merge_satellite_tile(
    sat_scenes: Sequence[SceneInfo],
    tile_transform: Affine,
    sat_band_count: int,
    sat_dtype: str,
    out_shape: Tuple[int, int],
    dst_crs: CRS,
) -> Tuple[np.ndarray, float]:
    h, w = out_shape
    nodata_value = SAT_DEFAULT_NODATA
    tile = np.full((sat_band_count, h, w), nodata_value, dtype=np.dtype(sat_dtype))

    filled_mask = np.zeros((h, w), dtype=bool)

    for scene in sat_scenes:
        with rasterio.open(scene.path) as src:
            scene_nodata = src.nodata if src.nodata is not None else nodata_value

            temp = np.full((sat_band_count, h, w), nodata_value, dtype=np.dtype(sat_dtype))

            for b in range(1, sat_band_count + 1):
                reproject(
                    source=rasterio.band(src, b),
                    destination=temp[b - 1],
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=scene_nodata,
                    dst_transform=tile_transform,
                    dst_crs=dst_crs,
                    dst_nodata=nodata_value,
                    resampling=Resampling.nearest,
                )

            temp_valid = np.any(temp != nodata_value, axis=0)

            copy_mask = temp_valid & (~filled_mask)
            if np.any(copy_mask):
                for bi in range(sat_band_count):
                    tile[bi, copy_mask] = temp[bi, copy_mask]
                filled_mask[copy_mask] = True

    nodata_ratio = 1.0 - float(filled_mask.mean())
    return tile, nodata_ratio


def reduce_gt_fine_to_10m(fine_arr: np.ndarray) -> np.ndarray:
    out_h = fine_arr.shape[0] // FINE_FACTOR
    out_w = fine_arr.shape[1] // FINE_FACTOR
    reshaped = fine_arr.reshape(out_h, FINE_FACTOR, out_w, FINE_FACTOR).transpose(0, 2, 1, 3)
    out = np.full((out_h, out_w), GT_IGNORE, dtype=np.uint8)

    for r in range(out_h):
        for c in range(out_w):
            block = reshaped[r, c].reshape(-1)
            ignore_ratio = np.mean(block == GT_IGNORE)
            if ignore_ratio >= GT_IGNORE_BLOCK_RATIO:
                out[r, c] = GT_IGNORE
                continue

            valid = block[block != GT_IGNORE]
            if valid.size == 0:
                out[r, c] = GT_IGNORE
                continue

            counts = np.bincount(valid.astype(np.int16), minlength=11)
            cls = int(np.argmax(counts))
            out[r, c] = np.uint8(GT_REMAP.get(cls, GT_IGNORE))
    return out


def merge_gt_tile(
    gt_scenes: Sequence[SceneInfo],
    tile_transform: Affine,
    out_shape: Tuple[int, int],
    dst_crs: CRS,
) -> Tuple[np.ndarray, float]:
    out_h, out_w = out_shape
    fine_h = out_h * FINE_FACTOR
    fine_w = out_w * FINE_FACTOR
    fine_transform = from_origin(tile_transform.c, tile_transform.f, FINE_RES, FINE_RES)

    fine = np.full((fine_h, fine_w), GT_IGNORE, dtype=np.uint8)
    filled_mask = np.zeros((fine_h, fine_w), dtype=bool)

    for scene in gt_scenes:
        with rasterio.open(scene.path) as src:
            src_nodata = src.nodata if src.nodata is not None else GT_IGNORE

            temp = np.full((fine_h, fine_w), GT_IGNORE, dtype=np.uint8)

            reproject(
                source=rasterio.band(src, 1),
                destination=temp,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src_nodata,
                dst_transform=fine_transform,
                dst_crs=dst_crs,
                dst_nodata=GT_IGNORE,
                resampling=Resampling.nearest,
            )

            temp_valid = temp != GT_IGNORE
            copy_mask = temp_valid & (~filled_mask)

            if np.any(copy_mask):
                fine[copy_mask] = temp[copy_mask]
                filled_mask[copy_mask] = True

    tile = reduce_gt_fine_to_10m(fine)
    ignore_ratio = float(np.mean(tile == GT_IGNORE))
    return tile, ignore_ratio

def to_uint8_no_normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr, 0, 255)
    return arr.astype(np.uint8)

def normalize_to_uint8(arr, nodata_mask=None):
    arr = arr.astype(np.float32)

    if nodata_mask is not None:
        valid = ~nodata_mask
    else:
        valid = np.ones(arr.shape, dtype=bool)

    values = arr[valid]

    if values.size < 100:
        return np.zeros(arr.shape, dtype=np.uint8)

    lo, hi = np.percentile(values, [2, 98])

    if hi - lo < 1e-5:
        return np.zeros(arr.shape, dtype=np.uint8)

    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return (scaled * 255).astype(np.uint8)


def make_sat_preview(tile: np.ndarray, out_path: Path, nodata_value: float = SAT_DEFAULT_NODATA) -> None:
    band_count = tile.shape[0]
    if band_count >= 3:
        band_indices = [1, 2, 3]
    elif band_count == 2:
        band_indices = [1, 2, 2]
    else:
        band_indices = [1, 1, 1]

    rgb = []
    for idx in band_indices:
        band = tile[idx - 1]
        rgb.append(to_uint8_no_normalize(band))
    img = np.stack(rgb, axis=-1)
    Image.fromarray(img).save(out_path)


def make_gt_preview(label_tile: np.ndarray, out_path: Path) -> None:
    rgb = np.zeros((label_tile.shape[0], label_tile.shape[1], 3), dtype=np.uint8)
    for val, color in GT_PREVIEW_PALETTE.items():
        rgb[label_tile == val] = np.array(color, dtype=np.uint8)
    Image.fromarray(rgb).save(out_path)


def run(root_dir: Path, out_dir: Path) -> None:
    sat_infos, gt_infos = build_scene_indices(root_dir)
    sat_band_count, sat_dtype = validate_satellite_scenes(sat_infos)

    csv_dir = out_dir / "csv"
    ensure_dir(csv_dir)
    write_csv(csv_dir / "sat_scene_index.csv", [asdict(s) for s in sat_infos])
    write_csv(csv_dir / "gt_scene_index.csv", [asdict(g) for g in gt_infos])

    gt_lookup = build_gt_lookup(gt_infos)

    matched_sat_infos = [s for s in sat_infos if s.scene_id in gt_lookup]
    if not matched_sat_infos:
        raise RuntimeError("No matched satellite/GT scene ids found.")

    global_minx, global_maxy, ncols, nrows = build_global_grid(matched_sat_infos)

    sat_tile_dir = out_dir / "sat_tif"
    gt_tile_dir = out_dir / "gt_tif"
    sat_preview_dir = out_dir / "preview_sat"
    gt_preview_dir = out_dir / "preview_gt"
    for p in [sat_tile_dir, gt_tile_dir, sat_preview_dir, gt_preview_dir]:
        ensure_dir(p)

    tile_rows: List[dict] = []
    skipped_rows: List[dict] = []

    tile_span = TILE_SIZE * RESOLUTION
    total_tiles = ncols * nrows
    processed = 0
    kept = 0

    for row in range(0, nrows, STRIDE // TILE_SIZE):
        for col in range(0, ncols, STRIDE // TILE_SIZE):
            processed += 1
            left = global_minx + col * tile_span
            top = global_maxy - row * tile_span
            right = left + tile_span
            bottom = top - tile_span
            tile_bounds = (left, bottom, right, top)
            tile_id = f"tile_r{row:05d}_c{col:05d}"
            tile_info = TileInfo(
                tile_id=tile_id,
                col=col,
                row=row,
                left=left,
                bottom=bottom,
                right=right,
                top=top,
                width=TILE_SIZE,
                height=TILE_SIZE,
                res_x=RESOLUTION,
                res_y=RESOLUTION,
                sat_overlap_count=0,
                gt_overlap_count=0,
            )

            sat_overlaps = select_overlapping_scenes(matched_sat_infos, tile_bounds)
            if not sat_overlaps:
                skipped_rows.append({
                    "tile_id": tile_id,
                    "reason": "no_sat_overlap",
                    "left": left,
                    "bottom": bottom,
                    "right": right,
                    "top": top,
                })
                continue

            matching_scene_ids = {s.scene_id for s in sat_overlaps}
            candidate_gt_scenes = [g for sid in matching_scene_ids for g in gt_lookup.get(sid, [])]
            gt_overlaps: List[SceneInfo] = []
            for g in candidate_gt_scenes:
                g_bounds_utm = transform_bounds(g.crs, TARGET_CRS, *g.bounds, densify_pts=21)
                if overlaps(g_bounds_utm, tile_bounds):
                    gt_overlaps.append(g)

            if not gt_overlaps:
                skipped_rows.append({
                    "tile_id": tile_id,
                    "reason": "no_gt_overlap",
                    "left": left,
                    "bottom": bottom,
                    "right": right,
                    "top": top,
                })
                continue

            tile_info.sat_overlap_count = len(sat_overlaps)
            tile_info.gt_overlap_count = len(gt_overlaps)
            if len(sat_overlaps) > 1 or len(gt_overlaps) > 1:
                print(
                    f"[MERGE] {tile_id} | sat_overlaps={len(sat_overlaps)} | gt_overlaps={len(gt_overlaps)}"
                )
            transform = tile_info.transform

            sat_tile, sat_nodata_ratio = merge_satellite_tile(
                sat_overlaps,
                transform,
                sat_band_count=sat_band_count,
                sat_dtype=sat_dtype,
                out_shape=(TILE_SIZE, TILE_SIZE),
                dst_crs=TARGET_CRS,
            )
            tile_info.sat_nodata_ratio = sat_nodata_ratio
            if sat_nodata_ratio >= DROP_RATIO:
                skipped_rows.append({
                    "tile_id": tile_id,
                    "reason": "sat_nodata_ge_80pct",
                    "sat_nodata_ratio": sat_nodata_ratio,
                    "left": left,
                    "bottom": bottom,
                    "right": right,
                    "top": top,
                })
                continue

            gt_tile, gt_ignore_ratio = merge_gt_tile(
                gt_overlaps,
                transform,
                out_shape=(TILE_SIZE, TILE_SIZE),
                dst_crs=TARGET_CRS,
            )

            sat_valid_mask = np.any(sat_tile != SAT_DEFAULT_NODATA, axis=0)
            gt_tile[~sat_valid_mask] = GT_IGNORE

            gt_ignore_ratio = float(np.mean(gt_tile == GT_IGNORE))
            tile_info.gt_ignore_ratio = gt_ignore_ratio

            if gt_ignore_ratio >= DROP_RATIO:
                skipped_rows.append({
                    "tile_id": tile_id,
                    "reason": "gt_ignore_ge_80pct_after_sat_mask",
                    "gt_ignore_ratio": gt_ignore_ratio,
                    "left": left,
                    "bottom": bottom,
                    "right": right,
                    "top": top,
                })
                continue

            sat_tile_path = sat_tile_dir / f"{tile_id}_sat.tif"
            gt_tile_path = gt_tile_dir / f"{tile_id}_gt.tif"
            sat_preview_path = sat_preview_dir / f"{tile_id}_sat.png"
            gt_preview_path = gt_preview_dir / f"{tile_id}_gt.png"

            sat_profile = get_output_profile(
                width=TILE_SIZE,
                height=TILE_SIZE,
                count=sat_band_count,
                dtype=sat_dtype,
                crs=TARGET_CRS,
                transform=transform,
                nodata=SAT_DEFAULT_NODATA,
            )
            with rasterio.open(sat_tile_path, "w", **sat_profile) as dst:
                dst.write(sat_tile)

            gt_profile = get_output_profile(
                width=TILE_SIZE,
                height=TILE_SIZE,
                count=1,
                dtype="uint8",
                crs=TARGET_CRS,
                transform=transform,
                nodata=GT_IGNORE,
            )
            with rasterio.open(gt_tile_path, "w", **gt_profile) as dst:
                dst.write(gt_tile, 1)

            make_sat_preview(sat_tile, sat_preview_path)
            make_gt_preview(gt_tile, gt_preview_path)

            tile_info.sat_tile_path = str(sat_tile_path)
            tile_info.gt_tile_path = str(gt_tile_path)
            tile_info.sat_preview_path = str(sat_preview_path)
            tile_info.gt_preview_path = str(gt_preview_path)
            tile_rows.append(asdict(tile_info))
            kept += 1

            if processed % 20 == 0 or kept == 1:
                print(f"[INFO] processed={processed}/{total_tiles}, kept={kept}, last={tile_id}")

    write_csv(csv_dir / "tile_index_kept.csv", tile_rows)
    if skipped_rows:
        write_csv(csv_dir / "tile_index_skipped.csv", skipped_rows)

    summary = {
        "matched_sat_scene_count": len(matched_sat_infos),
        "gt_scene_count": len(gt_infos),
        "sat_band_count": sat_band_count,
        "sat_dtype": sat_dtype,
        "global_minx": global_minx,
        "global_maxy": global_maxy,
        "grid_ncols": ncols,
        "grid_nrows": nrows,
        "processed_tiles": processed,
        "kept_tiles": kept,
        "dropped_tiles": processed - kept,
        "tile_size": TILE_SIZE,
        "resolution": RESOLUTION,
        "stride": STRIDE,
        "fine_factor": FINE_FACTOR,
        "gt_ignore_block_ratio": GT_IGNORE_BLOCK_RATIO,
        "drop_ratio": DROP_RATIO,
    }
    write_csv(csv_dir / "run_summary.csv", [summary])
    print("[DONE] finished tile generation")
    print(f"[DONE] kept tiles: {kept}")
    print(f"[DONE] outputs: {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate fixed-grid satellite/GT tile pairs without building a full mosaic on disk."
    )
    parser.add_argument(
        "--root-dir",
        required=True,
        help="Root folder containing sat_final/ and label_scene/",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory. Defaults to <root-dir>/tiles",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    root_dir = Path(args.root_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (root_dir / "tiles")
    run(root_dir=root_dir, out_dir=out_dir)
