import io
import re
from pathlib import Path
import random
import csv

import fitz
import numpy as np
from PIL import Image
import cv2
import rasterio
from rasterio.transform import from_bounds


IGNORE = 255
RENDER_DPI = 200

HIGHLIGHT_COLOR = (57, 255, 20)

LAND_RGB_TOL_DEFAULT = 3
SEA_RGB_TOL = 7

LAND_RGB_TOL_PER_CLASS = {
    "land_road": 3,
}

CLASS_ORDER = [
    "sand", "gravel", "mud", "rock", "river", "road",
    "ttp", "soil", "building", "farmland", "forest"
]

CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_ORDER)}

LAND_LABELS = {
    "land_gravel": "land gravel",
    "land_river": "river",
    "land_mud": "land mud",
    "land_road": "road",
    "land_rock": "rock",
    "land_ttp": "TTP",
    "land_sand_beach": "sand beach",
    "land_riprap": "riprap",
    "land_soil": "soil",
    "land_building": "building",
    "land_farmland": "farmland",
    "land_forest": "forest",
}

LAND_RGB_MEANS = {
    "land_gravel": np.array([2, 106, 133], dtype=np.float32),
    "land_river": np.array([37, 168, 224], dtype=np.float32),
    "land_mud": np.array([253, 196, 11], dtype=np.float32),
    "land_road": np.array([213, 214, 216], dtype=np.float32),
    "land_rock": np.array([245, 152, 154], dtype=np.float32),
    "land_ttp": np.array([166, 173, 213], dtype=np.float32),
    "land_sand_beach": np.array([245, 239, 184], dtype=np.float32),
    "land_riprap": np.array([193, 160, 203], dtype=np.float32),
    "land_soil": np.array([246, 152, 42], dtype=np.float32),
    "land_building": np.array([155, 165, 171], dtype=np.float32),
    "land_farmland": np.array([215, 226, 139], dtype=np.float32),
    "land_forest": np.array([151, 203, 100], dtype=np.float32),
}

LAND_EXTRA_COLORS = {
    "land_ttp": [
        (196, 198, 220),
    ],
    "land_river": [
        (40, 162, 208),
        (119, 187, 211),
        (146, 213, 242),
        (131, 197, 225),
        (150, 195, 255),
        (152, 196, 255),
        (153, 197, 255),
        (154, 198, 255),
        (155, 198, 255),
        (156, 199, 255),
        (158, 200, 255),
        (159, 200, 255),
        (160, 201, 255),
        (161, 201, 255),
        (162, 201, 255),
        (163, 201, 255),
        (164, 202, 255),
        (166, 201, 255),
        (148, 210, 238),
        (149, 211, 238),
        (42, 168, 220),
        (43, 168, 220),
        (44, 168, 220),
        (44, 168, 221),
        (45, 168, 220),
        (102, 156, 182),
        (103, 157, 183),
        (104, 158, 184),
    ],
    "land_building": [
        (179, 186, 192),
        (148, 160, 168),
        (190, 195, 198),
        (155, 163, 170),
    ],
    "land_road": [
        (204, 206, 209),
        (220, 219, 220),
        (233, 235, 237),
        (218, 220, 223),
        (200, 204, 208),
        (207, 210, 214),
        (234, 233, 231),
        (236, 234, 234),
        (237, 234, 236),
        (238, 234, 236),
        (239, 234, 238),
        (242, 232, 239),
        (243, 233, 242),
        (180, 183, 186),
    ],
    "land_soil": [
        (227, 176, 133),
        (240, 144, 65),
        (248, 153, 46),
        (235, 188, 134),
        (252, 198, 39),
        (249, 198, 49),
        (249, 196, 148),
        (250, 202, 146),
    ],
    "land_forest": [
        (141, 195, 113),
        (175, 202, 160),
        (188, 215, 163),
        (203, 228, 178),
        (162, 186, 149),
    ],
    "land_farmland": [
        (201, 215, 142),
        (209, 215, 176),
        (220, 226, 182),
        (234, 241, 197),
        (209, 215, 160),
    ],
    "land_rock": [
        (249, 189, 190),
    ],
    "land_gravel": [
        (178, 205, 235),
        (214, 230, 245),
        (24, 107, 134),
        (187, 204, 221),
    ],
    "land_mud": [
        (185, 171, 189),
        (179, 156, 182),
        (180, 157, 183),
        (159, 139, 158),
        (154, 132, 158),
        (175, 161, 181),
    ],
}

SEA_LABELS = {
    "sea_mud": "sea mud",
    "sea_sand": "sea sand",
    "sea_rock": "sea rock",
    "sea_gravel": "sea gravel",
}

SEA_SWATCH_PATHS = {
    "sea_mud": [
        "./palette/sea_mud_1.PNG",
        "./palette/sea_mud_2.PNG",
    ],
    "sea_sand": [
        "./palette/sea_sand_1.PNG",
        "./palette/sea_sand_2.PNG",
    ],
    "sea_rock": [
        "./palette/sea_rock_1.PNG",
        "./palette/sea_rock_2.PNG",
    ],
    "sea_gravel": [
        "./palette/sea_gravel_1.PNG",
        "./palette/sea_gravel_2.PNG",
    ],
}

FARMLAND_PATTERN_FOR_SAND = "./palette/land_farmland.PNG"

CLASS_COLORS = {
    "sand": (255, 255, 0),
    "gravel": (160, 82, 45),
    "mud": (148, 0, 211),
    "rock": (128, 128, 128),
    "river": (0, 191, 255),
    "road": (220, 220, 220),
    "ttp": (255, 165, 0),
    "soil": (210, 105, 30),
    "building": (40, 40, 40),
    "farmland": (124, 252, 0),
    "forest": (34, 139, 34),
}

DMS_PATTERN = re.compile(
    r"(?P<deg>\d{1,3})\s*[°˚]\s*(?P<min>[0-5]?\d)"
    r"(?:\s*['´]\s*(?P<sec>[0-5]?\d(?:\.\d+)?))?",
    re.UNICODE
)


def parse_dms_to_decimal(text: str):
    s = text.replace("\n", " ")
    m = DMS_PATTERN.search(s)
    if not m:
        return None

    deg = int(m.group("deg"))
    minute = int(m.group("min"))
    sec_str = m.group("sec")
    sec = float(sec_str) if sec_str is not None else 0.0

    return deg + (minute + sec / 60.0) / 60.0


def extract_bbox_from_pdf(pdf_path: str):
    doc = fitz.open(pdf_path)
    page = doc[0]
    W = float(page.rect.width)
    H = float(page.rect.height)

    blocks = page.get_text("blocks")

    lat_candidates = []
    lon_candidates = []

    for b in blocks:
        x0, y0, x1, y1, text, *_ = b
        val = parse_dms_to_decimal(text)
        if val is None:
            continue

        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        nx = cx / W
        ny = cy / H

        t_upper = text.upper()

        has_N = ("N" in t_upper) or ("S" in t_upper)
        has_E = ("E" in t_upper) or ("W" in t_upper)

        if has_N and not has_E:
            lat_candidates.append((val, cx, cy, nx, ny))
            continue
        if has_E and not has_N:
            lon_candidates.append((val, cx, cy, nx, ny))
            continue

        if nx < 0.25 or nx > 0.75:
            lat_candidates.append((val, cx, cy, nx, ny))
        if ny < 0.25 or ny > 0.75:
            lon_candidates.append((val, cx, cy, nx, ny))

    if not lat_candidates or not lon_candidates:
        return None

    lat_side = [c for c in lat_candidates if c[3] < 0.3 or c[3] > 0.7] or lat_candidates
    lat_top_val = min(lat_side, key=lambda c: c[2])[0]
    lat_bottom_val = max(lat_side, key=lambda c: c[2])[0]

    lon_tb = [c for c in lon_candidates if c[4] < 0.3 or c[4] > 0.7] or lon_candidates
    lon_left_val = min(lon_tb, key=lambda c: c[1])[0]
    lon_right_val = max(lon_tb, key=lambda c: c[1])[0]

    if lat_top_val < lat_bottom_val:
        lat_top_val, lat_bottom_val = lat_bottom_val, lat_top_val
    if lon_left_val > lon_right_val:
        lon_left_val, lon_right_val = lon_right_val, lon_left_val

    return {
        "lat_top": lat_top_val,
        "lat_bottom": lat_bottom_val,
        "lon_left": lon_left_val,
        "lon_right": lon_right_val,
    }


def grow_sand_into_non_green(
    map_arr,
    sand_mask,
    green_thr=40,
    min_val=180,
    max_gray_diff=10,
    dilate_k=7
):
    H, W, _ = map_arr.shape
    r = map_arr[..., 0].astype(np.int16)
    g = map_arr[..., 1].astype(np.int16)
    b = map_arr[..., 2].astype(np.int16)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
    sand_dilated = cv2.dilate(sand_mask.astype(np.uint8), kernel, iterations=1).astype(bool)

    is_green = (g - r > green_thr) & (g - b > green_thr)

    val = (r + g + b) // 3
    is_bright = val >= min_val
    is_gray = (np.abs(r - g) < max_gray_diff) & (np.abs(g - b) < max_gray_diff)

    grow_region = sand_dilated & (~is_green) & is_bright & (~is_gray)
    new_sand = sand_mask | grow_region
    return new_sand


def smooth_mask_to_area(mask_bool, k=5, min_area=50):
    mask = mask_bool.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    out = np.zeros_like(mask)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            out[labels == i] = 1

    return out.astype(bool)


def expand_colors_with_tol(color_list, tol=SEA_RGB_TOL):
    if tol <= 0:
        return list(color_list)

    expanded = set()
    for r, g, b in color_list:
        for dr in range(-tol, tol + 1):
            for dg in range(-tol, tol + 1):
                for db in range(-tol, tol + 1):
                    rr = min(255, max(0, r + dr))
                    gg = min(255, max(0, g + dg))
                    bb = min(255, max(0, b + db))
                    expanded.add((rr, gg, bb))
    return sorted(expanded)


def build_sea_color_sets(swatch_paths_dict, remove_pure_white=True, white_thr=254):
    color_sets = {}
    for cid, paths in swatch_paths_dict.items():
        colors = set()
        for p in paths:
            img = Image.open(p).convert("RGB")
            arr = np.array(img)
            pixels = arr.reshape(-1, 3)
            uniq = np.unique(pixels, axis=0)

            for r, g, b in uniq:
                r, g, b = int(r), int(g), int(b)

                if cid != "sea_sand" and remove_pure_white:
                    if (r >= white_thr and g >= white_thr and b >= white_thr):
                        continue

                colors.add((r, g, b))

        colors = expand_colors_with_tol(colors, tol=SEA_RGB_TOL)
        color_sets[cid] = colors

    return color_sets


SEA_COLOR_SETS = build_sea_color_sets(SEA_SWATCH_PATHS)

if "sea_sand" in SEA_COLOR_SETS and (255, 255, 255) in SEA_COLOR_SETS["sea_sand"]:
    SEA_COLOR_SETS["sea_sand"].remove((255, 255, 255))


def build_sand_extra_colors_from_farmland(path, remove_green=True):
    img = Image.open(path).convert("RGB")
    arr = np.array(img)
    pixels = arr.reshape(-1, 3)
    uniq = np.unique(pixels, axis=0)

    extra = set()
    for r, g, b in uniq:
        r, g, b = int(r), int(g), int(b)

        if remove_green:
            if (g - r > 20) and (g - b > 20):
                continue

        extra.add((r, g, b))

    extra = expand_colors_with_tol(extra, tol=SEA_RGB_TOL)
    return extra


FINAL_CLASS_DEFS = {
    "sand": ("sand", ["land_sand_beach"], ["sea_sand"]),
    "gravel": ("gravel", ["land_gravel", "land_riprap"], ["sea_gravel"]),
    "mud": ("mud", ["land_mud"], ["sea_mud"]),
    "rock": ("rock", ["land_rock"], ["sea_rock"]),
    "river": ("river", ["land_river"], []),
    "road": ("road", ["land_road"], []),
    "ttp": ("TTP", ["land_ttp"], []),
    "soil": ("soil", ["land_soil"], []),
    "building": ("building", ["land_building"], []),
    "farmland": ("farmland", ["land_farmland"], []),
    "forest": ("forest", ["land_forest"], []),
}


def render_pdf_first_page(pdf_path, dpi=RENDER_DPI):
    doc = fitz.open(pdf_path)
    page = doc[0]
    pix = page.get_pixmap(dpi=dpi)
    png_bytes = pix.tobytes("png")
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    return img


def build_near_white_mask(arr, val_thr=240, diff_thr=3):
    r = arr[..., 0].astype(np.int16)
    g = arr[..., 1].astype(np.int16)
    b = arr[..., 2].astype(np.int16)

    val = (r + g + b) // 3

    nearly_gray = (
        (np.abs(r - g) <= diff_thr)
        & (np.abs(r - b) <= diff_thr)
        & (np.abs(g - b) <= diff_thr)
    )

    mask = (val >= val_thr) & nearly_gray
    return mask


def crop_to_material_map_region(full_img,
                                row_thr=0.2,
                                col_thr=0.2,
                                val_thr=240,
                                diff_thr=3):
    arr = np.array(full_img)
    H, W, _ = arr.shape

    near_white = build_near_white_mask(arr, val_thr=val_thr, diff_thr=diff_thr)

    nonwhite_ratio_rows = (~near_white).mean(axis=1)
    nonwhite_ratio_cols = (~near_white).mean(axis=0)

    good_rows = nonwhite_ratio_rows > row_thr
    good_cols = nonwhite_ratio_cols > col_thr

    def largest_interval(mask):
        n = len(mask)
        best_start, best_end, best_len = None, None, 0
        i = 0
        while i < n:
            if not mask[i]:
                i += 1
                continue
            s = i
            while i < n and mask[i]:
                i += 1
            e = i
            if e - s > best_len:
                best_start, best_end, best_len = s, e, e - s
        return best_start, best_end

    rs, re = largest_interval(good_rows)
    cs, ce = largest_interval(good_cols)

    if rs is None or cs is None:
        return full_img

    cropped = arr[rs:re, cs:ce, :]
    return Image.fromarray(cropped)


def classify_land_on_map_rgb(
    map_img,
    land_rgb_means,
    extra_colors=None,
    tol_default=LAND_RGB_TOL_DEFAULT,
    per_class_tol=None,
):
    arr = np.array(map_img, dtype=np.uint8)
    H, W, _ = arr.shape
    flat = arr.reshape(-1, 3).astype(np.int16)

    masks = {}

    for cid, rgb in land_rgb_means.items():
        cur_tol = tol_default
        if per_class_tol and cid in per_class_tol:
            cur_tol = per_class_tol[cid]

        targets = [np.array(rgb, dtype=np.int16)]

        if extra_colors and cid in extra_colors:
            for (r, g, b) in extra_colors[cid]:
                targets.append(np.array([r, g, b], dtype=np.int16))

        mask_total = np.zeros((H * W,), dtype=bool)

        for t in targets:
            diff = np.abs(flat - t)
            mask_total |= np.all(diff <= cur_tol, axis=1)

        masks[cid] = mask_total.reshape(H, W)

    return masks


def classify_sea_on_map_rgb(map_img, sea_color_sets):
    arr = np.array(map_img, dtype=np.uint8)
    H, W, _ = arr.shape
    flat = arr.reshape(-1, 3)

    dtype_void = np.dtype((np.void, flat.dtype.itemsize * 3))
    flat_view = flat.view(dtype_void)

    masks = {}
    for cid, color_list in sea_color_sets.items():
        if not color_list:
            masks[cid] = np.zeros((H, W), dtype=bool)
            continue

        palette = np.array(color_list, dtype=np.uint8)
        palette_view = palette.view(dtype_void)

        mask_flat = np.isin(flat_view, palette_view)
        masks[cid] = mask_flat.reshape(H, W)

    return masks


def build_label_map(final_masks, H, W):
    label_map = np.full((H, W), IGNORE, dtype=np.uint8)

    for class_name in CLASS_ORDER:
        if class_name not in final_masks:
            continue
        _, mask = final_masks[class_name]
        label_map[mask] = CLASS_TO_INDEX[class_name]

    return label_map


def save_preview_png(final_masks, map_arr, out_path):
    preview = map_arr.copy()
    all_class_mask = np.zeros(map_arr.shape[:2], dtype=bool)

    for final_id, (label_ko, mask) in final_masks.items():
        color = CLASS_COLORS.get(final_id, HIGHLIGHT_COLOR)
        preview[mask] = np.array(color, dtype=np.uint8)
        all_class_mask |= mask

    preview[~all_class_mask] = np.array([255, 0, 0], dtype=np.uint8)
    Image.fromarray(preview).save(out_path, format="PNG", compress_level=0)


def run_label_scene_from_pdf(pdf_path, out_dir="label_scene", preview_dir=None, base_dir=None):
    pdf_path = Path(pdf_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if preview_dir is not None:
        preview_dir = Path(preview_dir)
        preview_dir.mkdir(parents=True, exist_ok=True)

    full_img = render_pdf_first_page(str(pdf_path), dpi=RENDER_DPI)
    map_img = crop_to_material_map_region(full_img)
    map_arr = np.array(map_img).astype(np.uint8)
    H, W, _ = map_arr.shape

    MIN_WIDTH = 3000
    MIN_HEIGHT = 3500

    if W < MIN_WIDTH or H < MIN_HEIGHT:
        print(f"[WARN] crop result is abnormally small, skip: {pdf_path} | W={W}, H={H}")
        return None

    near_white_mask = build_near_white_mask(map_arr, val_thr=240, diff_thr=3)

    land_masks = classify_land_on_map_rgb(
        map_img,
        LAND_RGB_MEANS,
        extra_colors=LAND_EXTRA_COLORS,
        tol_default=LAND_RGB_TOL_DEFAULT,
        per_class_tol=LAND_RGB_TOL_PER_CLASS,
    )
    sea_masks = classify_sea_on_map_rgb(map_img, SEA_COLOR_SETS)

    sea_union = np.zeros((H, W), dtype=bool)
    for m in sea_masks.values():
        sea_union |= m

    bg_union = sea_union | near_white_mask

    for cid in land_masks.keys():
        land_masks[cid] = land_masks[cid] & (~bg_union)

    for cid in sea_masks.keys():
        sea_masks[cid] = sea_masks[cid] & (~near_white_mask)

    final_masks = {}
    for final_id, (label_ko, land_ids, sea_ids) in FINAL_CLASS_DEFS.items():
        mask = np.zeros((H, W), dtype=bool)
        for lid in land_ids:
            if lid in land_masks:
                mask |= land_masks[lid]
        for sid in sea_ids:
            if sid in sea_masks:
                mask |= sea_masks[sid]

        if final_id == "sand":
            mask = grow_sand_into_non_green(map_arr, mask)
            mask = smooth_mask_to_area(mask, k=7, min_area=80)
        elif final_id == "rock":
            mask = smooth_mask_to_area(mask, k=5, min_area=80)

        final_masks[final_id] = (label_ko, mask)

    label_map = build_label_map(final_masks, H, W)

    bbox = extract_bbox_from_pdf(str(pdf_path))
    if bbox is None:
        print(f"[WARN] bbox extraction failed, skip: {pdf_path}")
        return None
    
    lat_top = bbox["lat_top"]
    lat_bottom = bbox["lat_bottom"]
    lon_left = bbox["lon_left"]
    lon_right = bbox["lon_right"]

    lat_span = lat_top - lat_bottom
    lon_span = lon_right - lon_left

    MIN_LAT_SPAN = 0.02
    MAX_LAT_SPAN = 0.03
    MIN_LON_SPAN = 0.02
    MAX_LON_SPAN = 0.03

    if not (MIN_LAT_SPAN <= lat_span <= MAX_LAT_SPAN):
        print(
            f"[WARN] abnormal lat span, skip: {pdf_path} | "
            f"lat_span={lat_span:.6f}"
        )
        return None

    if not (MIN_LON_SPAN <= lon_span <= MAX_LON_SPAN):
        print(
            f"[WARN] abnormal lon span, skip: {pdf_path} | "
            f"lon_span={lon_span:.6f}"
        )
        return None

    if base_dir is not None:
        base_dir = Path(base_dir)
        try:
            rel = pdf_path.relative_to(base_dir)
            rel_no_suffix = rel.with_suffix("")
            name_base = "_".join(rel_no_suffix.parts)
        except ValueError:
            name_base = pdf_path.stem
    else:
        name_base = pdf_path.stem

    out_tif = out_dir / f"{name_base}_label.tif"

    transform = from_bounds(
        lon_left, lat_bottom,
        lon_right, lat_top,
        W, H
    )

    with rasterio.open(
        out_tif,
        "w",
        driver="GTiff",
        height=H,
        width=W,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
        nodata=IGNORE,
        compress="lzw"
    ) as dst:
        dst.write(label_map, 1)

    preview_path = ""
    if preview_dir is not None:
        preview_path = str(preview_dir / f"{name_base}_preview.png")
        save_preview_png(final_masks, map_arr, preview_path)

    meta = {
        "pdf_file": str(pdf_path),
        "label_tif": str(out_tif),
        "preview_png": preview_path,
        "width_px": W,
        "height_px": H,
        "lat_ul": lat_top,
        "lon_ul": lon_left,
        "lat_ur": lat_top,
        "lon_ur": lon_right,
        "lat_ll": lat_bottom,
        "lon_ll": lon_left,
        "lat_lr": lat_bottom,
        "lon_lr": lon_right,
    }

    return meta


def pick_pdfs(base_dir, k=None):
    base_dir = Path(base_dir)
    pdf_list = [p for p in base_dir.rglob("*.pdf")]

    if not pdf_list:
        raise FileNotFoundError(f"No PDF files found under {base_dir}")

    if k is None or len(pdf_list) <= k:
        return pdf_list

    return random.sample(pdf_list, k)


if __name__ == "__main__":
    base_dir = "khoa_sheets"
    out_dir = "label_scene"
    preview_dir = "label_scene_preview"
    meta_csv = "label_scene_meta.csv"

    pdf_paths = pick_pdfs(base_dir, k=None)

    fieldnames = [
        "pdf_file",
        "label_tif",
        "preview_png",
        "width_px",
        "height_px",
        "lat_ul", "lon_ul",
        "lat_ur", "lon_ur",
        "lat_ll", "lon_ll",
        "lat_lr", "lon_lr",
    ]

    csv_path = Path(meta_csv)
    file_exists = csv_path.exists()

    for pdf_path in pdf_paths:
        print(f"[INFO] processing: {pdf_path}")
        meta = run_label_scene_from_pdf(
            pdf_path,
            out_dir=out_dir,
            preview_dir=preview_dir,
            base_dir=base_dir
        )
        if meta is None:
            continue
        print(" ->", meta.get("label_tif"), meta.get("width_px"), meta.get("height_px"))

        with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
                file_exists = True
            writer.writerow(meta)

    print(f"[INFO] metadata appended to {meta_csv}")