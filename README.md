# Coastal substrate segmentation in South Korea: dataset and benchmark

Pixel-level labels of sand, gravel, mud and rock on Sentinel-2 Level-2A imagery of four coastal regions of South Korea, and the leave-one-region-out benchmark of the accompanying article *A Multi-Region Sentinel-2 Dataset and Benchmark for Coastal Substrate Segmentation in South Korea* (under review).

<p align="center">
  <img src="docs/figures/Figure1_study_area.png" width="880" alt="Tile footprints of the four regions on the Korean coast">
</p>

- 752 non-overlapping tiles of 256 × 256 pixels at 10 m (2.56 km × 2.56 km) on a fixed grid in EPSG:32652, about 4,928 km² in total.
- Nine bands per tile: B04, B03, B02, B08, B05, B06, B07, B11, B12 (uint16, reflectance × 10,000; the 20 m bands are resampled to 10 m).
- Labels transcribed from the 1:10,000 coastal substrate survey maps of the Korea Hydrographic and Oceanographic Agency (KHOA). The mapped substrate covers 1,698,710 pixels (169.87 km²).
- The classification target is the mapped substrate outside the water on the image. Pixels with NDWI = (B03 − B08) / (B03 + B08) ≥ 0 form the water mask W and are background, together with the non-substrate legend categories.
- Each region is held out once as the test set (leave-one-region-out, LORO), and the predictions on the four held-out regions are pooled. The main metric is substrate mIoU, the mean IoU of the four substrates, computed on the model output as it is; the five-class mIoU is reported with it. Ten random, ten size-matched random and ten block splits are included for comparison. "random" in run identifiers denotes an encoder initialised randomly without pretraining, called Scratch in the paper.

## Regions

The tiles lie along three coasts far apart from each other: the West (Taean) group is about 195 km and the East group about 40 km from the south coast, while neighbouring tiles within each group are less than 6 km apart. The West (Taean) and East groups are each one region. The south-coast group holds 558 of the 752 tiles; held out as one region, it would leave 194 training tiles with 0.7 % of the mud and 7.4 % of the gravel. The south coast is therefore divided along the KHOA survey areas. A survey area is the set of sheets made in one survey, so with this boundary the labels of each region come from the surveys of that region (at least 98.9 % of the labelled pixels; see below the table). Of the boundaries between survey areas, the one that divides the tiles most evenly lies between the Yeosu area and Namhae: South-West holds western Goheung, Goheung and the Yeosu area (243 tiles), and South-East holds Namhae, Goseong, Changwon and Busan (315 tiles). Each tile takes the region of the survey area it lies in. Because the boundary follows the survey areas and not a meridian, the two regions meet north–south between 127.8° E and 128.1° E (panel b of the map). Mud is 62–75 % of the mapped substrate in the South-West survey areas and 14–33 % in the South-East ones.

<p align="center">
  <img src="docs/figures/Figure4_region_composition_holdout.png" width="880" alt="Share of sand, gravel, mud and rock in each region and leave-one-region-out scores">
</p>

| Region | Tiles | Imaging year | Acquisition dates | Background | Sand | Gravel | Mud | Rock | Ignore |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| West (Taean) | 32 | 2012 | 2 | 1,455,210 | 122,613 | 12,377 | 1,534 | 57,384 | 448,034 |
| South-West | 243 | 2015, 2018 | 9 | 11,781,834 | 36,439 | 72,864 | 645,009 | 144,185 | 3,244,917 |
| South-East | 315 | 2016, 2019, 2020 | 12 | 16,437,970 | 100,201 | 128,117 | 104,018 | 126,598 | 3,746,936 |
| East | 162 | 2013, 2015, 2016 | 2 | 7,404,569 | 67,272 | 3,682 | 3,614 | 72,803 | 3,064,892 |
| All | 752 | 2012–2020 | 21 | 37,079,583 | 326,525 | 217,040 | 754,175 | 400,970 | 10,504,779 |

The imaging year is the year of the airborne hyperspectral imagery printed on the sheets of the survey areas in each region. Tiles on the boundary between South-West and South-East also take some labels from sheets of the neighbouring region: 1.06 % of the labelled pixels in South-West come from South-East sheets imaged in 2019, and 0.12 % of those in South-East from South-West sheets imaged in 2018. Acquisition dates are the Sentinel-2 dates used in the tiles of each region; the tiles use 38 scenes from 21 dates between 2017-02-12 and 2020-11-25. Pixel counts refer to the five-class target.

## Construction

<p align="center">
  <img src="docs/figures/pipeline.png" width="880" alt="Dataset construction: label branch, satellite branch and tile assembly">
</p>

The KHOA sheets were produced from 1.0 m CASI-1500 airborne hyperspectral imagery with bathymetric and sediment surveys. Each sheet page was rendered at 200 dpi and each pixel was assigned one raw code per legend category by matching its colour against the legend; a pixel that matches no legend colour takes a category only when exactly one category's 7-pixel elliptical closing covers it, and is ignore otherwise. The page was georeferenced from its printed latitude–longitude ticks, checked against image NDVI and NDWI. Of the 782 sheet files, 68 were excluded because their ticks could not be read (39), the extent they indicate did not match the sheet span (26) or the map area could not be cropped (3); four sheets were shifted to their surveyed position, three sheets with a misplaced position were excluded and two leave no label pixel, so the labels come from 709 sheets. The sheets were reprojected to a 2 m grid, merged with the sheet of the most recent sheet set first, and reduced to 10 m by taking the mode of each 5 × 5 block.

For every sheet, Sentinel-2 Level-2A scenes from Earth Search were searched in the year of its sheet set first, and the window was widened by one year at a time up to ±3 years only when no candidate passed the cloud check: OmniCloudMask cloud, thin cloud and cloud shadow, dilated by three pixels, on at most 2 % of the sheet and 0.5 % of its mapped substrate, and Sentinel-2 thin cirrus (scene classification 10) on at most 20 % of the sheet. Among the passing candidates, the scene with the lowest predicted water level at the nearest KHOA tide station (18 stations) was taken; levels come from a 46-constituent fit to the KHOA predictions at eight stations and from the four-constituent harmonic constants at the others. Neighbouring sheets of the same sheet set that share a tile take a common date when every sheet's level on that date is within 0.05 of the mean spring range above its own lowest passing level. On the East Sea coast, where the mean spring range is below 0.30 m, the scene with the least flagged area over the substrate was taken. The tiles keep the 2.56 km cells of a fixed grid in which less than 60 % of the image is nodata and less than 60 % of the label is ignore (752 tiles).

## Contents

| Path | Content |
|---|---|
| `dataset/metadata/` | Tile, scene and scene-selection tables, band order, class codebook |
| `dataset/splits/` | Split definitions (see Splits) |
| `dataset/manifest.json` | Size and sha256 of every dataset file, including the rasters of the data asset |
| `dataset/source_map_years.md` | Sheet-set year and imaging year of every KHOA survey area, by region |
| `code/` | Dataset construction, training, inference, random-forest, scoring and figure code (`code/README.md`) |
| `results/` | Per-run results and the score tables of the article (`results/README.md`) |
| `docs/figures/` | Figures 1–6 of the article and the construction diagram |

Release assets:

| Asset | Content |
|---|---|
| `coastal-substrate-segmentation-v1-data.tar` | `dataset/` with the rasters. Unpack in the repository root. |
| `coastal-substrate-segmentation-v1-sample.zip` | 12 tiles of `dataset/`, three per region, for a first look. Unpack in the repository root. |
| `khoa_source_maps_<region>*.tar` | The KHOA survey map sheets the labels were transcribed from, grouped by region (`source_maps/README.md` and `source_maps/YEARS.md` in each part). |
| `SHA256SUMS` | sha256 of the assets. |

## Files

| File | Format |
|---|---|
| `dataset/images/<tile>_sat.tif` | 9 × 256 × 256, uint16, nodata 0 (a pixel is nodata when all nine bands are 0). |
| `dataset/labels_raw/<tile>_gt_watermasked.tif` | uint8. KHOA legend codes 1–11, 254 = water on the image (W), 255 = ignore. |
| `dataset/labels_target5/<tile>_target5.tif` | uint8. 0 background, 1 sand, 2 gravel, 3 mud, 4 rock, 255 ignore. |
| `dataset/water_mask/<tile>_water.tif` | uint8. 1 = NDWI ≥ 0, 0 = NDWI < 0, 255 = image nodata. On every pixel that is not ignore it equals code 254 of `labels_raw`; it also marks water on ignore pixels. |

Every pixel where any band of the image tile is 0 is ignore (255) in both label rasters.

| Code | KHOA legend | Target | Pixels |
|---:|---|---|---:|
| 1 | Sand | 1 sand | 326,525 |
| 2 | Gravel | 2 gravel | 217,040 |
| 3 | Mud | 3 mud | 754,175 |
| 4 | Rock | 4 rock | 400,970 |
| 5 | River | 0 background | 211,619 |
| 6 | Road | 0 background | 2,142,795 |
| 7 | Tetrapod (TTP) | 0 background | 21,427 |
| 8 | Bare soil | 0 background | 473,520 |
| 9 | Building | 0 background | 596,725 |
| 10 | Farmland | 0 background | 2,703,054 |
| 11 | Forest | 0 background | 8,921,201 |
| 254 | Water on the image (W), not a legend class | 0 background | 22,009,242 |
| 255 | Unlabelled or invalid | 255 ignore | 10,504,779 |

## Splits

Each split file lists `tiles.train`, `tiles.val`, `tiles.test` (and `buffer` or `excluded` where used), its rule and counts, and in `training_code_split_name` the split name used by the code.

| File | Test region | Train | Validation | Buffer | Test |
|---|---|---:|---:|---:|---:|
| `L_F1_west_taean.json` | West (Taean) | 576 | 144 | 0 | 32 |
| `L_F2_south_west.json` | South-West | 368 | 101 | 40 | 243 |
| `L_F3_south_east.json` | South-East | 331 | 56 | 50 | 315 |
| `L_F4_east.json` | East | 472 | 118 | 0 | 162 |

- Region folds (LORO): the held-out region is the test set. In each of the other three regions, the 20 % of tiles with the northernmost centres are validation and the rest are training. Non-test tiles whose centre lies within 10.24 km (four tile widths) of a test tile centre are set aside as buffer. This keeps test and training pixels at least 7.2 km apart, beyond the 7.0 km within which the correlation of the labels between pixels falls below 0.05 in every region and class, and no substrate patch extends across test and training tiles.
- `random/`: ten random tile splits, each with 150 test, 120 validation and 482 training tiles. No tile is left out and there is no buffer.
- `block/`: ten splits of contiguous 4 × 4-tile blocks within each region, each with 150 test and 120 validation tiles allocated to the regions in proportion to their tile counts, and the same 10.24 km buffer. They have 330–406 training tiles.
- `random_sizematched/`: the test and validation tiles of the random split with the same seed, and as many of its training tiles as the block split with the same seed has (330–406), taken in the order of the random permutation. The other training tiles are left out.

## Loading

```python
import json
import numpy as np
import rasterio

tile = "tile_r00117_c00103"
with rasterio.open(f"dataset/images/{tile}_sat.tif") as s:
    x = np.clip(s.read().astype(np.float32), 0, 10000) / 10000   # (9, 256, 256)
with rasterio.open(f"dataset/labels_target5/{tile}_target5.tif") as s:
    y = s.read(1)                                                 # 0-4, 255 = ignore

fold = json.load(open("dataset/splits/L_F1_west_taean.json"))
train, val, test = (fold["tiles"][k] for k in ("train", "val", "test"))

def confusion(pred, y):
    """5 x 5 confusion matrix (rows = target, columns = prediction) of a five-class prediction on the pixels that are not ignore."""
    v = y != 255
    return np.bincount(y[v].astype(np.int64) * 5 + pred[v].astype(np.int64), minlength=25).reshape(5, 5)
```

The benchmark sums the confusion matrices of all 752 held-out tiles for each seed, computes the IoU of each class from the sum and averages over ten seeds.

## Licence and source data

- Data (image tiles, labels, water masks, splits, metadata and results): Creative Commons Attribution 4.0 International (CC BY 4.0), see `DATA_LICENSE.md`. Code: MIT licence, see `LICENSE`.
- The labels are derived from KHOA coastal substrate survey maps and are redistributed with the permission of KHOA. Credit: Korea Hydrographic and Oceanographic Agency (KHOA), coastal substrate survey maps, 1:10,000 (2015–2020). The map sheets in the `khoa_source_maps_*.tar` assets are works of KHOA and are not covered by the CC BY 4.0 licence.
- Contains modified Copernicus Sentinel data [2017–2020].
- The coastline in Figure 1 is from Natural Earth (public domain).

## Citation

The accompanying article, *A Multi-Region Sentinel-2 Dataset and Benchmark for Coastal Substrate Segmentation in South Korea*, is under review. Until it is published, please cite this repository (`CITATION.cff`).
