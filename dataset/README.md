# Dataset

752 Sentinel-2 Level-2A tiles (256 × 256 pixels, 10 m, EPSG:32652) of four coastal regions of South Korea with labels transcribed from the 1:10,000 coastal substrate survey maps of the Korea Hydrographic and Oceanographic Agency (KHOA).

| Path | Content |
|---|---|
| `images/<tile>_sat.tif` | Nine bands B04, B03, B02, B08, B05, B06, B07, B11, B12; uint16; nodata 0; reflectance = DN / 10000 |
| `labels_raw/<tile>_gt_watermasked.tif` | KHOA legend codes 1–11, 254 = water on the image (NDWI ≥ 0), 255 = ignore |
| `labels_target5/<tile>_target5.tif` | 0 background, 1 sand, 2 gravel, 3 mud, 4 rock, 255 ignore |
| `water_mask/<tile>_water.tif` | 1 = NDWI ≥ 0, 0 = NDWI < 0, 255 = image nodata |
| `metadata/` | Tile, scene and scene-selection tables; band order; class codebook |
| `splits/` | Region folds, random splits, size-matched random splits and block splits |
| `source_map_years.md` | Sheet-set year and imaging year of every KHOA survey area, by region |
| `manifest.json` | Size and sha256 of every file above |

The four regions are West (Taean), South-West, South-East and East. In `metadata/tiles.csv`, region and fold give the region of each tile, contributing_overlays lists every map sheet that contributes at least one labelled pixel to the tile (most pixels first; contributing_overlay_px gives its labelled pixels), and px_no_sheet counts the pixels of the tile without a source sheet (no valid label in the 5 × 5 reduction); the two add up to 65,536. The ocm_* and scl_* columns give the share of the tile flagged by OmniCloudMask and by the Sentinel-2 scene classification. In `metadata/scene_selection.csv`, region is the region of the map sheet, and station_name_en and station_code give the tide station used to predict the water level of the sheet (none on the east coast); tide_method gives the number of tidal constituents of the prediction (46 or 4; none on the east coast) and scl10_bbox_pct the share of the sheet flagged as thin cirrus. sheet_set_year (`scene_selection.csv`) and sheet_set_years (`tiles.csv`) give the year of the KHOA sheet set each sheet belongs to. Map sheets are named by their ASCII overlay_id; original_overlay_id keeps the original KHOA name.

The images, labels and water masks are in the data asset of the release; the metadata, splits, source map years and manifest are also in the repository. See the repository `README.md` for the codes, splits and loading example.

Licence: CC BY 4.0. The labels are derived from KHOA coastal substrate survey maps and are redistributed with the permission of KHOA. Contains modified Copernicus Sentinel data [2017–2020].

To check the files after unpacking:

```python
import hashlib, json, os
m = json.load(open("dataset/manifest.json"))
bad = [f["path"] for f in m["files"]
       if hashlib.sha256(open(os.path.join("dataset", f["path"]), "rb").read()).hexdigest() != f["sha256"]]
print(m["n_files"], "files,", len(bad), "differ")
```
