# Code

Code for the dataset build, the model runs, the random-forest baselines, the scoring and the figures of the article. Paths are set by environment variables or arguments; nothing else has to be edited.

| Folder | Content |
|---|---|
| `training/` | `train.py` (one model run), `infer.py` (optional re-inference of a finished run) and `src_frozen/` (models, losses, dataset and augmentation imported by `train.py`; sha256 in `src_frozen_sha256.txt`) |
| `rf/` | Random-forest baselines and their feature caches |
| `scoring/` | Scores and tables of the article from the test outputs of finished runs: per-run confusion matrices (`derive.py`), LORO and split tables with bootstrap intervals (`aggregate.py`, `paper_tables.py`, `west_rock_to_mud.py`), the selection in `results/tables/` (`publish_tables.py`) and the rest of `results/` (`repo_results.py`); `rf_outputs.py` puts random-forest test outputs in the same layout |
| `figures/` | Scripts of Figures 1–6 of the article and of `docs/figures/pipeline.png` (`fig1_study_area.py` … `fig6_loro_vs_random.py`, shared settings in `fig_common.py`), the numbers printed in Figure 2 (`pipeline_counts.json`), the tiles, splits and runs of Figure 6 (`figure6_selection.json`) and the Natural Earth coastline used in Figure 1 (`basemap/`, public domain) and the inputs of Figures 3 and 6 that are not in `dataset/` (`inputs/`) |
| `dataset_build/` | Scene search, cloud screening, tide levels, scene selection, image mosaics and tiles, tile grid, labels, splits, metadata and assembly of `dataset/` (`build_paths.py` sets the folders) |
| `pipeline/` | Functions used by `dataset_build/`: label transcription of the KHOA sheets (`01_pdf2label.py`, legend swatches in `palette/`), the Sentinel-2 reader interface (`03_download_sat.py`), the tiling rule (`04_make_sat_gt_fixed_tiles.py`), the split rules (`make_splits.py`) and the overlay meta table |
| `env/` | Software environment of the runs (`pip_freeze.txt`, `conda_env_export.yml`, `versions.json`) and of the cloud screening (`pip_freeze_ocm.txt`, `ocm_model_info.json`) |
| `tools/` | `view_tiles.py`: prints the content of dataset tiles and saves one figure per tile |
| `runcfg.py` | Dataset, cache and output roots of `training/` and `rf/` |

The sha256 of the files in `training/src_frozen/` are in `training/src_frozen_sha256.txt`.

The runs used Python 3.12.11, PyTorch 2.2.0 with CUDA 12.1, segmentation_models_pytorch 0.5.0, timm 1.0.27, torchgeo 0.9.0, NumPy 1.26.4 and scikit-learn 1.8.0; the models were trained on NVIDIA H200 NVL GPUs and the random forests on the CPU.

## Configurations

`--config` of `training/train.py` is a base configuration followed by `_W0`, `_W1` or `_W2` (cross-entropy class weights, see below), e.g. `r50_upp_ssl4eo_W0`. All reported runs use `_W0`. In the configuration names, `imagenet`, `ssl4eo` and `random` stand for the initialisations ImageNet-1k, SSL4EO and Scratch. "random" in run identifiers denotes an encoder initialised randomly without pretraining, called Scratch in the paper (encoder weights not loaded, as initialised by segmentation_models_pytorch or timm).

| Base configuration | Architecture | Initialisation |
|---|---|---|
| `r50_upp_imagenet`, `r50_upp_ssl4eo`, `r50_upp_random` | ResNet-50–UNet++ | ImageNet-1k, SSL4EO, Scratch |
| `r50_dlv3p_imagenet`, `r50_dlv3p_ssl4eo`, `r50_dlv3p_random` | ResNet-50–DeepLabv3+ | ImageNet-1k, SSL4EO, Scratch |
| `cnxt_dlv3p_imagenet`, `cnxt_dlv3p_random` | ConvNeXt-T–DeepLabv3+ (output stride 16) | ImageNet-1k, Scratch |
| `segf_b2_imagenet`, `segf_b2_random` | MiT-B2–SegFormer | ImageNet-1k, Scratch |
| `s1_r50_upp_random_enclr_x5` | Sensitivity S1: ResNet-50–UNet++, encoder learning rate × 5 | Scratch |
| `s2_r50_upp_imagenet_enclr_x0.1` | Sensitivity S2: ResNet-50–UNet++, encoder learning rate × 0.1 | ImageNet-1k |
| `s3_r50_upp_ssl4eo_enclr_x0.1` | Sensitivity S3: ResNet-50–UNet++, encoder learning rate × 0.1 | SSL4EO |
| `s4_r50_upp_ssl4eo_reflectance` | Sensitivity S4: ResNet-50–UNet++, reflectance input (stored value / 10000) instead of the z-score | SSL4EO |

| `--config` of the random-forest scripts | Model |
|---|---|
| `rf_pixel`, `rf_tuned`, `rf_context`, `rf_substrate_only` | Pixel-wise RF, tuned RF, context RF, substrate-only RF |

In the SSL4EO UNet++ configurations the decoder and head are initialised as in segmentation_models_pytorch; the SSL4EO DeepLabv3+ configuration uses the segmentation_models_pytorch DeepLabv3+ head.

Training: cross-entropy plus five-class soft Dice (1:1). Cross-entropy class weights: W0 none (all 1); W1 1 / ln(1.02 + p_c) with p_c the share of class c among the valid training pixels; W2 median frequency balancing (median(f) / f_c, f_c = pixels of class c / valid pixels of the training tiles that contain class c). AdamW (encoder 1e-4, decoder and head 5e-4, weight decay 0.05), batch 16, gradient clipping at 1.0, cosine learning rate to 1e-6 over 300 epochs, at most 300 epochs, early stopping when the validation substrate mIoU has not risen by more than 0.003 for 50 epochs. Every epoch draws every training tile once in a seeded random order (no replacement, no sample weights; the last incomplete batch is dropped). The checkpoint is the epoch with the highest validation substrate mIoU. Inputs are z-scored with the statistics of the training tiles. Training augmentation is horizontal and vertical flips (p = 0.5 each), rotation by 90°, 180° or 270° (p = 0.75) and a random resized crop (p = 0.5, side 0.5–1.0 of the tile); there is no CutMix, grid distortion, per-band jitter or Gaussian noise. The leave-one-region-out (LORO) folds were run with seeds 9101–9110; each random, size-matched random and block split was run once, with the seed in its file name.

## Models

Set `DATASET_ROOT` to the unpacked `dataset/` folder and `CACHE_ROOT` to a writable folder (`RUN_ROOT`, the root of the random-forest outputs, defaults to its parent). One run per configuration, split and seed:

```
export DATASET_ROOT=$PWD/dataset CACHE_ROOT=$PWD/cache
python code/training/train.py --run-id L_F1_west_taean__r50_upp_ssl4eo_W0__seed9101 \
    --config r50_upp_ssl4eo_W0 --split-id L_F1_west_taean --seed 9101 \
    --run-dir runs/L_F1_west_taean__r50_upp_ssl4eo_W0__seed9101
```

`--split-id` is the `training_code_split_name` of the split file (`L_F1_west_taean`, `L_F2_south_west`, `L_F3_south_east`, `L_F4_east`, `random_s9101`, …); the split file is looked up under `DATASET_ROOT/splits` (or given with `--split-json`). `--images-dir`, `--labels-dir` (must be `labels_raw`), `--dataset-id` and `--stats-cache` default to `DATASET_ROOT/images`, `DATASET_ROOT/labels_raw`, the `dataset_id` of the splits and `CACHE_ROOT/stats_cache`. `--max-epochs` (default 300) shortens a run for testing. An interrupted run resumes from `last.pth` (saved every 5 epochs) when started again with the same arguments.

A run folder contains:

- `best.pth`: the checkpoint of the epoch with the highest validation substrate mIoU (with the normalisation mean and std); `last.pth`: resume state
- `train_log.csv`: per epoch training loss, validation mIoU, substrate mIoU and FWIoU, per-class IoU, precision and recall, learning rates and early-stopping state
- `first_epoch_sampling.json`: check that every training tile was drawn once in the first epoch (and which tiles the dropped last batch held)
- `val_tile_cm_by_epoch.npz`: per-tile 5 × 5 confusion matrices of the validation tiles for every epoch
- from `best.pth` (fp32): `val_tile_cm.npz`, `test_tile_cm.npz` (per-tile 5 × 5 confusion matrices, rows = target), `val_logits_fp16.npy`, `test_logits_fp16.npy`, `test_pred5.npz` (five-class prediction), `test_pred4.npz` (prediction restricted to the four substrate classes) and `test_tile_oracle_cm.npz` (per-tile 4 × 4 confusion matrices of `test_pred4` on the target substrate pixels)
- `run_meta_attempt<n>.json` and `RUN_COMPLETE.json`: settings, class weights, software versions, final validation and test metrics and sha256 of the outputs

The test outputs are the model predictions scored as they are; `results/` is computed from `test_pred5.npz` and `test_tile_oracle_cm.npz` of each run.

`infer.py --trainer train.py --config <config> --split <split-id> --run-id <id> --ckpt-dir <run dir> --out-dir <dir>` re-runs `best.pth` on the test tiles, writes the same test predictions and confusion matrices and checks them against the stored `test_tile_cm.npz` (exit code 3 if they differ). It is an optional check; `train.py` already writes these outputs.

With the default PyTorch settings the runs of SegFormer with the MiT-B2 encoder are not reproducible on the GPU: two runs with the same seed get the same initial weights and batches but slightly different gradients from the first step on, and the difference grows during training. With `torch.use_deterministic_algorithms(True, warn_only=True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` two runs give the same weights. In a two-epoch test, two ResNet-50–UNet++ (SSL4EO) runs gave the same weights with the default settings.

## Random forests

Build the caches first: `rf/build_dist_to_water.py` (Chebyshev distance to the nearest pixel with NDWI ≥ 0, capped at 64 pixels, with NDWI and NDVI; run with `SHARD_N` and `SHARD_ID`, e.g. 64 shards) and `rf/build_context_features.py` (73 features per pixel). The distance is an input feature of the substrate-only and context forests. Then, for the four LORO folds and seeds 9101–9110:

- Pixel-wise RF and substrate-only RF: `rf/rf.py --config rf_pixel|rf_substrate_only --split <split-id> --seed <seed> --run-id <id> --run-dir <dir>`. The pixel-wise RF uses the nine bands, NDWI and NDVI, and a class-stratified sample of at most 2,000,000 training pixels; the substrate-only RF uses the distance to water, NDWI, NDVI and the nine bands of every target substrate pixel of the training tiles and predicts only the four substrates on the target substrate pixels.
- Tuned RF: `rf/rf_tuned_driver.py` chooses the maximum depth {None, 32, 16} × minimum leaf size {1, 5, 20} per fold on the validation tiles with seed 9101 and runs seeds 9102–9110 with the chosen setting (`RUN_ROOT/store/rf_tuned/`). It uses the features of the pixel-wise RF and a uniform random sample of at most 2,000,000 valid training pixels.
- Context RF: `rf/rf_context_driver.py`, same grid and selection rule on the 73 context features (`RUN_ROOT/store/rf_context/`).

All forests have 300 trees, `class_weight="balanced_subsample"` and `max_features="sqrt"`. The settings chosen on the validation tiles (maximum depth, minimum leaf size) were:

| Held-out region | Tuned RF | Context RF |
|---|---|---|
| West (Taean) | 32, 1 | 32, 1 |
| South-West | None, 1 | None, 5 |
| South-East | 32, 1 | 32, 1 |
| East | 32, 1 | None, 5 |

`code/scoring/rf_outputs.py` writes the test outputs of finished forest runs in the layout of a model run (see Scoring): the stored predictions are converted, nothing is refitted. For the full-task forests, the 4 × 4 substrate matrices take the argmax of the stored probabilities of the four substrates.

## Scoring

All scores are computed on the model output as it is: the five-class prediction is compared with the five-class target on every pixel that is not ignore.

```
export DATASET_ROOT=$PWD/dataset CACHE_ROOT=$PWD/cache     # CACHE_ROOT/dist_to_water/ from rf/build_dist_to_water.py
python code/scoring/rf_outputs.py --out-root rf_outputs <random-forest run folders>
python code/scoring/derive.py runs/* rf_outputs/*
python code/scoring/aggregate.py
python code/scoring/paper_tables.py
python code/scoring/west_rock_to_mud.py
python code/scoring/publish_tables.py "$CACHE_ROOT/scoring_out/tables" results/tables
python code/scoring/repo_results.py results
```

- `rf_outputs.py` writes the test outputs of a finished random-forest run (`RUN_COMPLETE.json`, `test_tile_cm.npz`, `test_pred_uint8.npz`, `test_proba_fp16.npy`) in the layout of a training run: per-tile 5 × 5 matrices, the five-class prediction, and the substrate-conditioned 4 × 4 matrices (argmax of the four substrate probabilities on the target substrate pixels; for `rf_substrate_only`, its own prediction). Pass only the final folders `<split>__<configuration>__seed<seed>` (not the folders of the depth and leaf-size search).
- `derive.py` reads, for every run folder `<split>__<configuration>__seed<seed>`, the stored per-tile 5 × 5 matrices and the test prediction, recounts the 5 × 5 matrices from the prediction and the labels (they must agree cell by cell), and writes `DERIVED_DIR/<run_id>.npz` (default `CACHE_ROOT/derived`) with the matrices also split by distance to the nearest NDWI water pixel and by the raw legend code of target-background pixels.
- `aggregate.py` writes the tables to `SCORING_OUT/tables/` (default `CACHE_ROOT/scoring_out`): LORO scores pooled over the four held-out regions and per region (mean ± sample SD over ten seeds), contrasts between configurations, the sensitivity settings, the configuration × fold decomposition, error composition, the operating and oracle-gated conditions on the target substrate pixels, and the comparison of the random, size-matched random and block splits with LORO on the same test tiles. Confidence intervals come from 10,000 tile × seed bootstrap replicates (`numpy.random.default_rng(0)`), stratified by region, with tiles or 4 × 4 tile blocks as units; Holm correction is applied to the three ResNet-50–UNet++ initialisation contrasts and to the three split gaps of each split kind. `paper_tables.py` adds `gt_conditions.csv` (full task, operating and oracle-gated condition in one table) and `INDEX.csv`.
- `west_rock_to_mud.py` adds `loro_west_rock_to_mud.csv` (West (Taean) held-out region: share of the target rock predicted as mud among the target rock predicted as a substrate, and share predicted as background).
- `publish_tables.py` copies the tables used in the article to `results/tables/` and replaces whole text labels by the labels of the article (architecture names, bootstrap levels); numbers, configuration identifiers and column names are copied as they are (see `results/tables/README.md`).
- `repo_results.py <folder>` writes `runs.csv`, `tile_confusion/<protocol>/<configuration>.csv.gz` and `README.md` of `results/`.

`CLASS_WEIGHTS` (default `W0`) sets the suffix of the model configuration names. The runs take about 20 s (`derive.py`, 12 processes) and 2 min (`aggregate.py`) on a CPU.

## Figures

The scripts draw the figures of the article from the dataset and the score tables in `results/tables/` (model output scored as is). Run them from the repository root; each writes a PDF and a PNG (Figures 1–5 at 300 dpi, Figure 6 at 600 dpi; `--dpi` changes the PNG resolution only) and a JSON record of the plotted values to `--out` (default `figures_out/`).

```
python code/figures/fig1_study_area.py
python code/figures/fig2_pipeline.py                 # also writes pipeline.png (600 dpi, --readme-dpi)
python code/figures/fig3_label_construction.py
python code/figures/fig4_composition_iou.py
python code/figures/fig5_confusion.py
python code/figures/fig6_loro_vs_random.py
```

| Figure | Inputs |
|---|---|
| 1 Study area | `dataset/splits/L_F*.json`, `dataset/manifest.json`, `dataset/metadata/tiles.csv`, `code/figures/basemap/` |
| 2 Construction pipeline | `code/figures/pipeline_counts.json`, `dataset/manifest.json` |
| 3 Label construction of one tile | `code/figures/inputs/figure3/`: the 13 transcribed sheet rasters that the tile and its surroundings need (`sheets/<overlay_id>_label.tif`, written by `code/dataset_build/f1b_transcribe.py`) with `sheets/transcribe_log.csv` (status of every sheet), `premask10/tile_r00128_c00067.npz` (10 m raw codes and NDWI of the tile from `code/dataset_build/f2_build.py`), `sheet_georef.json` (position of the other transcribed sheets) and `index.csv` (the `overlay_id` and `sheet_set_year` columns of `source_maps/index.csv`, for the overlay order); `code/dataset_build/inputs/corrections.json`; the image and labels of the tile from the data asset |
| 4 Regional composition and LORO scores | `dataset/labels_target5/` (data asset), `dataset/splits/`, `results/tables/loro_scores.csv`, `results/tables/loro_config_by_fold.csv` |
| 5 Error structure | `results/tables/loro_confusion_r50_upp_imagenet_W0.csv`, `loro_scores.csv`, `loro_error_balance.csv`, `loro_boundary_budget.csv` |
| 6 Leave-one-region-out and random-split predictions | `code/figures/figure6_selection.json`, the image and label tiles of the data asset, and the test predictions of the plotted tiles from the eight runs listed there (`code/figures/inputs/figure6/predictions/<run_id>.npz`, the rows of `test_pred5.npz` written by `code/training/train.py` for these tiles; `--runs-dir` reads full run folders instead) |

Figure 6 shows, on the same five tiles, the leave-one-region-out prediction and a random-split prediction of the ResNet-50–UNet++ ImageNet-1k configuration (`r50_upp_imagenet_W0`, model output as is). Columns: (a) Sentinel-2 true colour, (b) final target, (c) leave-one-region-out prediction (the tile's region excluded from training), (d) random-split prediction (other tiles of the same region in training); each prediction panel gives the tile IoU of the row class. Rows: sand, gravel, mud, rock (the 128 × 128 window with the most target rock pixels; the IoU is that of the whole tile) and sand on a West (Taean) tile. Tiles: for each substrate class, among the tiles covered by one Sentinel-2 scene, without suspected residual cloud, with at least 200 target pixels of the class, the class dominant and at most 10 % ignore or nodata pixels, the tiles are ranked by how close their seed-9101 leave-one-region-out tile IoU of the class is to the pooled IoU of the class (mean of ten seeds); the West (Taean) row uses the West (Taean) sand IoU. Pairing: k is the lowest-numbered random split whose test set contains the tile; column (d) is the prediction of `random_s<k>` and column (c) that of leave-one-region-out seed k. The first-ranked gravel tile (`tile_r00121_c00085`) is in no random split's test set, so the gravel row shows the next tile of the gravel ranking (`tile_r00121_c00081`). Tiles, splits, run identifiers and tile IoUs are listed in `code/figures/figure6_selection.json`.

With the repository and the data asset, all six scripts run without arguments. The figures use Liberation Sans; `FIG_FONT_DIR` can point to a folder of `.ttf` files that are registered before the system fonts. On the system that drew the article figures (matplotlib 3.10.8), the scripts reproduce the files in `docs/figures/` byte for byte; other versions or fonts can change the rendering slightly.

## Dataset construction

The build has two stages. Stage 1 selects one scene per map sheet with the labels on an intermediate 743-tile grid, mosaics the selected scenes and records the sheet that fills each tile pixel. Stage 2 takes the stage-1 sheet attributes, cloud statistics and pixel provenance as input, repeats the cloud screening with the final labels, selects the scenes jointly for neighbouring sheets of the same sheet set, mosaics them, and builds the tile grid, images, labels, splits and metadata of `dataset/`. The scripts in `dataset_build/` are those of stage 2 and of the candidate search and cloud screening that both stages use; the stage-1 outputs are inputs (see below).

The scripts that only stage 1 uses are not part of this repository; the public code starts from the outputs of stage 1. Stage 1 covers the steps described in Sections 2.3 and 3.1 of the article. It transcribes the KHOA map sheets (rendering of each sheet page, one raw code per legend category by colour matching) and georeferences them from their printed latitude–longitude ticks, and it reduces the georeferenced sheets to labels on an intermediate grid of 743 tiles. For every map sheet it searches Sentinel-2 Level-2A scenes in Earth Search within ±3 years of the sheet set, screens the candidates for cloud with OmniCloudMask, computes their predicted water levels and selects and mosaics one scene per sheet. The files of stage 1 that the scripts below read are listed under `PASS1_ROOT`, `intermediate_grid/`, `intermediate_build/` and `premask/` in the list of inputs that are not part of this repository.

Folders are set in `dataset_build/build_paths.py` by environment variables:

| Variable | Meaning |
|---|---|
| `BUILD_ROOT` | Work and output folders (default `build_work/` in the repository root) |
| `PASS1_ROOT` | Stage-1 outputs read by stage 2 (default `$BUILD_ROOT/pass1`) |
| `BUILD_INPUTS` | Input tables that are not part of this repository (default `$BUILD_ROOT/inputs`) |
| `SOURCE_MAPS` | The unpacked `source_maps/` folder of the `khoa_source_maps_*.tar` assets (default `source_maps/` in the repository root) |
| `SELECTION_DIR` | Scene-selection folder of `r_common.py` (default `$BUILD_ROOT/selection`; `g1`–`g3` use `$PASS1_ROOT/selection`) |

Run order (scripts in `dataset_build/`):

1. Candidate search and cloud screening: `t1_stac.py` → `t2_candidates.py` → `t3a_windows.py` → `t3b_assets.py` → `t3_ocm.py` (in the environment of `env/pip_freeze_ocm.txt`) → `u1_assets.py`; `r3_gate_select.py` computes the cloud statistics of every evaluated (sheet, candidate) pair with the substrate of the labels.
2. Labels: `f1b_transcribe.py <OUT> 64 new,allcat7` transcribes every sheet of `source_maps/index.csv`; the dataset uses the `allcat7` variant (in a folder named `new` for `f2_build.py`). `overlay_order.py` defines the overlap order of the sheets.
3. Labels on the intermediate grid: `IMG_DIR=<intermediate tile images> TILES_CSV=<intermediate grid tiles.csv> N_TILES=743 INTERMEDIATE=1 f2_build.py <transcriptions>/new inputs/corrections.json build_A 64`.
4. Cloud screening with these labels: `g1_scl_fetch_all.py` (Sentinel-2 SCL on every sheet window), then `OUT=selection/gate_final PREMASK_DIR=build_A/premask10 g2_gate_all.py`.
5. Tide levels: `m4_mixed_levels.py` (`tide46.py`, `harm.py`, coefficients in `inputs/tide46_coef.json`).
6. Scene selection: `OUT=selection/final GATE=ocm_scl GATE_CSV=selection/gate_final/gate_g2.csv TIDE=mixed JOINT=1 g3_select.py`.
7. Image mosaics: `TAG=final READER=dataset_build/s2_reader.py r7_mosaics.py selection/final/selection_final_candidate.csv`.
8. Tile grid: `t2_grid.py final` → `t3_tiles_final.py grid_work/out/t2_cells_final.csv grid_final/tiles_final.csv`.
9. Tile images: `N_SHEETS=709 r10_tiles_final.py`.
10. Labels: `IMG_DIR=images_final N_TILES=752 f2_build.py <transcriptions>/new inputs/corrections.json build_final 64`.
11. Splits: `f4_splits.py splits_final 10.24 coastal-substrate-segmentation-v1`. With `TILES_CSV=dataset/metadata/tiles.csv` it regenerates the 34 files of `dataset/splits/` byte for byte from the repository alone.
12. Metadata: `f5_label_attrib.py build_final metadata_final`; `r11_image_meta.py final`; `r12_scene_selection_final.py`; `r12b_station_names.py metadata_final/scene_selection_final.csv inputs/station_names.csv metadata_final/scene_selection_final_named.csv`.
13. Assembly: `N_TILES=752 f6_assemble.py <dataset folder>` (images, labels, water masks, metadata, splits, `manifest.json`).

`pipeline/make_splits.py` holds the split rules; its constants (149 test and 119 validation tiles) are those of the 743-tile intermediate grid, and `f4_splits.py` recomputes them by the same 20 % rule for the 752 tiles of the dataset (150 test and 120 validation tiles).

Input tables in the repository (`dataset_build/inputs/`):

- `sheets_final.csv`: the 709 map sheets of the labels and images.
- `corrections.json`: position corrections (minutes of latitude and longitude) of four sheets.
- `station_assignment.csv`: the tide station of every sheet (nearest KHOA harmonic-constant station to the sheet centre); `station_names.csv`: English station names.
- `tide46_coef.json`: coefficients of the 46-constituent tide model at eight stations.

Inputs that are not part of this repository (folders under `BUILD_INPUTS`):

- `tide/`: the KHOA harmonic constants of the tide stations (`khoa_tidebed_harmonic_constants_15145395.utf8.csv`, columns station_code, station_name, lon, lat, mean_sea_level, mhws, and `<constituent>_amplitude`, `<constituent>_phase` for M2, S2, K1 and O1) and the station corrections of the tide validation (`D2_tide_validation.json`, written by `d2_tide_validate.py`).
- `overlay_tables/overlay_scene.csv`: the sheets that pass the georeferencing gate.
- `overlays_meta_original_ids.csv`: the overlay meta table keyed by the original KHOA sheet names (row-aligned with `pipeline/overlays_meta_with_year_bbox.csv`).
- `intermediate_grid/`: the 743-tile intermediate grid (`tiles.csv`, `labels_raw/`) of the cloud-screening windows and substrate masks; `premask/labels.npz`: map codes of the intermediate tiles before the water mask.
- `intermediate_build/`: the stage-1 per-sheet scene table (`scene_selection.csv`) and SCL and OCM side maps (`sat_scl/`, `sat_ocm/`), reused for sheets whose scene and bounding box do not change in stage 2.
- `templates/scene_selection.csv`: column template of `metadata/scene_selection.csv` (before the station columns are renamed by `r12b_station_names.py`).
- `PASS1_ROOT`: the stage-1 outputs read by stage 2: corrected bounding boxes and their candidates, OCM class maps and statistics, the stage-1 scene selection, the pixel provenance of its mosaic and the four-constituent levels of every candidate (`tide/candidate_levels*.csv`).

The Sentinel-2 scenes are read from the public Sentinel-2 COGs on AWS through the Element 84 Earth Search STAC API.
