# Results

Per-run results and score tables of the configurations used in the article. All scores are computed on the model output as it is (the five-class prediction against the five-class target on every pixel that is not ignore). Configuration names are the names accepted by `code/training/train.py` and the random-forest code (see `code/README.md`); "random" in run identifiers denotes an encoder initialised randomly without pretraining, called Scratch in the paper. The model, initialization and setting columns give the names used in the article.

The folder holds, for every run:

- the identity of the run: configuration, split (`training_code_split_name`), held-out region, seed;
- the per-tile 5 × 5 confusion matrices of the test tiles (rows = target, columns = prediction; background, sand, gravel, mud, rock) of the model output;
- the scores computed from them: substrate mIoU, five-class mIoU and the class IoU.

Covered: the leave-one-region-out (LORO) runs (four region folds × ten seeds) of the ten model configurations, the four sensitivity settings of ResNet-50–UNet++ and the four random forests, and the ten random, ten size-matched random and ten block splits of the three ResNet-50–UNet++ initialisations.

## Files

| File | Content |
|---|---|
| `runs.csv` | One row per run (810 runs): identity of the run and its scores. |
| `tile_confusion/<protocol>/<configuration>.csv.gz` | One row per run and test tile: `run_id`, `tile`, then `tI_pJ`, the pixel counts with target class I and predicted class J (0 background, 1 sand, 2 gravel, 3 mud, 4 rock). |
| `tables/` | The score tables of the article, written by `code/scoring/aggregate.py`, `code/scoring/paper_tables.py` and `code/scoring/west_rock_to_mud.py` from the same runs and selected by `code/scoring/publish_tables.py` (see `tables/README.md`). |

`protocol` is `loro` (the four region folds, 720 runs), `random` (30 runs), `random_sizematched` (30 runs) or `block` (30 runs). `split` is the file name in `dataset/splits/` and `training_code_split_name` the split name used by the code. `run_id` is `<training_code_split_name>__<configuration>__seed<seed>`.

Scores in `runs.csv` are percentages with four decimals, computed from the sum of the run's tile matrices: the IoU of a class is TP / (TP + FP + FN), substrate mIoU is the mean IoU of sand, gravel, mud and rock, and five-class mIoU the mean over all five classes. The model matrices are those written by the training run from its best checkpoint (full-precision forward pass on the test tiles). The substrate-only random forest scores substrate pixels only; its five-class and background columns are empty.

## Tables

`tables/` holds the score tables behind the numbers of the article (Tables 4–7, Figure 5 and the text of Sections 5.2–5.5). `tables/README.md` lists, for every file, its content, its columns and the table, figure or section of the article it supports.
