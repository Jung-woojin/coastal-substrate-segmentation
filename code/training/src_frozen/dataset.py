from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

CLASS_NAMES        = ["background", "sand", "gravel", "mud", "rock"]
NUM_CLASSES        = len(CLASS_NAMES)
MATERIAL_CLASS_INDICES = [1, 2, 3, 4]
BACKGROUND_CLASS_INDEX = 0
IGNORE_INDEX       = -1

SENTINEL2_WAVELENGTHS = [0.665, 0.560, 0.490, 0.842, 0.705, 0.740, 0.783, 1.610, 2.190]

CLASS_MAP = {
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0, 11: 0,
    254: 0,
    255: IGNORE_INDEX,
}

CLASS_COLORS = {
    "background": (0,   0,   0),
    "sand":       (255, 255, 0),
    "gravel":     (107, 142, 35),
    "mud":        (160, 82,  45),
    "rock":       (70,  70,  70),
}
PALETTE = np.array([CLASS_COLORS[n] for n in CLASS_NAMES], dtype=np.uint8)


def load_tif_multiband(tif_path: Path, num_channels: int = 9):
    with rasterio.open(tif_path) as src:
        arr    = src.read().astype(np.float32)
        nodata = src.nodata

    if arr.shape[0] < num_channels:
        raise ValueError(f"{tif_path.name}: {arr.shape[0]} bands < {num_channels}")
    arr = arr[:num_channels]

    arr = np.nan_to_num(arr, nan=0.0, posinf=10000.0, neginf=0.0)
    arr = np.clip(arr, 0, 10000)

    if nodata is not None:
        valid_mask = np.any(arr != nodata, axis=0)
    else:
        valid_mask = ~np.all(arr == 0, axis=0)

    arr = arr / 10000.0
    arr = np.transpose(arr, (1, 2, 0))
    return arr.astype(np.float32), valid_mask


def load_label_tif(lab_path: Path) -> np.ndarray:
    with rasterio.open(lab_path) as src:
        lab = src.read(1).astype(np.int64)
    out = np.full(lab.shape, BACKGROUND_CLASS_INDEX, dtype=np.int64)
    for file_cls, train_cls in CLASS_MAP.items():
        out[lab == file_cls] = train_cls
    return out


def load_frac_npz(npz_path: Path) -> np.ndarray:
    d = np.load(npz_path)
    counts = d["counts"].astype(np.float32)
    valid = d["valid"].astype(np.float32)[None, ...]
    return np.concatenate([counts, valid], axis=0)


def load_label_tif_generic(lab_path: Path, class_map: dict, default: int = IGNORE_INDEX) -> np.ndarray:
    with rasterio.open(lab_path) as src:
        lab = src.read(1).astype(np.int64)
    out = np.full(lab.shape, default, dtype=np.int64)
    for file_cls, train_cls in class_map.items():
        out[lab == file_cls] = train_cls
    return out


CLASS_MAP_BG6 = {
    1: 0, 2: 1, 3: 2, 4: 3,
    5: 4, 6: 4, 7: 4, 8: 4, 9: 4,
    10: 5, 11: 5, 254: 5,
    255: IGNORE_INDEX,
}
CLASS_NAMES_BG6 = ["sand", "gravel", "mud", "rock", "bg_confusable", "bg_far"]
MATERIAL_CLASS_INDICES_BG6 = [0, 1, 2, 3]
BG_CLASS_INDICES_BG6 = [4, 5]

CLASS_MAP_BG12 = {
    1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 9, 11: 10,
    254: 11,
    255: IGNORE_INDEX,
}
CLASS_NAMES_BG12 = ["sand", "gravel", "mud", "rock", "river", "road", "ttp",
                    "soil", "building", "farmland", "forest", "water"]
MATERIAL_CLASS_INDICES_BG12 = [0, 1, 2, 3]
BG_CLASS_INDICES_BG12 = [4, 5, 6, 7, 8, 9, 10, 11]

CLASS_MAP_MASKORACLE = {
    1: 0, 2: 1, 3: 2, 4: 3,
    5: IGNORE_INDEX, 6: IGNORE_INDEX, 7: IGNORE_INDEX, 8: IGNORE_INDEX,
    9: IGNORE_INDEX, 10: IGNORE_INDEX, 11: IGNORE_INDEX, 254: IGNORE_INDEX,
    255: IGNORE_INDEX,
}
CLASS_NAMES_MASKORACLE = ["sand", "gravel", "mud", "rock"]
MATERIAL_CLASS_INDICES_MASKORACLE = [0, 1, 2, 3]
BG_CLASS_INDICES_MASKORACLE = []


def compute_mean_std(img_paths, max_images=None):
    sums    = None
    sq_sums = None
    n_pixels = 0
    for i, p in enumerate(img_paths):
        if max_images is not None and i >= max_images:
            break
        arr, valid = load_tif_multiband(p)
        flat = arr[valid]
        if flat.size == 0:
            continue
        if sums is None:
            c = flat.shape[1]
            sums    = np.zeros(c, np.float64)
            sq_sums = np.zeros(c, np.float64)
        sums    += flat.sum(0)
        sq_sums += (flat ** 2).sum(0)
        n_pixels += flat.shape[0]

    if n_pixels == 0:
        raise RuntimeError("no valid pixels")
    mean = sums / n_pixels
    var  = sq_sums / n_pixels - mean ** 2
    std  = np.sqrt(np.maximum(var, 1e-8))
    return mean.tolist(), std.tolist()


class CoastSegDataset(Dataset):

    def __init__(self, img_dir, lab_dir, mean=None, std=None,
                 augment=False, img_size=224):
        self.img_dir  = Path(img_dir)
        self.lab_dir  = Path(lab_dir)
        self.mean     = mean
        self.std      = std
        self.augment  = augment
        self.img_size = img_size

        gt_lookup = {
            p.stem.replace("_gt_watermasked", ""): p
            for p in sorted(self.lab_dir.glob("*_gt_watermasked.tif"))
        }
        self.img_paths, self.lab_paths = [], []
        for sat in sorted(self.img_dir.glob("*_sat.tif")):
            tid = sat.stem.replace("_sat", "")
            if tid in gt_lookup:
                self.img_paths.append(sat)
                self.lab_paths.append(gt_lookup[tid])
            else:
                print(f"[WARN] label not found for {sat.name}, skip")

        print(f"[CoastSegDataset] {len(self.img_paths)} pairs loaded")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_np, valid = load_tif_multiband(self.img_paths[idx])
        lab_np        = load_label_tif(self.lab_paths[idx])

        img_t = torch.from_numpy(img_np.transpose(2, 0, 1))
        lab_t = torch.from_numpy(lab_np)

        valid_t = torch.from_numpy(valid)
        img_t[:, ~valid_t] = 0.0

        if self.mean is not None and self.std is not None:
            mean_t = torch.tensor(self.mean, dtype=torch.float32).view(-1, 1, 1)
            std_t  = torch.tensor(self.std,  dtype=torch.float32).view(-1, 1, 1)
            img_t  = (img_t - mean_t) / std_t

        if self.img_size is not None:
            h, w = img_t.shape[1:]
            if h != self.img_size or w != self.img_size:
                img_t = F.interpolate(
                    img_t.unsqueeze(0),
                    size=(self.img_size, self.img_size),
                    mode="bilinear", align_corners=False
                ).squeeze(0)
                lab_t = F.interpolate(
                    lab_t.unsqueeze(0).unsqueeze(0).float(),
                    size=(self.img_size, self.img_size),
                    mode="nearest"
                ).squeeze().long()

        if self.augment:
            if torch.rand(1).item() < 0.5:
                img_t = img_t.flip(2)
                lab_t = lab_t.flip(1)
            if torch.rand(1).item() < 0.5:
                img_t = img_t.flip(1)
                lab_t = lab_t.flip(0)
            k = torch.randint(0, 4, (1,)).item()
            if k > 0:
                img_t = torch.rot90(img_t, k, [1, 2])
                lab_t = torch.rot90(lab_t, k, [0, 1])
            scale = 1.0 + (torch.rand(img_t.shape[0], 1, 1) - 0.5) * 0.2
            img_t = img_t * scale

        return img_t, lab_t


def compute_material_weights(dataset: CoastSegDataset):
    weights = []
    for lab_path in dataset.lab_paths:
        lab = load_label_tif(lab_path)
        ratio = np.isin(lab, MATERIAL_CLASS_INDICES).sum() / max(lab.size, 1)
        w = float(np.clip(1.0 + 3.0 * ratio, 0.5, 4.0))
        weights.append(w)
    return torch.tensor(weights, dtype=torch.double)


def build_weighted_sampler(dataset: CoastSegDataset):
    from torch.utils.data import WeightedRandomSampler
    wt = compute_material_weights(dataset)
    return WeightedRandomSampler(wt, num_samples=len(wt), replacement=True)


def count_class_pixels(lab_paths, num_classes=NUM_CLASSES, label_loader=None):
    loader = label_loader if label_loader is not None else load_label_tif
    counts = np.zeros(num_classes, dtype=np.int64)
    for p in lab_paths:
        lab = loader(p)
        for c in range(num_classes):
            counts[c] += (lab == c).sum()
    return counts
