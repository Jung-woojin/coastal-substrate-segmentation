from pathlib import Path
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from dataset import (
    CLASS_NAMES, NUM_CLASSES, MATERIAL_CLASS_INDICES,
    BACKGROUND_CLASS_INDEX, IGNORE_INDEX, PALETTE,
    SENTINEL2_WAVELENGTHS, CLASS_MAP,
    load_tif_multiband, load_label_tif,
    compute_mean_std, count_class_pixels, build_weighted_sampler,
    compute_material_weights,
)

_IMG_CACHE: dict = {}
_LAB_CACHE: dict = {}


def _cached_load_img(path):
    key = str(path)
    cached = _IMG_CACHE.get(key)
    if cached is None:
        cached = load_tif_multiband(path)
        _IMG_CACHE[key] = cached
    arr, valid = cached
    return arr.copy(), valid.copy()


def _cached_load_lab(path, loader):
    key = str(path)
    cached = _LAB_CACHE.get(key)
    if cached is None:
        cached = loader(path)
        _LAB_CACHE[key] = cached
    return cached.copy()


def majority_filter_label(lab_np, size, protect_classes=None):
    from scipy.ndimage import uniform_filter
    counts = np.zeros((NUM_CLASSES, *lab_np.shape), dtype=np.float32)
    for c in range(NUM_CLASSES):
        counts[c] = uniform_filter((lab_np == c).astype(np.float32), size=size)
    smoothed = counts.argmax(0).astype(np.int64)
    if protect_classes:
        protect_mask = np.isin(lab_np, protect_classes)
        smoothed[protect_mask] = lab_np[protect_mask]
    return smoothed


class CoastSegDatasetAug(Dataset):

    def __init__(self, img_dir, lab_dir, mean=None, std=None,
                 per_tile_standardize=False,
                 augment=False, img_size=256,
                 cutmix_prob=0.3, noise_std=0.01,
                 grid_distortion_prob=0.3, gravel_paste_prob=0.0,
                 label_smooth_size=0, label_smooth_protect=(2, 4),
                 merge_gravel_rock=False, label_loader=None,
                 extra_channel_dir=None, extra_channel_mu=0.0, extra_channel_sd=1.0,
                 split_extra_channel=False):
        self.per_tile_standardize = per_tile_standardize
        self.extra_channel_dir = Path(extra_channel_dir) if extra_channel_dir is not None else None
        self.extra_channel_mu = extra_channel_mu
        self.extra_channel_sd = extra_channel_sd
        self.split_extra_channel = split_extra_channel
        self.label_loader = label_loader if label_loader is not None else load_label_tif
        self.img_dir    = Path(img_dir)
        self.lab_dir    = Path(lab_dir)
        self.mean       = mean
        self.std        = std
        self.augment    = augment
        self.img_size   = img_size
        self.cutmix_prob = cutmix_prob
        self.noise_std  = noise_std
        self.grid_distortion_prob = grid_distortion_prob
        self.gravel_paste_prob    = gravel_paste_prob
        self.merge_gravel_rock    = merge_gravel_rock
        self.label_smooth_size    = label_smooth_size
        self.label_smooth_protect = label_smooth_protect
        self.cutmix_weights = None
        self.gravel_tile_indices = None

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

        print(f"[CoastSegDatasetAug] {len(self.img_paths)} pairs loaded")

    def __len__(self):
        return len(self.img_paths)

    def _load(self, idx):
        img_np, valid = _cached_load_img(self.img_paths[idx])
        lab_np        = _cached_load_lab(self.lab_paths[idx], self.label_loader)
        is_frac = (lab_np.ndim == 3)
        if is_frac:
            assert not self.merge_gravel_rock and not (self.label_smooth_size and self.label_smooth_size > 1), \
                "frac-direct/frac-hier cannot be combined with merge_gravel_rock or label_smooth_size"
        if self.merge_gravel_rock:
            lab_np = lab_np.copy()
            lab_np[lab_np == 4] = 2
        if self.label_smooth_size and self.label_smooth_size > 1:
            lab_np = majority_filter_label(lab_np, self.label_smooth_size,
                                            protect_classes=self.label_smooth_protect)
        img_t = torch.from_numpy(img_np.transpose(2, 0, 1))
        lab_t = torch.from_numpy(lab_np)
        valid_t = torch.from_numpy(valid)
        img_t[:, ~valid_t] = 0.0
        if is_frac:
            lab_t[:, ~valid_t] = 0.0

        if getattr(self, "per_tile_standardize", False):
            _v = valid_t
            if _v.any():
                _f = img_t[:, _v]
                _m = _f.mean(dim=1).view(-1, 1, 1)
                _s = _f.std(dim=1, unbiased=False).view(-1, 1, 1).clamp_min(1e-6)
                img_t = (img_t - _m) / _s
                img_t[:, ~_v] = 0.0
        elif self.mean is not None and self.std is not None:
            mean_t = torch.tensor(self.mean, dtype=torch.float32).view(-1, 1, 1)
            std_t  = torch.tensor(self.std,  dtype=torch.float32).view(-1, 1, 1)
            img_t  = (img_t - mean_t) / std_t

        if self.extra_channel_dir is not None:
            tile_id = self.img_paths[idx].stem.replace("_sat", "")
            dist_raw = np.load(self.extra_channel_dir / f"{tile_id}.npy")
            dist_std = (dist_raw.astype(np.float32) - self.extra_channel_mu) / self.extra_channel_sd
            dist_t = torch.from_numpy(dist_std).unsqueeze(0)
            dist_t[:, ~valid_t] = 0.0
            img_t = torch.cat([img_t, dist_t], dim=0)

        if self.img_size is not None:
            h, w = img_t.shape[1:]
            if h != self.img_size or w != self.img_size:
                img_t = F.interpolate(
                    img_t.unsqueeze(0),
                    size=(self.img_size, self.img_size),
                    mode="bilinear", align_corners=False
                ).squeeze(0)
                if is_frac:
                    lab_t = F.interpolate(
                        lab_t.unsqueeze(0), size=(self.img_size, self.img_size), mode="nearest"
                    ).squeeze(0)
                else:
                    lab_t = F.interpolate(
                        lab_t.unsqueeze(0).unsqueeze(0).float(),
                        size=(self.img_size, self.img_size),
                        mode="nearest"
                    ).squeeze().long()

        return img_t, lab_t

    def _basic_aug(self, img_t, lab_t):
        if torch.rand(1).item() < 0.5:
            img_t = img_t.flip(2); lab_t = lab_t.flip(-1)
        if torch.rand(1).item() < 0.5:
            img_t = img_t.flip(1); lab_t = lab_t.flip(-2)
        if torch.rand(1).item() < 0.75:
            k = torch.randint(1, 4, (1,)).item()
            img_t = torch.rot90(img_t, k, [1, 2])
            lab_t = torch.rot90(lab_t, k, [-2, -1])
        n_spectral = min(9, img_t.shape[0])
        scale = 1.0 + (torch.rand(n_spectral, 1, 1) - 0.5) * 0.2
        img_t = img_t.clone()
        img_t[:n_spectral] = img_t[:n_spectral] * scale
        return img_t, lab_t

    def _random_resized_crop(self, img_t, lab_t):
        if torch.rand(1).item() > 0.5:
            return img_t, lab_t
        scale = torch.empty(1).uniform_(0.5, 1.0).item()
        h = w = self.img_size
        ch = max(int(h * scale), 32)
        cw = max(int(w * scale), 32)
        top  = torch.randint(0, h - ch + 1, (1,)).item()
        left = torch.randint(0, w - cw + 1, (1,)).item()
        img_t = img_t[:, top:top+ch, left:left+cw]
        lab_t = lab_t[..., top:top+ch, left:left+cw]
        img_t = F.interpolate(
            img_t.unsqueeze(0), size=(h, w),
            mode="bilinear", align_corners=False
        ).squeeze(0)
        if lab_t.dim() == 3:
            lab_t = F.interpolate(lab_t.unsqueeze(0), size=(h, w), mode="nearest").squeeze(0)
        else:
            lab_t = F.interpolate(
                lab_t.unsqueeze(0).unsqueeze(0).float(), size=(h, w),
                mode="nearest"
            ).squeeze().long()
        return img_t, lab_t

    def _grid_distortion(self, img_t, lab_t, num_steps=5, distort_limit=0.15):
        if torch.rand(1).item() > self.grid_distortion_prob:
            return img_t, lab_t
        h = w = self.img_size
        dx = (torch.rand(1, 1, num_steps, num_steps) * 2 - 1) * distort_limit
        dy = (torch.rand(1, 1, num_steps, num_steps) * 2 - 1) * distort_limit
        dx = F.interpolate(dx, size=(h, w), mode="bilinear", align_corners=True)[0, 0]
        dy = F.interpolate(dy, size=(h, w), mode="bilinear", align_corners=True)[0, 0]

        ys, xs = torch.meshgrid(
            torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij"
        )
        grid = torch.stack([xs + dx, ys + dy], dim=-1).unsqueeze(0)

        img_warped = F.grid_sample(
            img_t.unsqueeze(0), grid, mode="bilinear",
            padding_mode="reflection", align_corners=True
        )[0]
        if lab_t.dim() == 3:
            lab_warped = F.grid_sample(
                lab_t.unsqueeze(0), grid, mode="nearest",
                padding_mode="reflection", align_corners=True
            )[0]
        else:
            lab_warped = F.grid_sample(
                lab_t.float().unsqueeze(0).unsqueeze(0), grid, mode="nearest",
                padding_mode="reflection", align_corners=True
            )[0, 0].long()
        return img_warped, lab_warped

    def _gravel_copy_paste(self, img_t, lab_t):
        if (self.gravel_tile_indices is None or len(self.gravel_tile_indices) == 0
                or torch.rand(1).item() > self.gravel_paste_prob):
            return img_t, lab_t
        assert lab_t.dim() == 2, "gravel copy-paste is not implemented for fraction targets (frac-direct/frac-hier)"

        GRAVEL_IDX = 2
        src_idx = self.gravel_tile_indices[
            torch.randint(0, len(self.gravel_tile_indices), (1,)).item()
        ]
        img2, lab2 = self._load(src_idx)
        gravel_mask = lab2 == GRAVEL_IDX
        if not gravel_mask.any():
            return img_t, lab_t

        h, w = lab_t.shape
        shift_y = torch.randint(-h // 4, h // 4 + 1, (1,)).item()
        shift_x = torch.randint(-w // 4, w // 4 + 1, (1,)).item()
        mask = torch.roll(gravel_mask, shifts=(shift_y, shift_x), dims=(0, 1))
        img2_shifted = torch.roll(img2, shifts=(shift_y, shift_x), dims=(1, 2))

        img_t[:, mask] = img2_shifted[:, mask]
        lab_t[mask] = GRAVEL_IDX
        return img_t, lab_t

    def _gaussian_noise(self, img_t):
        if torch.rand(1).item() > 0.5:
            return img_t
        n_spectral = min(9, img_t.shape[0])
        img_t = img_t.clone()
        img_t[:n_spectral] = img_t[:n_spectral] + torch.randn_like(img_t[:n_spectral]) * self.noise_std
        return img_t

    def _cutmix(self, img_t, lab_t):
        if torch.rand(1).item() > self.cutmix_prob:
            return img_t, lab_t

        if self.cutmix_weights is not None:
            rand_idx = torch.multinomial(self.cutmix_weights, 1).item()
        else:
            rand_idx = torch.randint(0, len(self), (1,)).item()
        img2, lab2 = self._load(rand_idx)
        img2, lab2 = self._basic_aug(img2, lab2)

        h = w = self.img_size
        lam   = torch.empty(1).uniform_(0.2, 0.8).item()
        cut_h = int(h * (1 - lam) ** 0.5)
        cut_w = int(w * (1 - lam) ** 0.5)
        cx    = torch.randint(0, w, (1,)).item()
        cy    = torch.randint(0, h, (1,)).item()
        x1 = max(cx - cut_w // 2, 0)
        y1 = max(cy - cut_h // 2, 0)
        x2 = min(cx + cut_w // 2, w)
        y2 = min(cy + cut_h // 2, h)

        img_t[:, y1:y2, x1:x2] = img2[:, y1:y2, x1:x2]
        lab_t[..., y1:y2, x1:x2] = lab2[..., y1:y2, x1:x2]
        return img_t, lab_t

    def __getitem__(self, idx):
        img_t, lab_t = self._load(idx)

        if self.augment:
            img_t, lab_t = self._basic_aug(img_t, lab_t)
            img_t, lab_t = self._random_resized_crop(img_t, lab_t)
            img_t, lab_t = self._grid_distortion(img_t, lab_t)
            img_t        = self._gaussian_noise(img_t)
            img_t, lab_t = self._cutmix(img_t, lab_t)
            img_t, lab_t = self._gravel_copy_paste(img_t, lab_t)

        if self.split_extra_channel:
            return img_t[:9], lab_t, img_t[9:10]

        return img_t, lab_t
