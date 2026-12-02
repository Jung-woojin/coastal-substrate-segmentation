"""One model run: training, checkpoint selection and test outputs (training setup in code/README.md)."""
import os as _ros, sys as _rsys
_rcd = _ros.path.dirname(_ros.path.abspath(__file__))
while not _ros.path.exists(_ros.path.join(_rcd, "runcfg.py")) and _rcd != "/": _rcd = _ros.path.dirname(_rcd)
_rsys.path.insert(0, _rcd); import runcfg as _RC
import os, sys, json, time, math, random, hashlib, argparse, csv, types
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src_frozen"))
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler
import train_unet_aug as T
from dataset_aug import CoastSegDatasetAug
from dataset import compute_mean_std, count_class_pixels, load_label_tif, IGNORE_INDEX
import segmentation_models_pytorch as smp

BASE = {   # base configuration -> (encoder, decoder, encoder_weights); --config = base + "_W0" | "_W1" | "_W2" (cross-entropy class weights)
    "r50_upp_imagenet": ("resnet50", "unetplusplus", "pretrained"),
    "r50_upp_ssl4eo": ("resnet50", "ssl4eo_upp", "pretrained"),
    "r50_upp_random": ("resnet50", "unetplusplus", "random"),
    "r50_dlv3p_imagenet": ("resnet50", "deeplabv3plus", "pretrained"),
    "r50_dlv3p_ssl4eo": ("resnet50", "ssl4eo_dlv3p", "pretrained"),
    "r50_dlv3p_random": ("resnet50", "deeplabv3plus", "random"),
    "cnxt_dlv3p_imagenet": ("convnext_tiny.fb_in1k", "deeplabv3plus_os16", "pretrained"),
    "cnxt_dlv3p_random": ("convnext_tiny.fb_in1k", "deeplabv3plus_os16", "random"),
    "segf_b2_imagenet": ("mit_b2", "segformer", "pretrained"),
    "segf_b2_random": ("mit_b2", "segformer", "random"),
    # sensitivity runs (ResNet-50-UNet++)
    "s1_r50_upp_random_enclr_x5": ("resnet50", "unetplusplus", "random"),
    "s2_r50_upp_imagenet_enclr_x0.1": ("resnet50", "unetplusplus", "pretrained"),
    "s3_r50_upp_ssl4eo_enclr_x0.1": ("resnet50", "ssl4eo_upp", "pretrained"),
    "s4_r50_upp_ssl4eo_reflectance": ("resnet50", "ssl4eo_upp", "pretrained"),
}
BASE_OPTS = {
    "r50_upp_ssl4eo": dict(smp_init=True),
    "s1_r50_upp_random_enclr_x5": dict(lr_encoder=T.LR_ENCODER * 5),
    "s2_r50_upp_imagenet_enclr_x0.1": dict(lr_encoder=T.LR_ENCODER * 0.1),
    "s3_r50_upp_ssl4eo_enclr_x0.1": dict(smp_init=True, lr_encoder=T.LR_ENCODER * 0.1),
    "s4_r50_upp_ssl4eo_reflectance": dict(smp_init=True, input_norm="reflectance"),   # stored value / 10000 (after the loader's [0, 10000] clip), no z-score
}
CW = ("W0", "W1", "W2")
CONFIGS = {f"{b}_{w}": v for b, v in BASE.items() for w in CW}
CONFIG_OPTS = {f"{b}_{w}": dict(BASE_OPTS.get(b, {}), cw=w) for b in BASE for w in CW}
MAX_EPOCHS, PATIENCE, MIN_DELTA, T_COS, ETA_MIN = 300, 50, 0.003, 300, 1e-6
NC = T.NUM_CLASSES; MAT = list(T.MATERIAL_CLASS_INDICES)
assert T.LOSS_W_CE == 1.0 and T.LOSS_W_DICE == 1.0 and MAT == [1, 2, 3, 4]


def sha16(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def lr_factor(base, e):
    """LR / base after e scheduler steps (from 0); ETA_MIN at e = T_COS."""
    ee = min(e, T_COS)
    return (ETA_MIN + (base - ETA_MIN) * 0.5 * (1 + math.cos(math.pi * ee / T_COS))) / base


class PermSampler(Sampler):
    """Each epoch: a permutation of the training tiles (no replacement, no weights) and one augmentation seed per sample, from one generator."""
    def __init__(self, n, gen):
        self.n = n; self.gen = gen; self.last_idx = None
    def __len__(self): return self.n
    def __iter__(self):
        idx = torch.randperm(self.n, generator=self.gen)
        sd = torch.randint(0, 2 ** 31 - 1, (self.n,), generator=self.gen)
        self.last_idx = idx.numpy().copy()
        self.last_hash = hashlib.sha256(idx.numpy().tobytes() + sd.numpy().tobytes()).hexdigest()[:16]
        return iter(zip(idx.tolist(), sd.tolist()))


class SeededAug(Dataset):
    """Takes (index, seed), seeds the torch RNG and calls the augmenting __getitem__ of the dataset."""
    def __init__(self, base): self.base = base
    def __len__(self): return len(self.base)
    def __getitem__(self, item):
        i, s = item
        torch.manual_seed(int(s)); return self.base[i]


def _nospec_basic_aug(self, img_t, lab_t):
    """Same random draws as dataset_aug._basic_aug; the per-band jitter is drawn but not applied."""
    if torch.rand(1).item() < 0.5:
        img_t = img_t.flip(2); lab_t = lab_t.flip(-1)
    if torch.rand(1).item() < 0.5:
        img_t = img_t.flip(1); lab_t = lab_t.flip(-2)
    if torch.rand(1).item() < 0.75:
        k = torch.randint(1, 4, (1,)).item()
        img_t = torch.rot90(img_t, k, [1, 2])
        lab_t = torch.rot90(lab_t, k, [-2, -1])
    n_spectral = min(9, img_t.shape[0])
    _scale = 1.0 + (torch.rand(n_spectral, 1, 1) - 0.5) * 0.2      # drawn, not applied
    img_t = img_t.clone()
    return img_t, lab_t


def _nospec_gaussian_noise(self, img_t):
    """Same random draws as dataset_aug._gaussian_noise; the noise is not added."""
    if torch.rand(1).item() > 0.5:
        return img_t
    n_spectral = min(9, img_t.shape[0])
    img_t = img_t.clone()
    _noise = torch.randn_like(img_t[:n_spectral]) * self.noise_std   # drawn, not applied
    return img_t


def build(config):
    enc, dec, wts = CONFIGS[config]
    if dec == "segformer":
        m = smp.Segformer(encoder_name=enc, encoder_weights=("imagenet" if wts == "pretrained" else None), in_channels=9, classes=NC)
        print(f"[Model] Segformer {enc} | {wts} | total {sum(p.numel() for p in m.parameters())/1e6:.2f}M", flush=True)
        return m
    if enc.startswith("convnext"):
        m = smp.DeepLabV3Plus(encoder_name=f"tu-{enc}", encoder_weights=("imagenet" if wts == "pretrained" else None), encoder_output_stride=16, in_channels=9, classes=NC, activation=None)
        print(f"[Model] {enc} + DeepLabV3Plus(os16) | {wts} | total {sum(p.numel() for p in m.parameters())/1e6:.2f}M", flush=True)
        return m
    if wts == "random":
        cls = {"unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus}[dec]
        m = cls(encoder_name=T.ENCODER_CHOICES[enc], encoder_weights=None, in_channels=9, classes=NC, activation=None)
        print(f"[Model] {enc} + {dec} | scratch initialization (encoder_weights=None) | total {sum(p.numel() for p in m.parameters())/1e6:.1f}M", flush=True)
        return m
    m = T.build_model(enc, dec)
    if dec == "ssl4eo_dlv3p":    # same head as smp DeepLabV3Plus (kernel 1, upsampling 4), as in the ImageNet model
        m.segmentation_head = smp.base.SegmentationHead(256, NC, kernel_size=1, upsampling=4)
        print(f"[Model] ssl4eo_dlv3p head → smp DeepLabV3Plus default (kernel 1, upsampling 4) | total {sum(p.numel() for p in m.parameters())/1e6:.1f}M", flush=True)
    if CONFIG_OPTS.get(config, {}).get("smp_init"):  # same order as smp SegmentationModel.initialize()
        smp.base.initialization.initialize_decoder(m.decoder); smp.base.initialization.initialize_head(m.segmentation_head)
        print("[Model] smp_init: smp initialize_decoder/initialize_head applied to the decoder and head", flush=True)
    return m


def class_weights(cw, counts, present_valid):
    """Cross-entropy class weights W0 (all 1), W1 (1 / ln(1.02 + p_c)) or W2 (median(f) / f_c); classes absent from training get 0."""
    counts = np.asarray(counts, np.float64); present_valid = np.asarray(present_valid, np.float64); has = counts > 0; w = np.zeros(NC)
    if cw == "W0": w[:] = 1.0; w[~has] = 0.0
    elif cw == "W1": p = counts / counts.sum(); w[has] = 1.0 / np.log(1.02 + p[has])
    elif cw == "W2": f = np.where(has, counts / np.maximum(present_valid, 1), np.nan); w[has] = np.nanmedian(f) / f[has]
    else: raise ValueError(cw)
    return w


def evaluate(model, loader, device, want_logits=False, want_pred=False):
    """Per-tile 5 x 5 confusion matrices and, optionally, float16 logits, predictions and 4 x 4 substrate matrices."""
    model.eval(); cms, logits, p5, p4, cmo = [], [], [], [], []
    with torch.inference_mode():
        for imgs, labs in loader:
            imgs = imgs.to(device); out = model(imgs); out = out[0] if isinstance(out, (tuple, list)) else out
            pred = out.argmax(1).cpu().numpy().astype(np.int64); g = labs.numpy().astype(np.int64)
            s4 = (1 + out[:, 1:5].argmax(1)).cpu().numpy().astype(np.int64) if want_pred else None
            for b in range(g.shape[0]):
                v = g[b] >= 0
                cms.append(np.bincount(g[b][v] * NC + pred[b][v], minlength=NC * NC).reshape(NC, NC))
                if want_pred:
                    s = (g[b] >= 1) & (g[b] <= 4); cmo.append(np.bincount((g[b][s] - 1) * 4 + (s4[b][s] - 1), minlength=16).reshape(4, 4))
                    p5.append(pred[b].astype(np.uint8)); p4.append(s4[b].astype(np.uint8))
            if want_logits: logits.append(out.cpu().numpy().astype(np.float16))
    extra = dict(pred5=np.stack(p5), pred4=np.stack(p4), oracle_cm=np.stack(cmo)) if want_pred else None
    return np.stack(cms), (np.concatenate(logits) if want_logits else None), extra


def metrics(cm):
    M = cm.astype(float); iou = np.full(NC, np.nan); prec = np.full(NC, np.nan); rec = np.full(NC, np.nan)
    for c in range(NC):
        tp = M[c, c]; fp = M[:, c].sum() - tp; fn = M[c].sum() - tp
        if tp + fp + fn: iou[c] = tp / (tp + fp + fn)
        if tp + fp: prec[c] = tp / (tp + fp)
        if tp + fn: rec[c] = tp / (tp + fn)
    sup = M.sum(1)[MAT]
    return dict(miou5=float(np.nanmean(iou)), sub_miou=float(np.nanmean(iou[MAT])), sub_fwiou=float(np.nansum(iou[MAT] * sup / max(sup.sum(), 1))),
                iou=iou.tolist(), prec=prec.tolist(), rec=rec.tolist())


def save_atomic(obj, path):
    tmp = str(path) + ".tmp"; torch.save(obj, tmp); os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True); ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--split-id", required=True, help="training_code_split_name of the split file")
    ap.add_argument("--split-json", default=None, help="default: the file under DATASET_ROOT/splits with this training_code_split_name")
    ap.add_argument("--labels-dir", default=f"{_RC.DATASET_ROOT}/labels_raw"); ap.add_argument("--images-dir", default=f"{_RC.DATASET_ROOT}/images")
    ap.add_argument("--dataset-id", default=_RC.DATASET_ID); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-dir", required=True); ap.add_argument("--stats-cache", default=f"{_RC.CACHE_ROOT}/stats_cache")
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS); ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--save-last-every", type=int, default=5); ap.add_argument("--no-final-infer", action="store_true")
    a = ap.parse_args()
    if a.split_json is None: a.split_json = _RC.split_json(a.split_id)
    print(f"[run] dataset_id={a.dataset_id} DATASET_ROOT={_RC.DATASET_ROOT} CACHE_ROOT={_RC.CACHE_ROOT}", flush=True)
    rd = Path(a.run_dir); rd.mkdir(parents=True, exist_ok=True)
    if (rd / "RUN_COMPLETE.json").exists(): print("already complete; exiting"); return
    dev = torch.device("cuda")
    sp = json.load(open(a.split_json)); assert sp.get("dataset_id") == a.dataset_id, "dataset_id of the split does not match"
    tiles = {k: sorted(sp["tiles"][k]) for k in ("train", "val", "test")}
    img = lambda t: Path(a.images_dir) / f"{t}_sat.tif"; lab = lambda t: Path(a.labels_dir) / f"{t}_gt_watermasked.tif"
    for k, v in tiles.items():
        miss = [t for t in v if not (img(t).exists() and lab(t).exists())]; assert not miss, f"{k}: missing files {miss[:3]}"
    opts = CONFIG_OPTS.get(a.config, {})
    assert Path(a.labels_dir).name == "labels_raw", f"--labels-dir must be labels_raw: {a.labels_dir}"
    # normalization statistics of the training tiles, cached per split (the class pixel counts are only recorded)
    cache = Path(a.stats_cache) / f"{a.split_id}.json"
    if not cache.exists():
        mean, std = compute_mean_std([img(t) for t in tiles["train"]])
        counts = count_class_pixels([lab(t) for t in tiles["train"]], num_classes=NC)
        st = dict(split_id=a.split_id, dataset_id=a.dataset_id, n_train=len(tiles["train"]), mean=[float(x) for x in mean], std=[float(x) for x in std],
                  class_counts=[int(x) for x in counts], train_tiles_sha16=hashlib.sha256("|".join(tiles["train"]).encode()).hexdigest()[:16])
        cache.parent.mkdir(parents=True, exist_ok=True); tmp = str(cache) + f".{os.getpid()}.tmp"; json.dump(st, open(tmp, "w"), indent=1)
        if not cache.exists(): os.replace(tmp, cache)
    st = _RC.check_json(json.load(open(cache)), str(cache))
    assert st["train_tiles_sha16"] == hashlib.sha256("|".join(tiles["train"]).encode()).hexdigest()[:16]
    mean, std = np.array(st["mean"], np.float32), np.array(st["std"], np.float32)
    cfc = Path(a.stats_cache) / f"{a.split_id}__classfreq.json"                     # class pixel counts per training tile (for the class weights)
    if not cfc.exists():
        per = np.stack([np.bincount(lb[lb >= 0], minlength=NC)[:NC] for lb in (load_label_tif(lab(t)) for t in tiles["train"])]).astype(np.int64)
        cf = dict(split_id=a.split_id, dataset_id=a.dataset_id, n_train=len(tiles["train"]), counts=per.sum(0).tolist(), present_valid=[int(per[per[:, c] > 0].sum()) for c in range(NC)],
                  n_tiles_with_class=[int((per[:, c] > 0).sum()) for c in range(NC)], train_tiles_sha16=hashlib.sha256("|".join(tiles["train"]).encode()).hexdigest()[:16])
        tmp = str(cfc) + f".{os.getpid()}.tmp"; json.dump(cf, open(tmp, "w"), indent=1)
        if not cfc.exists(): os.replace(tmp, cfc)
    cf = _RC.check_json(json.load(open(cfc)), str(cfc)); assert cf["train_tiles_sha16"] == st["train_tiles_sha16"]
    CWN = opts["cw"]; cw_w = class_weights(CWN, cf["counts"], cf["present_valid"])
    print(f"[Loss] cross-entropy class weights {CWN}: " + " ".join(f"{n}={v:.4f}" for n, v in zip(T.CLASS_NAMES, cw_w)), flush=True)
    refl = opts.get("input_norm") == "reflectance"
    ds_mean, ds_std = (None, None) if refl else (mean, std)
    def ds(k, augment):
        d = CoastSegDatasetAug(a.images_dir, a.labels_dir, mean=ds_mean, std=ds_std, augment=augment, img_size=T.IMG_SIZE,
                               cutmix_prob=(0.0 if augment else 0.3), grid_distortion_prob=(0.0 if augment else 0.3), gravel_paste_prob=0.0, label_smooth_size=0, merge_gravel_rock=False)
        d.img_paths = [img(t) for t in tiles[k]]; d.lab_paths = [lab(t) for t in tiles[k]]; return d
    tr_base, va, te = ds("train", True), ds("val", False), ds("test", False)
    tr_base._basic_aug = types.MethodType(_nospec_basic_aug, tr_base); tr_base._gaussian_noise = types.MethodType(_nospec_gaussian_noise, tr_base)
    AUG = dict(flip_lr_p=0.5, flip_ud_p=0.5, rot90_p=0.75, rot90_k=[1, 2, 3], random_resized_crop_p=0.5, random_resized_crop_side=[0.5, 1.0],
               spectral_jitter=False, gaussian_noise=False, grid_distortion_p=tr_base.grid_distortion_prob, cutmix_p=tr_base.cutmix_prob, gravel_paste_p=tr_base.gravel_paste_prob,
               augment=tr_base.augment, basic_aug_fn=tr_base._basic_aug.__func__.__name__, noise_fn=tr_base._gaussian_noise.__func__.__name__)
    print("[Data] augmentation " + json.dumps(AUG), flush=True)
    data_gen = torch.Generator(); data_gen.manual_seed(a.seed * 1000003 + 17)   # stream for sampling and augmentation only
    sampler = PermSampler(len(tr_base), data_gen)
    tl = DataLoader(SeededAug(tr_base), batch_size=T.BATCH_SIZE, sampler=sampler, num_workers=a.num_workers, pin_memory=True, drop_last=True, persistent_workers=a.num_workers > 0)
    vl = DataLoader(va, batch_size=8, shuffle=False, num_workers=a.num_workers, pin_memory=True)
    # model (initialization uses the global RNG)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    model = build(a.config).to(dev)
    crit = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, weight=torch.tensor(cw_w, dtype=torch.float32, device=dev))
    enc_p = [p for n, p in model.named_parameters() if "encoder" in n and p.requires_grad]; dec_p = [p for n, p in model.named_parameters() if "encoder" not in n and p.requires_grad]
    LR_ENC = float(opts.get("lr_encoder", T.LR_ENCODER))
    opt = torch.optim.AdamW([{"params": enc_p, "lr": LR_ENC}, {"params": dec_p, "lr": T.LR_DECODER}], weight_decay=T.WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, [lambda e, b=LR_ENC: lr_factor(b, e), lambda e, b=T.LR_DECODER: lr_factor(b, e)])
    last, best_p, log_p = rd / "last.pth", rd / "best.pth", rd / "train_log.csv"
    state = dict(epoch=0, best_val=-1.0, best_epoch=0, es_ref=float("-inf"), es_pat=0, stopped=False, attempt=1)
    val_tile_cms = []
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"]); state = ck["state"]; state["attempt"] += 1
        torch.set_rng_state(ck["rng_torch"]); torch.cuda.set_rng_state_all(ck["rng_cuda"]); np.random.set_state(ck["rng_np"]); random.setstate(ck["rng_py"]); data_gen.set_state(ck["rng_data"])
        val_tile_cms = list(ck["val_tile_cms"])
        lines = open(log_p).read().splitlines(); open(log_p, "w").write("\n".join(lines[:1 + state["epoch"]]) + "\n")
        print(f"[Resume] attempt {state['attempt']} epoch {state['epoch']}, continuing from the next epoch", flush=True)
    else:
        with open(log_p, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_miou5", "val_sub_miou", "val_sub_fwiou"] + [f"val_iou_{n}" for n in T.CLASS_NAMES] +
                                   [f"val_prec_{n}" for n in T.CLASS_NAMES] + [f"val_rec_{n}" for n in T.CLASS_NAMES] + ["lr_enc", "lr_dec", "best_epoch", "best_val", "es_ref", "es_patience", "sec", "sampler_sha16", "n_skip"])
    meta = dict(run_id=a.run_id, config=a.config, seed=a.seed, dataset_id=a.dataset_id, split_id=a.split_id, split_json=a.split_json, labels_dir=a.labels_dir,
                stats_cache=str(cache), mean_sha16=sha16(mean), std_sha16=sha16(std), input_norm=("reflectance" if refl else "zscore"),
                loss=dict(terms=["cross_entropy", "soft_dice_5class"], coefficients=[T.LOSS_W_CE, T.LOSS_W_DICE], ce_class_weight_scheme=CWN, ce_class_weights=[float(x) for x in cw_w], class_freq=dict(counts=cf["counts"], present_valid=cf["present_valid"], n_tiles_with_class=cf["n_tiles_with_class"], cache=str(cfc)),
                          ce_class_weight_formula={"W0": "1", "W1": "1/ln(1.02+p_c), p_c = class share of valid training pixels", "W2": "median(f)/f_c, f_c = class pixels / valid pixels of training tiles containing the class"}[CWN], dice="multiclass soft Dice over the mini-batch, classes present in the batch",
                          substrate_only_terms=False, ignore_index=IGNORE_INDEX),
                sampling=dict(method="each epoch: every training tile once, random order from a seeded torch.Generator (torch.randperm); no replacement, no weights", drop_last=True, batch_size=T.BATCH_SIZE),
                lr_schedule=dict(type="cosine", t_max_epochs=T_COS, eta_min=ETA_MIN, max_epochs=a.max_epochs, base_lr_encoder=LR_ENC, base_lr_decoder=T.LR_DECODER, weight_decay=T.WEIGHT_DECAY,
                                 early_stopping=dict(metric="val substrate mIoU", patience=PATIENCE, min_delta=MIN_DELTA)),
                trainer_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), src_frozen=open(HERE / "src_frozen_sha256.txt").read(),
                host=os.uname().nodename, cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"), gpu=torch.cuda.get_device_name(0), torch=torch.__version__, augment=AUG,
                lr_check={e: [round(LR_ENC * lr_factor(LR_ENC, e), 9), round(T.LR_DECODER * lr_factor(T.LR_DECODER, e), 9)] for e in (0, 1, 150, 299, 300)})
    json.dump(meta, open(rd / f"run_meta_attempt{state['attempt']}.json", "w"), ensure_ascii=False, indent=1)
    while not state["stopped"] and state["epoch"] < a.max_epochs:
        ep = state["epoch"] + 1; t0 = time.time(); model.train(); tot, n, n_skip, n_seen = 0.0, 0, 0, 0
        for imgs, labs in tl:
            n_seen += imgs.size(0)
            imgs, labs = imgs.to(dev, non_blocking=True), labs.to(dev, non_blocking=True)
            opt.zero_grad(); out = model(imgs); out = out[0] if isinstance(out, (tuple, list)) else out
            loss = T.LOSS_W_CE * crit(out, labs) + T.LOSS_W_DICE * T.multiclass_dice_loss(out, labs)
            if not torch.isfinite(loss): n_skip += 1; continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0); opt.step()
            tot += loss.item() * imgs.size(0); n += imgs.size(0)
        if ep == 1:
            ix = sampler.last_idx; nb = len(ix) // T.BATCH_SIZE
            json.dump(dict(n_train=len(tr_base), permutation_len=int(len(ix)), permutation_unique=int(len(np.unique(ix))), each_tile_once_in_permutation=bool(sorted(ix.tolist()) == list(range(len(tr_base)))),
                           n_batches=nb, samples_used_in_loop=n_seen, dropped_by_drop_last=[tiles["train"][i] for i in ix[nb * T.BATCH_SIZE:].tolist()],
                           used_unique=int(len(np.unique(ix[:nb * T.BATCH_SIZE]))), sampler_sha16=sampler.last_hash), open(rd / "first_epoch_sampling.json", "w"), indent=1)
        sch.step()
        tcm, _, _ = evaluate(model, vl, dev); m = metrics(tcm.sum(0)); v = m["sub_miou"]; val_tile_cms.append(tcm.astype(np.int32))
        if v > state["best_val"]:                                   # strictly higher (the earlier epoch is kept on ties)
            state["best_val"], state["best_epoch"] = v, ep
            save_atomic({"epoch": ep, "model_state": model.state_dict(), "mean": ds_mean, "std": ds_std, "metrics": m}, best_p)
        if v > state["es_ref"] + MIN_DELTA: state["es_ref"], state["es_pat"] = v, 0
        else: state["es_pat"] += 1
        state["epoch"] = ep
        if state["es_pat"] >= PATIENCE: state["stopped"] = True
        with open(log_p, "a", newline="") as f:
            csv.writer(f).writerow([ep, tot / max(n, 1), m["miou5"], v, m["sub_fwiou"]] + m["iou"] + m["prec"] + m["rec"] +
                                   [opt.param_groups[0]["lr"], opt.param_groups[1]["lr"], state["best_epoch"], state["best_val"], state["es_ref"], state["es_pat"], round(time.time() - t0, 1), sampler.last_hash, n_skip])
        print(f"[{ep:3d}] loss {tot/max(n,1):.4f} | val sub_mIoU {v:.4f} (best {state['best_val']:.4f}@{state['best_epoch']}) | es {state['es_pat']}/{PATIENCE} | {time.time()-t0:.0f}s", flush=True)
        if ep % a.save_last_every == 0 or state["stopped"] or ep == a.max_epochs:
            save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "state": state, "rng_torch": torch.get_rng_state(),
                         "rng_cuda": torch.cuda.get_rng_state_all(), "rng_np": np.random.get_state(), "rng_py": random.getstate(), "rng_data": data_gen.get_state(),
                         "val_tile_cms": np.stack(val_tile_cms)}, last)
    np.savez_compressed(rd / "val_tile_cm_by_epoch.npz", cm=np.stack(val_tile_cms), tiles=np.array(tiles["val"]))
    if a.no_final_infer: return
    # best.pth on the validation and test tiles (fp32) and the test outputs
    ck = torch.load(best_p, map_location=dev, weights_only=False); model.load_state_dict(ck["model_state"])
    out = {}
    for k, d in (("val", va), ("test", te)):
        L = DataLoader(d, batch_size=8, shuffle=False, num_workers=a.num_workers, pin_memory=True)
        cm, lg, ex = evaluate(model, L, dev, want_logits=True, want_pred=(k == "test"))
        np.savez_compressed(rd / f"{k}_tile_cm.npz", cm=cm, tiles=np.array(tiles[k]))
        np.save(rd / f"{k}_logits_fp16.npy", lg)
        if ex is not None:
            np.savez_compressed(rd / "test_tile_oracle_cm.npz", cm=ex["oracle_cm"], tiles=np.array(tiles[k]))
            np.savez_compressed(rd / "test_pred5.npz", pred=ex["pred5"], tiles=np.array(tiles[k])); np.savez_compressed(rd / "test_pred4.npz", pred=ex["pred4"], tiles=np.array(tiles[k]))
        out[k] = metrics(cm.sum(0))
    def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
    done = dict(meta, status="complete", epochs_run=state["epoch"], best_epoch=state["best_epoch"], best_val_sub_miou=state["best_val"], stopped_early=state["stopped"],
                attempts=state["attempt"], val=out["val"], test=out["test"], best_val_metrics=ck["metrics"], best_sha256=fsha(best_p),
                files={p.name: fsha(p) for p in rd.iterdir() if p.suffix in (".npz", ".npy")}, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(done, open(rd / "RUN_COMPLETE.json", "w"), ensure_ascii=False, indent=1)
    print(f"[Done] best epoch {state['best_epoch']} val {state['best_val']:.4f} | test sub_mIoU {out['test']['sub_miou']:.4f}", flush=True)


if __name__ == "__main__":
    main()
