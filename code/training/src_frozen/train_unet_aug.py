import os as _ros, sys as _rsys
_rcd = _ros.path.dirname(_ros.path.abspath(__file__))
while not _ros.path.exists(_ros.path.join(_rcd, "runcfg.py")) and _rcd != "/": _rcd = _ros.path.dirname(_rcd)
_rsys.path.insert(0, _rcd); import runcfg as _RC

import argparse
import csv
import math
import os
import random
import re
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader, random_split

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from dataset_aug import (
    CoastSegDatasetAug, compute_mean_std,
    count_class_pixels, load_tif_multiband, compute_material_weights,
    load_label_tif,
    CLASS_NAMES, NUM_CLASSES, MATERIAL_CLASS_INDICES,
    BACKGROUND_CLASS_INDEX, IGNORE_INDEX, PALETTE,
)
from dataset import (
    load_label_tif_generic, load_frac_npz,
    CLASS_MAP_BG6, CLASS_NAMES_BG6, MATERIAL_CLASS_INDICES_BG6, BG_CLASS_INDICES_BG6,
    CLASS_MAP_BG12, CLASS_NAMES_BG12, MATERIAL_CLASS_INDICES_BG12, BG_CLASS_INDICES_BG12,
    CLASS_MAP_MASKORACLE, CLASS_NAMES_MASKORACLE, MATERIAL_CLASS_INDICES_MASKORACLE,
    BG_CLASS_INDICES_MASKORACLE,
)

torch.set_num_threads(2)

DATA_ROOT = Path(_RC.RUN_ROOT)
IMG_DIR   = Path(_RC.DATASET_ROOT) / "images"
LAB_DIR   = Path(_RC.DATASET_ROOT) / "labels_raw"

QC_KEEP_CSV = Path(_RC.RUN_ROOT) / "dataset_quality_output" / "keep.csv"

BATCH_SIZE   = 16
NUM_EPOCHS   = 500
LR_ENCODER   = 1e-4
LR_DECODER   = 5e-4
WEIGHT_DECAY = 0.05
IMG_SIZE     = 256
NUM_WORKERS  = int(os.environ.get("TRAIN_NUM_WORKERS", "3"))
ARM_IG_CFG = {"ibn": "none", "blurpool": 0}
ARM_E2_AUX_W = 0.0
PATIENCE     = 50
MIN_DELTA    = 0.003
LR_SCHEDULE_T_MAX = 280

LOSS_W_CE            = 1.0
LOSS_W_DICE          = 1.0
LOSS_W_MATERIAL_CE   = 1.5
LOSS_W_MATERIAL_DICE = 1.0

BG_CE_SCALE  = 0.3
MAT_CE_SCALE = 2.0


ENCODER_CHOICES = {
    "large":         "tu-convnext_large",
    "xlarge":        "tu-convnext_xlarge",
    "resnet_bit":    "tu-resnetv2_152x4_bit",
    "resnet_bit_md": "tu-resnetv2_101x3_bit",
    "resnet101":     "tu-resnet101",
    "resnext101":    "tu-resnext101_32x8d",
    "swinv2_base":   "tu-swinv2_base_window8_256",
    "resnext50":     "tu-resnext50_32x4d",
    "regnety_032":   "tu-regnety_032",
    "regnety_080":   "tu-regnety_080",
    "efficientnetv2_s": "tu-tf_efficientnetv2_s",
    "efficientnetv2_m": "tu-tf_efficientnetv2_m",
    "hrnet_w18":     "tu-hrnet_w18",
    "hrnet_w32":     "tu-hrnet_w32",
    "resnet50":      "tu-resnet50",
    "resnet152":     "tu-resnet152",
    "dofa_large":    None,
    "dofa_base":     None,
}

DECODER_CHOICES = {
    "deeplabv3plus": smp.DeepLabV3Plus,
    "unetplusplus":  smp.UnetPlusPlus,
    "unet":          smp.Unet,
    "fpn":           smp.FPN,
    "unetplusplus_ds": None,
    "unetplusplus_attgate": None,
    "unetplusplus_enctexture": None,
    "unetplusplus_postrefine": None,
    "simplehead": None,
    "ssl4eo_unetplusplus": None,
    "dofa_upernet": None,
    "satlas_unetplusplus": None,
    "ssl4eo_upp": None,
    "ssl4eo_unet": None,
    "ssl4eo_fpn": None,
    "ssl4eo_dlv3p": None,
}


class SpectralAttention(nn.Module):
    def __init__(self, num_bands=9, reduction=3):
        super().__init__()
        hidden = max(num_bands // reduction, 2)
        self.fc = nn.Sequential(
            nn.Linear(num_bands, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_bands),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        pooled = x.mean(dim=(2, 3))
        scale = self.fc(pooled).view(b, c, 1, 1)
        return x * scale


class ModelWithSpectralAttention(nn.Module):
    def __init__(self, base_model, num_bands=9):
        super().__init__()
        self.spectral_attn = SpectralAttention(num_bands)
        self.base_model = base_model

    def forward(self, x):
        return self.base_model(self.spectral_attn(x))


class AttentionGate(nn.Module):
    def __init__(self, x_channels, g_channels, inter_channels=None):
        super().__init__()
        inter_channels = inter_channels or max(x_channels // 2, 1)
        self.Wx = nn.Conv2d(x_channels, inter_channels, kernel_size=1, bias=True)
        self.Wg = nn.Conv2d(g_channels, inter_channels, kernel_size=1, bias=True)
        self.psi = nn.Conv2d(inter_channels, 1, kernel_size=1, bias=True)

    def forward(self, x, g):
        phi = F.relu(self.Wx(x) + self.Wg(g))
        alpha = torch.sigmoid(self.psi(phi))
        return x * alpha


class AttentionGatedDecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, use_norm="batchnorm",
                 interpolation_mode="nearest"):
        super().__init__()
        self.conv1 = smp.base.modules.Conv2dReLU(in_channels + skip_channels, out_channels, kernel_size=3,
                                    padding=1, use_norm=use_norm)
        self.conv2 = smp.base.modules.Conv2dReLU(out_channels, out_channels, kernel_size=3,
                                    padding=1, use_norm=use_norm)
        self.interpolation_mode = interpolation_mode
        self.gate = AttentionGate(x_channels=skip_channels, g_channels=in_channels) if skip_channels > 0 else None

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2.0, mode=self.interpolation_mode)
        if skip is not None:
            if self.gate is not None:
                skip = self.gate(skip, x)
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class AttentionGatedUnetPlusPlusDecoder(nn.Module):
    def __init__(self, encoder_channels, decoder_channels, n_blocks=5,
                 use_norm="batchnorm", interpolation_mode="nearest", center=False):
        super().__init__()
        if n_blocks != len(decoder_channels):
            raise ValueError(f"Model depth is {n_blocks}, but decoder_channels has {len(decoder_channels)} entries.")

        encoder_channels = encoder_channels[1:][::-1]
        head_channels = encoder_channels[0]
        self.in_channels = [head_channels] + list(decoder_channels[:-1])
        self.skip_channels = list(encoder_channels[1:]) + [0]
        self.out_channels = decoder_channels
        self.center = smp.decoders.unetplusplus.decoder.CenterBlock(
            head_channels, head_channels, use_norm=use_norm) if center else nn.Identity()

        kwargs = dict(use_norm=use_norm, interpolation_mode=interpolation_mode)
        blocks = {}
        for layer_idx in range(len(self.in_channels) - 1):
            for depth_idx in range(layer_idx + 1):
                if depth_idx == 0:
                    in_ch = self.in_channels[layer_idx]
                    skip_ch = self.skip_channels[layer_idx] * (layer_idx + 1)
                    out_ch = self.out_channels[layer_idx]
                else:
                    out_ch = self.skip_channels[layer_idx]
                    skip_ch = self.skip_channels[layer_idx] * (layer_idx + 1 - depth_idx)
                    in_ch = self.skip_channels[layer_idx - 1]
                blocks[f"x_{depth_idx}_{layer_idx}"] = AttentionGatedDecoderBlock(in_ch, skip_ch, out_ch, **kwargs)
        blocks[f"x_0_{len(self.in_channels) - 1}"] = AttentionGatedDecoderBlock(
            self.in_channels[-1], 0, self.out_channels[-1], **kwargs)
        self.blocks = nn.ModuleDict(blocks)
        self.depth = len(self.in_channels) - 1

    def forward(self, features):
        features = features[1:][::-1]
        dense_x = {}
        for layer_idx in range(len(self.in_channels) - 1):
            for depth_idx in range(self.depth - layer_idx):
                if layer_idx == 0:
                    output = self.blocks[f"x_{depth_idx}_{depth_idx}"](
                        features[depth_idx], features[depth_idx + 1]
                    )
                    dense_x[f"x_{depth_idx}_{depth_idx}"] = output
                else:
                    dense_l_i = depth_idx + layer_idx
                    cat_features = [
                        dense_x[f"x_{idx}_{dense_l_i}"]
                        for idx in range(depth_idx + 1, dense_l_i + 1)
                    ]
                    cat_features = torch.cat(cat_features + [features[dense_l_i + 1]], dim=1)
                    dense_x[f"x_{depth_idx}_{dense_l_i}"] = self.blocks[
                        f"x_{depth_idx}_{dense_l_i}"
                    ](dense_x[f"x_{depth_idx}_{dense_l_i - 1}"], cat_features)
        dense_x[f"x_0_{self.depth}"] = self.blocks[f"x_0_{self.depth}"](
            dense_x[f"x_0_{self.depth - 1}"]
        )
        return dense_x[f"x_0_{self.depth}"]


class AttentionGatedUnetPlusPlus(nn.Module):
    def __init__(self, encoder_name, encoder_weights, in_channels, classes,
                 encoder_depth=5, decoder_channels=(256, 128, 64, 32, 16)):
        super().__init__()
        self.encoder = smp.encoders.get_encoder(
            encoder_name, in_channels=in_channels, depth=encoder_depth, weights=encoder_weights,
        )
        self.decoder = AttentionGatedUnetPlusPlusDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=decoder_channels,
            n_blocks=encoder_depth,
            use_norm="batchnorm",
            center=encoder_name.startswith("vgg"),
        )
        self.segmentation_head = smp.base.SegmentationHead(decoder_channels[-1], classes, kernel_size=3)

    def forward(self, x):
        features = self.encoder(x)
        dec_out = self.decoder(features)
        return self.segmentation_head(dec_out)


class DeepSupervisedUnetPlusPlusDecoder(smp.decoders.unetplusplus.decoder.UnetPlusPlusDecoder):
    def forward(self, features):
        features = features[1:]
        features = features[::-1]

        dense_x = {}
        for layer_idx in range(len(self.in_channels) - 1):
            for depth_idx in range(self.depth - layer_idx):
                if layer_idx == 0:
                    output = self.blocks[f"x_{depth_idx}_{depth_idx}"](
                        features[depth_idx], features[depth_idx + 1]
                    )
                    dense_x[f"x_{depth_idx}_{depth_idx}"] = output
                else:
                    dense_l_i = depth_idx + layer_idx
                    cat_features = [
                        dense_x[f"x_{idx}_{dense_l_i}"]
                        for idx in range(depth_idx + 1, dense_l_i + 1)
                    ]
                    cat_features = torch.cat(
                        cat_features + [features[dense_l_i + 1]], dim=1
                    )
                    dense_x[f"x_{depth_idx}_{dense_l_i}"] = self.blocks[
                        f"x_{depth_idx}_{dense_l_i}"
                    ](dense_x[f"x_{depth_idx}_{dense_l_i - 1}"], cat_features)
        dense_x[f"x_0_{self.depth}"] = self.blocks[f"x_0_{self.depth}"](
            dense_x[f"x_0_{self.depth - 1}"]
        )
        return [dense_x[f"x_0_{j}"] for j in range(1, self.depth + 1)]


class DeepSupervisedUnetPlusPlus(nn.Module):
    def __init__(self, encoder_name, encoder_weights, in_channels, classes,
                 encoder_depth=5, decoder_channels=(256, 128, 64, 32, 16)):
        super().__init__()
        self.encoder = smp.encoders.get_encoder(
            encoder_name, in_channels=in_channels, depth=encoder_depth,
            weights=encoder_weights,
        )
        self.decoder = DeepSupervisedUnetPlusPlusDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=decoder_channels,
            n_blocks=encoder_depth,
            use_norm="batchnorm",
            center=encoder_name.startswith("vgg"),
        )
        head_channels = list(decoder_channels[1:])
        self.heads = nn.ModuleList([
            smp.base.SegmentationHead(ch, classes, kernel_size=3) for ch in head_channels
        ])

    def forward(self, x):
        input_hw = x.shape[-2:]
        features = self.encoder(x)
        branches = self.decoder(features)
        logits_list = []
        for head, feat in zip(self.heads, branches):
            logit = head(feat)
            if logit.shape[-2:] != input_hw:
                logit = F.interpolate(logit, size=input_hw, mode="bilinear", align_corners=False)
            logits_list.append(logit)
        if self.training:
            return logits_list
        return torch.stack(logits_list, dim=0).mean(dim=0)


class GravelRockAuxModel(nn.Module):
    def __init__(self, encoder_name, encoder_weights, in_channels, classes,
                 encoder_depth=5, decoder_channels=(256, 128, 64, 32, 16), aux_weight=1.0):
        super().__init__()
        self.encoder = smp.encoders.get_encoder(
            encoder_name, in_channels=in_channels, depth=encoder_depth,
            weights=encoder_weights,
        )
        self.decoder = smp.decoders.unetplusplus.decoder.UnetPlusPlusDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=decoder_channels,
            n_blocks=encoder_depth,
            use_norm="batchnorm",
            center=encoder_name.startswith("vgg"),
        )
        self.segmentation_head = smp.base.SegmentationHead(decoder_channels[-1], classes, kernel_size=3)
        self.aux_head = smp.base.SegmentationHead(decoder_channels[-1], 1, kernel_size=3)
        self.aux_weight = aux_weight

    def forward(self, x):
        features = self.encoder(x)
        dec_out = self.decoder(features)
        main_logits = self.segmentation_head(dec_out)
        aux_logit = self.aux_head(dec_out).squeeze(1)

        adj = torch.zeros_like(main_logits)
        adj[:, ROCK_IDX]   = self.aux_weight * aux_logit
        adj[:, GRAVEL_IDX] = -self.aux_weight * aux_logit
        fused_logits = main_logits + adj

        if self.training:
            return fused_logits, aux_logit
        return fused_logits


class SingleAttentionUnetPlusPlus(nn.Module):
    def __init__(self, encoder_name, encoder_weights, in_channels, classes,
                 attention_name, encoder_depth=5, decoder_channels=(256, 128, 64, 32, 16)):
        super().__init__()
        self.encoder = smp.encoders.get_encoder(
            encoder_name, in_channels=in_channels, depth=encoder_depth,
            weights=encoder_weights,
        )
        self.decoder = smp.decoders.unetplusplus.decoder.UnetPlusPlusDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=decoder_channels,
            n_blocks=encoder_depth,
            use_norm="batchnorm",
            center=encoder_name.startswith("vgg"),
            attention_type=None,
        )
        self.attention = _DECODER_ATTENTION_REGISTRY[attention_name](decoder_channels[-1])
        self.segmentation_head = smp.base.SegmentationHead(decoder_channels[-1], classes, kernel_size=3)

    def forward(self, x):
        features = self.encoder(x)
        dec_out = self.decoder(features)
        dec_out = self.attention(dec_out)
        return self.segmentation_head(dec_out)


class PostRefineAttentionDecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, attention_name,
                 use_norm="batchnorm", interpolation_mode="nearest"):
        super().__init__()
        self.conv1 = smp.base.modules.Conv2dReLU(in_channels + skip_channels, out_channels, kernel_size=3,
                                                   padding=1, use_norm=use_norm)
        self.conv2 = smp.base.modules.Conv2dReLU(out_channels, out_channels, kernel_size=3,
                                                   padding=1, use_norm=use_norm)
        self.interpolation_mode = interpolation_mode
        self.attention = _DECODER_ATTENTION_REGISTRY[attention_name](out_channels)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2.0, mode=self.interpolation_mode)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return self.attention(x)


class PostRefineUnetPlusPlusDecoder(nn.Module):
    def __init__(self, encoder_channels, decoder_channels, attention_name, n_blocks=5,
                 use_norm="batchnorm", interpolation_mode="nearest", center=False):
        super().__init__()
        if n_blocks != len(decoder_channels):
            raise ValueError(f"Model depth is {n_blocks}, but decoder_channels has {len(decoder_channels)} entries.")

        encoder_channels = encoder_channels[1:][::-1]
        head_channels = encoder_channels[0]
        self.in_channels = [head_channels] + list(decoder_channels[:-1])
        self.skip_channels = list(encoder_channels[1:]) + [0]
        self.out_channels = decoder_channels
        self.center = smp.decoders.unetplusplus.decoder.CenterBlock(
            head_channels, head_channels, use_norm=use_norm) if center else nn.Identity()

        kwargs = dict(attention_name=attention_name, use_norm=use_norm, interpolation_mode=interpolation_mode)
        blocks = {}
        for layer_idx in range(len(self.in_channels) - 1):
            for depth_idx in range(layer_idx + 1):
                if depth_idx == 0:
                    in_ch = self.in_channels[layer_idx]
                    skip_ch = self.skip_channels[layer_idx] * (layer_idx + 1)
                    out_ch = self.out_channels[layer_idx]
                else:
                    out_ch = self.skip_channels[layer_idx]
                    skip_ch = self.skip_channels[layer_idx] * (layer_idx + 1 - depth_idx)
                    in_ch = self.skip_channels[layer_idx - 1]
                blocks[f"x_{depth_idx}_{layer_idx}"] = PostRefineAttentionDecoderBlock(in_ch, skip_ch, out_ch, **kwargs)
        blocks[f"x_0_{len(self.in_channels) - 1}"] = PostRefineAttentionDecoderBlock(
            self.in_channels[-1], 0, self.out_channels[-1], **kwargs)
        self.blocks = nn.ModuleDict(blocks)
        self.depth = len(self.in_channels) - 1

    def forward(self, features):
        features = features[1:][::-1]
        dense_x = {}
        for layer_idx in range(len(self.in_channels) - 1):
            for depth_idx in range(self.depth - layer_idx):
                if layer_idx == 0:
                    output = self.blocks[f"x_{depth_idx}_{depth_idx}"](
                        features[depth_idx], features[depth_idx + 1]
                    )
                    dense_x[f"x_{depth_idx}_{depth_idx}"] = output
                else:
                    dense_l_i = depth_idx + layer_idx
                    cat_features = [
                        dense_x[f"x_{idx}_{dense_l_i}"]
                        for idx in range(depth_idx + 1, dense_l_i + 1)
                    ]
                    cat_features = torch.cat(cat_features + [features[dense_l_i + 1]], dim=1)
                    dense_x[f"x_{depth_idx}_{dense_l_i}"] = self.blocks[
                        f"x_{depth_idx}_{dense_l_i}"
                    ](dense_x[f"x_{depth_idx}_{dense_l_i - 1}"], cat_features)
        dense_x[f"x_0_{self.depth}"] = self.blocks[f"x_0_{self.depth}"](
            dense_x[f"x_0_{self.depth - 1}"]
        )
        return dense_x[f"x_0_{self.depth}"]


class PostRefineUnetPlusPlus(nn.Module):
    def __init__(self, encoder_name, encoder_weights, in_channels, classes, attention_name,
                 encoder_depth=5, decoder_channels=(256, 128, 64, 32, 16)):
        super().__init__()
        self.encoder = smp.encoders.get_encoder(
            encoder_name, in_channels=in_channels, depth=encoder_depth, weights=encoder_weights,
        )
        self.decoder = PostRefineUnetPlusPlusDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=decoder_channels,
            attention_name=attention_name,
            n_blocks=encoder_depth,
            use_norm="batchnorm",
            center=encoder_name.startswith("vgg"),
        )
        self.segmentation_head = smp.base.SegmentationHead(decoder_channels[-1], classes, kernel_size=3)

    def forward(self, x):
        features = self.encoder(x)
        dec_out = self.decoder(features)
        return self.segmentation_head(dec_out)


class EncoderPyramidTextureAttention(nn.Module):
    def __init__(self, encoder_channels):
        super().__init__()
        self.gates = nn.ModuleList([
            LocalTextureAttention(ch) if ch > 0 else nn.Identity()
            for ch in encoder_channels[1:]
        ])

    def forward(self, features):
        out = [features[0]]
        for feat, gate in zip(features[1:], self.gates):
            out.append(gate(feat))
        return out


class EncoderTextureUnetPlusPlus(nn.Module):
    def __init__(self, encoder_name, encoder_weights, in_channels, classes,
                 encoder_depth=5, decoder_channels=(256, 128, 64, 32, 16)):
        super().__init__()
        self.encoder = smp.encoders.get_encoder(
            encoder_name, in_channels=in_channels, depth=encoder_depth, weights=encoder_weights,
        )
        self.pyramid_attention = EncoderPyramidTextureAttention(self.encoder.out_channels)
        self.decoder = smp.decoders.unetplusplus.decoder.UnetPlusPlusDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=decoder_channels,
            n_blocks=encoder_depth,
            use_norm="batchnorm",
            center=encoder_name.startswith("vgg"),
            attention_type=None,
        )
        self.segmentation_head = smp.base.SegmentationHead(decoder_channels[-1], classes, kernel_size=3)

    def forward(self, x):
        features = self.encoder(x)
        features = self.pyramid_attention(features)
        dec_out = self.decoder(features)
        return self.segmentation_head(dec_out)


class SEModule(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, max(in_channels // reduction, 1), 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(in_channels // reduction, 1), in_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class CBAMModule(nn.Module):
    def __init__(self, in_channels, reduction=16, spatial_kernel=7):
        super().__init__()
        hidden = max(in_channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_channels, 1),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=spatial_kernel // 2)

    def forward(self, x):
        ch_att = torch.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))
        x = x * ch_att
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.max(dim=1, keepdim=True)[0]
        sp_att = torch.sigmoid(self.spatial_conv(torch.cat([avg_out, max_out], dim=1)))
        return x * sp_att


class CoordAttModule(nn.Module):
    def __init__(self, in_channels, reduction=32):
        super().__init__()
        mip = max(8, in_channels // reduction)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv1 = nn.Conv2d(in_channels, mip, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.ReLU(inplace=True)
        self.conv_h = nn.Conv2d(mip, in_channels, kernel_size=1)
        self.conv_w = nn.Conv2d(mip, in_channels, kernel_size=1)

    def forward(self, x):
        n, c, h, w = x.shape
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = torch.sigmoid(self.conv_h(x_h))
        a_w = torch.sigmoid(self.conv_w(x_w))
        return x * a_h * a_w


class ECAModule(nn.Module):
    def __init__(self, in_channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log2(max(in_channels, 2)) + b) / gamma))
        k = t if t % 2 else t + 1
        k = max(k, 3)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)

    def forward(self, x):
        y = self.avg_pool(x)
        y = y.squeeze(-1).transpose(-1, -2)
        y = self.conv(y)
        y = y.transpose(-1, -2).unsqueeze(-1)
        return x * torch.sigmoid(y)


class StripPoolingModule(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super().__init__()
        inter = max(in_channels // reduction, 1)
        self.conv1 = nn.Conv2d(in_channels, inter, 1)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv_h = nn.Conv1d(inter, inter, 3, padding=1, bias=False)
        self.conv_w = nn.Conv1d(inter, inter, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(inter)
        self.conv2 = nn.Conv2d(inter, in_channels, 1)

    def forward(self, x):
        y = self.conv1(x)
        y_h = self.pool_h(y).squeeze(-1)
        y_h = self.conv_h(y_h).unsqueeze(-1)
        y_w = self.pool_w(y).squeeze(-2)
        y_w = self.conv_w(y_w).unsqueeze(-2)
        y = F.relu(y_h + y_w)
        y = self.bn(y)
        return x * torch.sigmoid(self.conv2(y))


class PolarizedSelfAttentionModule(nn.Module):
    def __init__(self, in_channels, reduction=2):
        super().__init__()
        inter = max(in_channels // reduction, 1)
        self.inter = inter
        self.conv_q_right = nn.Conv2d(in_channels, 1, 1, bias=False)
        self.conv_v_right = nn.Conv2d(in_channels, inter, 1, bias=False)
        self.conv_up = nn.Conv2d(inter, in_channels, 1, bias=False)
        self.conv_q_left = nn.Conv2d(in_channels, inter, 1, bias=False)
        self.conv_v_left = nn.Conv2d(in_channels, inter, 1, bias=False)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

    def channel_branch(self, x):
        b, c, h, w = x.shape
        input_x = self.conv_v_right(x).view(b, self.inter, h * w)
        context_mask = self.conv_q_right(x).view(b, 1, h * w)
        context_mask = torch.softmax(context_mask, dim=2)
        context = torch.matmul(input_x, context_mask.transpose(1, 2)).unsqueeze(-1)
        context = self.conv_up(context)
        return x * torch.sigmoid(context)

    def spatial_branch(self, x):
        b, c, h, w = x.shape
        g_x = self.conv_q_left(x)
        avg_x = self.avg_pool(g_x).view(b, self.inter, 1).permute(0, 2, 1)
        theta_x = self.conv_v_left(x).view(b, self.inter, h * w)
        context = torch.matmul(avg_x, theta_x)
        context = torch.softmax(context, dim=2).view(b, 1, h, w)
        return x * torch.sigmoid(context)

    def forward(self, x):
        return self.channel_branch(x) + self.spatial_branch(x)


class LocalTextureAttention(nn.Module):
    def __init__(self, in_channels, reduction=8, window=3):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size=window, stride=1, padding=window // 2, count_include_pad=False)
        hidden = max(in_channels // reduction, 1)
        self.gate = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        local_mean = self.pool(x)
        local_var = (self.pool(x * x) - local_mean * local_mean).clamp(min=0)
        return x * self.gate(local_var)


class LocalMomentAttention(nn.Module):
    def __init__(self, in_channels, reduction=8, window=3, eps=1e-6):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size=window, stride=1, padding=window // 2, count_include_pad=False)
        self.eps = eps
        hidden = max(in_channels // reduction, 1)
        self.gate = nn.Sequential(
            nn.Conv2d(in_channels * 2, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        m1 = self.pool(x)
        m2 = self.pool(x * x)
        m3 = self.pool(x * x * x)
        var = (m2 - m1 * m1).clamp(min=0)
        skew = (m3 - 3 * m1 * m2 + 2 * m1.pow(3)) / (var.pow(1.5) + self.eps)
        skew = skew.clamp(min=-10.0, max=10.0)
        signal = torch.cat([var, skew], dim=1)
        return x * self.gate(signal)


class LocalTextureCVAttention(nn.Module):
    def __init__(self, in_channels, reduction=8, window=3, eps=1e-6):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size=window, stride=1, padding=window // 2, count_include_pad=False)
        self.eps = eps
        hidden = max(in_channels // reduction, 1)
        self.gate = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        local_mean = self.pool(x)
        local_var = (self.pool(x * x) - local_mean * local_mean).clamp(min=0)
        cv = (local_var + self.eps).sqrt() / (local_mean.abs() + self.eps)
        cv = cv.clamp(max=20.0)
        return x * self.gate(cv)


_DECODER_ATTENTION_REGISTRY = {
    "se": SEModule,
    "cbam": CBAMModule,
    "ca": CoordAttModule,
    "eca": ECAModule,
    "strippool": StripPoolingModule,
    "psa": PolarizedSelfAttentionModule,
    "texture": LocalTextureAttention,
    "texture5": partial(LocalTextureAttention, window=5),
    "texture7": partial(LocalTextureAttention, window=7),
    "moment": LocalMomentAttention,
    "texture_cv": LocalTextureCVAttention,
}


def _patch_smp_attention():
    import segmentation_models_pytorch.base.modules as _smp_modules
    _OrigSCSE = _smp_modules.SCSEModule

    class PatchedAttention(nn.Module):
        def __init__(self, name, **params):
            super().__init__()
            if name is None:
                self.attention = nn.Identity(**params)
            elif name == "scse":
                self.attention = _OrigSCSE(**params)
            elif name in _DECODER_ATTENTION_REGISTRY:
                self.attention = _DECODER_ATTENTION_REGISTRY[name](**params)
            else:
                raise ValueError(f"Attention {name} is not implemented")

        def forward(self, x):
            return self.attention(x)

    _smp_modules.Attention = PatchedAttention


_patch_smp_attention()


class SimpleHeadModel(nn.Module):
    def __init__(self, encoder_name, in_channels=9, classes=5, encoder_weights="imagenet22k",
                 hidden=128):
        super().__init__()
        self.encoder = smp.encoders.get_encoder(
            encoder_name, in_channels=in_channels, depth=5, weights=encoder_weights,
        )
        feat_ch = self.encoder.out_channels[2]
        self.head = nn.Sequential(
            nn.Conv2d(feat_ch, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, classes, kernel_size=1),
        )

    def forward(self, x):
        feats = self.encoder(x)
        f = feats[2]
        out = self.head(f)
        return F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)


class SSL4EOResNet50Encoder(nn.Module):
    _S12_ALL_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8a", "B9", "B10", "B11", "B12"]
    _OUR_BANDS = ["B4", "B3", "B2", "B8", "B5", "B6", "B7", "B11", "B12"]

    def __init__(self, in_channels=9, pretrained=True, output_stride=None):
        super().__init__()
        self.out_channels = [in_channels, 64, 256, 512, 1024, 2048]
        import timm
        _os_kw = {} if output_stride is None else {"output_stride": int(output_stride)}
        self.model = timm.create_model("resnet50", in_chans=in_channels, features_only=True, pretrained=False, **_os_kw)
        if pretrained:
            from torchgeo.models import resnet50 as tg_resnet50, ResNet50_Weights
            src = tg_resnet50(weights=ResNet50_Weights.SENTINEL2_ALL_MOCO)
            sd = src.state_dict()
            idx = [self._S12_ALL_BANDS.index(b) for b in self._OUR_BANDS]
            pretrained_conv1 = sd["conv1.weight"][:, idx, :, :].clone()
            if in_channels == 9:
                sd["conv1.weight"] = pretrained_conv1
            elif in_channels > 9:
                extra = torch.zeros_like(
                    self.model.state_dict()["conv1.weight"][:, 9:in_channels, :, :]
                )
                sd["conv1.weight"] = torch.cat([pretrained_conv1, extra], dim=1)
            else:
                raise ValueError(f"SSL4EOResNet50Encoder: in_channels={in_channels} < 9 not supported")
            missing, unexpected = self.model.load_state_dict(sd, strict=False)
            assert set(unexpected) <= {"fc.weight", "fc.bias"}, f"unexpected keys: {unexpected}"
            assert not missing, f"missing keys: {missing}"
        if ARM_IG_CFG.get("ibn", "none") != "none":
            import arm_ig
            rep = arm_ig.apply_ibn(self.model, first_norm=ARM_IG_CFG["ibn"])
            arm_ig.print_report("arm I / IBN-a", rep,
                                sum(p.numel() for p in self.model.parameters()))
        if ARM_IG_CFG.get("blurpool", 0):
            import arm_ig
            rep = arm_ig.apply_blurpool(self.model, filt_size=int(ARM_IG_CFG["blurpool"]))
            arm_ig.print_report("arm G / BlurPool", rep,
                                sum(p.numel() for p in self.model.parameters()))

    def forward(self, x):
        feats = self.model(x)
        return [x] + list(feats)


class SatlasResNet152Encoder(nn.Module):
    out_channels = [9, 64, 256, 512, 1024, 2048]
    _SATLAS_BANDS = ["B04", "B03", "B02", "B05", "B06", "B07", "B08", "B11", "B12"]
    _OUR_BANDS = ["B04", "B03", "B02", "B08", "B05", "B06", "B07", "B11", "B12"]

    def __init__(self, in_channels=9, pretrained=True):
        super().__init__()
        import timm
        self.model = timm.create_model("resnet152", in_chans=in_channels, features_only=True, pretrained=False)
        if pretrained:
            from torchgeo.models import resnet152 as tg_resnet152, ResNet152_Weights
            src = tg_resnet152(weights=ResNet152_Weights.SENTINEL2_SI_MS_SATLAS)
            sd = src.state_dict()
            idx = [self._SATLAS_BANDS.index(b) for b in self._OUR_BANDS]
            sd["conv1.weight"] = sd["conv1.weight"][:, idx, :, :].clone()
            missing, unexpected = self.model.load_state_dict(sd, strict=False)
            assert set(unexpected) <= {"fc.weight", "fc.bias"}, f"unexpected keys: {unexpected}"
            assert not missing, f"missing keys: {missing}"

    def forward(self, x):
        feats = self.model(x)
        return [x] + list(feats)


class SatlasUnetPlusPlus(nn.Module):
    def __init__(self, in_channels=9, classes=5, decoder_channels=(256, 128, 64, 32, 16),
                 pretrained=True, attention_type=None):
        super().__init__()
        self.encoder = SatlasResNet152Encoder(in_channels=in_channels, pretrained=pretrained)
        self.decoder = smp.decoders.unetplusplus.decoder.UnetPlusPlusDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=decoder_channels,
            n_blocks=5,
            use_norm="batchnorm",
            attention_type=attention_type,
            center=False,
        )
        self.segmentation_head = smp.base.SegmentationHead(decoder_channels[-1], classes, kernel_size=3)

    def forward(self, x):
        features = self.encoder(x)
        dec_out = self.decoder(features)
        return self.segmentation_head(dec_out)


class SSL4EOUnetPlusPlus(nn.Module):
    def __init__(self, in_channels=9, classes=5, decoder_channels=(256, 128, 64, 32, 16),
                 pretrained=True, attention_type=None):
        super().__init__()
        self.encoder = SSL4EOResNet50Encoder(in_channels=in_channels, pretrained=pretrained)
        self.decoder = smp.decoders.unetplusplus.decoder.UnetPlusPlusDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=decoder_channels,
            n_blocks=5,
            use_norm="batchnorm",
            attention_type=attention_type,
            center=False,
        )
        self.segmentation_head = smp.base.SegmentationHead(decoder_channels[-1], classes, kernel_size=3)

    def forward(self, x):
        features = self.encoder(x)
        dec_out = self.decoder(features)
        return self.segmentation_head(dec_out)


class SSL4EOAnyDecoder(nn.Module):
    _DECODERS = ("unetplusplus", "unet", "fpn", "deeplabv3plus")

    def __init__(self, decoder="unetplusplus", in_channels=9, classes=5,
                 pretrained=True, attention_type=None):
        super().__init__()
        if decoder not in self._DECODERS:
            raise ValueError(f"SSL4EOAnyDecoder: unsupported decoder {decoder} (supported: {self._DECODERS})")
        self.decoder_name = decoder
        _os = 16 if decoder == "deeplabv3plus" else None
        self.encoder = SSL4EOResNet50Encoder(in_channels=in_channels, pretrained=pretrained,
                                             output_stride=_os)
        ec = self.encoder.out_channels
        if decoder in ("unetplusplus", "unet"):
            dch = (256, 128, 64, 32, 16)
            _cls = (smp.decoders.unetplusplus.decoder.UnetPlusPlusDecoder
                    if decoder == "unetplusplus" else smp.decoders.unet.decoder.UnetDecoder)
            _kw = dict(encoder_channels=ec, decoder_channels=dch, n_blocks=5,
                       use_norm="batchnorm", attention_type=attention_type)
            _kw["center" if decoder == "unetplusplus" else "add_center_block"] = False
            self.decoder = _cls(**_kw)
            head_in, ups = dch[-1], 1
        elif decoder == "fpn":
            if attention_type:
                raise ValueError("the FPN decoder does not support attention_type")
            self.decoder = smp.decoders.fpn.decoder.FPNDecoder(
                encoder_channels=ec, encoder_depth=5, pyramid_channels=256,
                segmentation_channels=128, dropout=0.2, merge_policy="add")
            head_in, ups = 128, 4
        else:
            if attention_type:
                raise ValueError("the DeepLabv3+ decoder does not support attention_type")
            self.decoder = smp.decoders.deeplabv3.decoder.DeepLabV3PlusDecoder(
                encoder_channels=ec, encoder_depth=5, out_channels=256,
                atrous_rates=(12, 24, 36), output_stride=16,
                aspp_separable=True, aspp_dropout=0.5)
            head_in, ups = 256, 4
        self.segmentation_head = smp.base.SegmentationHead(
            head_in, classes, kernel_size=3, upsampling=ups)

    def forward(self, x):
        features = self.encoder(x)
        dec_out = self.decoder(features)
        return self.segmentation_head(dec_out)


class SSL4EOUnetPlusPlusMultiHead(nn.Module):
    def __init__(self, in_channels=9, decoder_channels=(256, 128, 64, 32, 16),
                 pretrained=True, attention_type=None, head_mode="2stage"):
        super().__init__()
        assert head_mode in ("2stage", "hier", "full", "dist_route")
        self.head_mode = head_mode
        self.encoder = SSL4EOResNet50Encoder(in_channels=in_channels, pretrained=pretrained)
        self.decoder = smp.decoders.unetplusplus.decoder.UnetPlusPlusDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=decoder_channels,
            n_blocks=5,
            use_norm="batchnorm",
            attention_type=attention_type,
            center=False,
        )
        ch = decoder_channels[-1]
        if head_mode == "2stage":
            self.step1_head = smp.base.SegmentationHead(ch, 1, kernel_size=3)
            self.step2_head = smp.base.SegmentationHead(ch, 4, kernel_size=3)
        elif head_mode in ("hier", "dist_route"):
            self.level0_head = smp.base.SegmentationHead(ch, 1, kernel_size=3)
            self.level1_head = smp.base.SegmentationHead(ch, 1, kernel_size=3)
            self.level2a_head = smp.base.SegmentationHead(ch, 1, kernel_size=3)
            self.level2b_head = smp.base.SegmentationHead(ch, 1, kernel_size=3)
            if head_mode == "dist_route":
                self.film0 = SpatialFiLM(ch)
                self.film2b = SpatialFiLM(ch)
        else:
            self.step1_head = smp.base.SegmentationHead(ch, 1, kernel_size=3)
            self.step2_head = smp.base.SegmentationHead(ch, 4, kernel_size=3)
            self.bg8_head    = smp.base.SegmentationHead(ch, 8, kernel_size=3)

    def forward(self, x, dist=None):
        features = self.encoder(x)
        dec_out = self.decoder(features)
        if self.head_mode == "2stage":
            return self.step1_head(dec_out), self.step2_head(dec_out)
        if self.head_mode == "full":
            return self.step1_head(dec_out), self.step2_head(dec_out), self.bg8_head(dec_out)
        if self.head_mode == "dist_route":
            assert dist is not None, "dist_route needs forward(x, dist)"
            dec0 = self.film0(dec_out, dist)
            dec2b = self.film2b(dec_out, dist)
            return (self.level0_head(dec0), self.level1_head(dec_out),
                    self.level2a_head(dec_out), self.level2b_head(dec2b))
        return (self.level0_head(dec_out), self.level1_head(dec_out),
                self.level2a_head(dec_out), self.level2b_head(dec_out))


HIER_GROUPS = {
    "spectral":  {"A": [1, 2], "B": [3, 4]},
    "grainsize": {"A": [3, 1], "B": [2, 4]},
}


def binary_dice_loss(logit, target01, valid_mask, eps=1e-6):
    prob = torch.sigmoid(logit).squeeze(1)
    prob = prob[valid_mask]
    tgt = target01[valid_mask]
    if prob.numel() == 0:
        return logit.new_tensor(0.0)
    inter = (prob * tgt).sum()
    card = prob.sum() + tgt.sum()
    return 1.0 - (2 * inter + eps) / (card + eps)


def binary_tversky_loss(logit, target01, valid_mask, beta=0.7, eps=1e-6):
    alpha = 1.0 - beta
    prob = torch.sigmoid(logit).squeeze(1)
    prob = prob[valid_mask]
    tgt = target01[valid_mask]
    if prob.numel() == 0:
        return logit.new_tensor(0.0)
    tp = (prob * tgt).sum()
    fp = (prob * (1 - tgt)).sum()
    fn = ((1 - prob) * tgt).sum()
    return 1.0 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)


def binary_bce_loss(logit, target01, valid_mask):
    prob_logit = logit.squeeze(1)[valid_mask]
    tgt = target01[valid_mask]
    if prob_logit.numel() == 0:
        return logit.new_tensor(0.0)
    return F.binary_cross_entropy_with_logits(prob_logit, tgt)


def step1_confusion_counts(step1_logit, target01, valid_mask, thresh=0.5):
    with torch.no_grad():
        pred = (torch.sigmoid(step1_logit).squeeze(1) > thresh)[valid_mask]
        tgt = target01[valid_mask].bool()
        tp = (pred & tgt).sum().item()
        fp = (pred & ~tgt).sum().item()
        fn = (~pred & tgt).sum().item()
    return tp, fp, fn


def _prf(tp, fp, fn):
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return recall, precision, f1


def compute_2stage_loss(step1_logit, step2_logit, labs, step1_loss_fn, material_weight=None):
    valid = labs != IGNORE_INDEX
    material_idx_t = torch.tensor(MATERIAL_CLASS_INDICES, device=labs.device)
    mat_target01 = torch.isin(labs, material_idx_t).float()
    s1_loss = step1_loss_fn(step1_logit, mat_target01, valid)

    mat_mask = valid & torch.isin(labs, material_idx_t)
    if mat_mask.any():
        local = torch.zeros(NUM_CLASSES, dtype=torch.long, device=labs.device)
        for li, gi in enumerate(MATERIAL_CLASS_INDICES):
            local[gi] = li
        sel_logits = step2_logit.permute(0, 2, 3, 1)[mat_mask]
        sel_target = local[labs[mat_mask]]
        s2_loss = F.cross_entropy(sel_logits, sel_target, weight=material_weight)
    else:
        s2_loss = step2_logit.new_tensor(0.0)
    return s1_loss + s2_loss, mat_target01, valid


def predict_2stage(step1_logit, step2_logit, thresh=0.5):
    mat_mask = torch.sigmoid(step1_logit).squeeze(1) > thresh
    mat_cls  = step2_logit.argmax(1)
    material_idx_t = torch.tensor(MATERIAL_CLASS_INDICES, device=step2_logit.device)
    preds = torch.zeros_like(mat_cls)
    preds = torch.where(mat_mask, material_idx_t[mat_cls], preds)
    return preds


def compute_hier_loss(level0_logit, level1_logit, level2a_logit, level2b_logit, labs, groups):
    valid = labs != IGNORE_INDEX
    material_idx_t = torch.tensor(MATERIAL_CLASS_INDICES, device=labs.device)
    mat_target01 = torch.isin(labs, material_idx_t).float()
    l0_loss = binary_dice_loss(level0_logit, mat_target01, valid)

    mat_mask = valid & torch.isin(labs, material_idx_t)
    groupA_idx_t = torch.tensor(groups["A"], device=labs.device)
    groupB_idx_t = torch.tensor(groups["B"], device=labs.device)
    group_target01 = torch.isin(labs, groupB_idx_t).float()
    l1_loss = binary_bce_loss(level1_logit, group_target01, mat_mask)

    groupA_mask = mat_mask & torch.isin(labs, groupA_idx_t)
    groupB_mask = mat_mask & torch.isin(labs, groupB_idx_t)
    pos2a_target = (labs == groups["A"][1]).float()
    pos2b_target = (labs == groups["B"][1]).float()
    l2a_loss = binary_bce_loss(level2a_logit, pos2a_target, groupA_mask)
    l2b_loss = binary_bce_loss(level2b_logit, pos2b_target, groupB_mask)

    loss = l0_loss + l1_loss + l2a_loss + l2b_loss
    return loss, mat_target01, valid


def predict_hier(level0_logit, level1_logit, level2a_logit, level2b_logit, groups, thresh=0.5):
    mat_mask = torch.sigmoid(level0_logit).squeeze(1) > thresh
    is_B = torch.sigmoid(level1_logit).squeeze(1) > thresh
    posA = torch.sigmoid(level2a_logit).squeeze(1) > thresh
    posB = torch.sigmoid(level2b_logit).squeeze(1) > thresh
    clsA = torch.where(posA, torch.full_like(mat_mask, groups["A"][1], dtype=torch.long),
                        torch.full_like(mat_mask, groups["A"][0], dtype=torch.long))
    clsB = torch.where(posB, torch.full_like(mat_mask, groups["B"][1], dtype=torch.long),
                        torch.full_like(mat_mask, groups["B"][0], dtype=torch.long))
    cls = torch.where(is_B, clsB, clsA)
    preds = torch.where(mat_mask, cls, torch.zeros_like(cls))
    return preds


def compute_full_loss(step1_logit, step2_logit, bg8_logit, labs, step1_loss_fn,
                       material_weight=None, bg_weight=None):
    valid = labs != IGNORE_INDEX
    mat_target01 = (labs < 4).float()
    s1_loss = step1_loss_fn(step1_logit, mat_target01, valid)

    mat_mask = valid & (labs < 4)
    if mat_mask.any():
        s2_loss = F.cross_entropy(step2_logit.permute(0, 2, 3, 1)[mat_mask], labs[mat_mask],
                                   weight=material_weight)
    else:
        s2_loss = step2_logit.new_tensor(0.0)

    bg_mask = valid & (labs >= 4)
    if bg_mask.any():
        bg_target = labs[bg_mask] - 4
        s_bg_loss = F.cross_entropy(bg8_logit.permute(0, 2, 3, 1)[bg_mask], bg_target,
                                     weight=bg_weight)
    else:
        s_bg_loss = bg8_logit.new_tensor(0.0)

    return s1_loss + s2_loss + s_bg_loss, mat_target01, valid


def predict_full(step1_logit, step2_logit, bg8_logit, thresh=0.5):
    mat_mask = torch.sigmoid(step1_logit).squeeze(1) > thresh
    mat_cls = step2_logit.argmax(1)
    bg_cls  = bg8_logit.argmax(1) + 4
    return torch.where(mat_mask, mat_cls, bg_cls)


class SpatialFiLM(nn.Module):
    def __init__(self, feat_channels, hidden=16):
        super().__init__()
        self.gamma_mlp = nn.Sequential(
            nn.Conv2d(1, hidden, 1), nn.ReLU(inplace=True), nn.Conv2d(hidden, feat_channels, 1)
        )
        self.beta_mlp = nn.Sequential(
            nn.Conv2d(1, hidden, 1), nn.ReLU(inplace=True), nn.Conv2d(hidden, feat_channels, 1)
        )
        nn.init.zeros_(self.gamma_mlp[-1].weight); nn.init.zeros_(self.gamma_mlp[-1].bias)
        nn.init.zeros_(self.beta_mlp[-1].weight); nn.init.zeros_(self.beta_mlp[-1].bias)

    def forward(self, feat, dist):
        gamma = self.gamma_mlp(dist)
        beta = self.beta_mlp(dist)
        return feat * (1 + gamma) + beta


class SSL4EOUnetPlusPlusDistFiLM(nn.Module):
    def __init__(self, in_channels=9, classes=5, decoder_channels=(256, 128, 64, 32, 16),
                 pretrained=True, attention_type=None):
        super().__init__()
        self.encoder = SSL4EOResNet50Encoder(in_channels=in_channels, pretrained=pretrained)
        self.decoder = smp.decoders.unetplusplus.decoder.UnetPlusPlusDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=decoder_channels, n_blocks=5,
            use_norm="batchnorm", attention_type=attention_type, center=False,
        )
        self.film = SpatialFiLM(decoder_channels[-1])
        self.segmentation_head = smp.base.SegmentationHead(decoder_channels[-1], classes, kernel_size=3)

    def forward(self, x, dist):
        features = self.encoder(x)
        dec_out = self.decoder(features)
        dec_out = self.film(dec_out, dist)
        return self.segmentation_head(dec_out)


def compute_dist_route_loss(level0_logit, level1_logit, level2a_logit, level2b_logit, labs, groups):
    valid = labs != IGNORE_INDEX
    material_idx_t = torch.tensor(MATERIAL_CLASS_INDICES, device=labs.device)
    mat_target01 = torch.isin(labs, material_idx_t).float()

    def node_loss(logit, target01, mask):
        return binary_bce_loss(logit, target01, mask) + binary_dice_loss(logit, target01, mask)

    l0 = node_loss(level0_logit, mat_target01, valid)

    mat_mask = valid & torch.isin(labs, material_idx_t)
    groupA_idx_t = torch.tensor(groups["A"], device=labs.device)
    groupB_idx_t = torch.tensor(groups["B"], device=labs.device)
    group_target01 = torch.isin(labs, groupB_idx_t).float()
    l1 = node_loss(level1_logit, group_target01, mat_mask)

    groupA_mask = mat_mask & torch.isin(labs, groupA_idx_t)
    groupB_mask = mat_mask & torch.isin(labs, groupB_idx_t)
    pos2a_target = (labs == groups["A"][1]).float()
    pos2b_target = (labs == groups["B"][1]).float()
    l2a = node_loss(level2a_logit, pos2a_target, groupA_mask)
    l2b = node_loss(level2b_logit, pos2b_target, groupB_mask)

    return l0 + l1 + l2a + l2b, mat_target01, valid


class DOFAEncoderNative(nn.Module):
    def __init__(self, backbone="large", pretrained=True, img_size=256, patch_size=16):
        super().__init__()
        from torchgeo.models import (
            DOFABase16_Weights, DOFALarge16_Weights,
            dofa_base_patch16_224, dofa_large_patch16_224,
        )
        if backbone == "large":
            weights = DOFALarge16_Weights.DOFA_MAE if pretrained else None
            self.dofa = dofa_large_patch16_224(weights=weights)
            self.embed_dim = 1024
        else:
            weights = DOFABase16_Weights.DOFA_MAE if pretrained else None
            self.dofa = dofa_base_patch16_224(weights=weights)
            self.embed_dim = 768
        self.dofa.head = nn.Identity()
        self.dofa.global_pool = False

        n = len(self.dofa.blocks)
        self.out_indices = [n // 4 - 1, n // 2 - 1, n * 3 // 4 - 1, n - 1]
        from dataset import SENTINEL2_WAVELENGTHS as _CANON_WL
        self.wavelengths = list(_CANON_WL)

        self.hw = img_size // patch_size
        self._resize_pos_embed()

    def _resize_pos_embed(self):
        pos = self.dofa.pos_embed
        cls_pos, patch_pos = pos[:, :1], pos[:, 1:]
        old_hw = int(round(patch_pos.shape[1] ** 0.5))
        D = patch_pos.shape[-1]
        patch_pos = patch_pos.reshape(1, old_hw, old_hw, D).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(self.hw, self.hw), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, self.hw * self.hw, D)
        self.dofa.pos_embed = nn.Parameter(torch.cat([cls_pos, patch_pos], dim=1))

    def forward(self, x):
        B = x.shape[0]
        wl = torch.tensor(self.wavelengths, dtype=torch.float32, device=x.device)
        out = self.dofa.patch_embed(x, wl)
        tokens = out[0] if isinstance(out, tuple) else out
        cls = self.dofa.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.dofa.pos_embed

        features = []
        for i, blk in enumerate(self.dofa.blocks):
            tokens = blk(tokens)
            if i in self.out_indices:
                feat = tokens[:, 1:, :].permute(0, 2, 1).reshape(B, self.embed_dim, self.hw, self.hw)
                features.append(feat)
        return features


class DOFAUPerNetModel(nn.Module):
    def __init__(self, backbone="large", num_classes=5, pretrained=True, fpn_dim=256, img_size=256):
        super().__init__()
        import model as _dofa_model
        self.encoder = DOFAEncoderNative(backbone=backbone, pretrained=pretrained, img_size=img_size)
        self.decoder = _dofa_model.UPerHead(
            in_dim=self.encoder.embed_dim, num_classes=num_classes, fpn_dim=fpn_dim,
        )

    def forward(self, x):
        out_size = x.shape[2:]
        features = self.encoder(x)
        return self.decoder(features, out_size)


def build_model(encoder="xlarge", decoder="deeplabv3plus", spectral_attention=False, decoder_attention=None, gravel_rock_aux=False, single_attention=False, step2_head="none", hier="none", full_combo=False, dist_inject="none", in_channels=9, ova_shared=False):
    if dist_inject == "film":
        assert hier == "none" and step2_head == "none" and not full_combo, \
            "--dist-inject film cannot be combined with other multi-head models"
        model = SSL4EOUnetPlusPlusDistFiLM(in_channels=9, classes=NUM_CLASSES, pretrained=True,
                                            attention_type=decoder_attention)
        n_params  = sum(p.numel() for p in model.parameters()) / 1e6
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        print(f"[Model] ssl4eo_resnet50 + unetplusplus + dist-film | total {n_params:.1f}M | "
              f"trainable {trainable:.1f}M")
        return model
    if full_combo:
        model = SSL4EOUnetPlusPlusMultiHead(in_channels=9, pretrained=True,
                                             attention_type=decoder_attention, head_mode="full")
        n_params  = sum(p.numel() for p in model.parameters()) / 1e6
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        print(f"[Model] ssl4eo_resnet50 + unetplusplus + multihead(full=bg12+2stage-tversky) | "
              f"total {n_params:.1f}M | trainable {trainable:.1f}M")
        return model
    if step2_head != "none" or hier != "none":
        assert not (step2_head != "none" and hier != "none"), "--step2-head and --hier cannot be combined"
        head_mode = "2stage" if step2_head != "none" else ("dist_route" if hier == "dist-route" else "hier")
        _mh_in = 9 if head_mode == "dist_route" else in_channels
        model = SSL4EOUnetPlusPlusMultiHead(in_channels=_mh_in, pretrained=True,
                                             attention_type=decoder_attention, head_mode=head_mode)
        n_params  = sum(p.numel() for p in model.parameters()) / 1e6
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        print(f"[Model] ssl4eo_resnet50 + unetplusplus + multihead({head_mode}, "
              f"step2_head={step2_head}, hier={hier}) | total {n_params:.1f}M | trainable {trainable:.1f}M")
        return model
    if decoder == "unetplusplus_ds":
        model = DeepSupervisedUnetPlusPlus(
            encoder_name=ENCODER_CHOICES[encoder],
            encoder_weights="imagenet22k",
            in_channels=9,
            classes=NUM_CLASSES,
        )
    elif decoder == "unetplusplus_attgate":
        model = AttentionGatedUnetPlusPlus(
            encoder_name=ENCODER_CHOICES[encoder],
            encoder_weights="imagenet22k",
            in_channels=9,
            classes=NUM_CLASSES,
        )
    elif decoder == "unetplusplus_enctexture":
        model = EncoderTextureUnetPlusPlus(
            encoder_name=ENCODER_CHOICES[encoder],
            encoder_weights="imagenet22k",
            in_channels=9,
            classes=NUM_CLASSES,
        )
    elif decoder == "unetplusplus_postrefine":
        assert decoder_attention, "unetplusplus_postrefine needs --decoder-attention"
        model = PostRefineUnetPlusPlus(
            encoder_name=ENCODER_CHOICES[encoder],
            encoder_weights="imagenet22k",
            in_channels=9,
            classes=NUM_CLASSES,
            attention_name=decoder_attention,
        )
    elif decoder == "simplehead":
        model = SimpleHeadModel(
            encoder_name=ENCODER_CHOICES[encoder],
            encoder_weights="imagenet22k",
            in_channels=9,
            classes=NUM_CLASSES,
        )
    elif decoder in ("ssl4eo_upp", "ssl4eo_unet", "ssl4eo_fpn", "ssl4eo_dlv3p"):
        _dec = {"ssl4eo_upp": "unetplusplus", "ssl4eo_unet": "unet",
                "ssl4eo_fpn": "fpn", "ssl4eo_dlv3p": "deeplabv3plus"}[decoder]
        model = SSL4EOAnyDecoder(decoder=_dec, in_channels=in_channels,
                                 classes=NUM_CLASSES, pretrained=True,
                                 attention_type=decoder_attention)
    elif decoder == "ssl4eo_unetplusplus":
        _n_out = 4 if ova_shared else NUM_CLASSES
        model = SSL4EOUnetPlusPlus(in_channels=in_channels, classes=_n_out, pretrained=True,
                                    attention_type=decoder_attention)
    elif decoder == "satlas_unetplusplus":
        model = SatlasUnetPlusPlus(in_channels=9, classes=NUM_CLASSES, pretrained=True,
                                    attention_type=decoder_attention)
    elif decoder == "dofa_upernet":
        backbone = "large" if "large" in encoder else "base"
        model = DOFAUPerNetModel(backbone=backbone, num_classes=NUM_CLASSES, pretrained=True, img_size=IMG_SIZE)
    elif single_attention:
        assert decoder == "unetplusplus" and decoder_attention, "single_attention needs unetplusplus and --decoder-attention"
        model = SingleAttentionUnetPlusPlus(
            encoder_name=ENCODER_CHOICES[encoder],
            encoder_weights="imagenet22k",
            in_channels=9,
            classes=NUM_CLASSES,
            attention_name=decoder_attention,
        )
    elif gravel_rock_aux:
        assert decoder == "unetplusplus", "gravel_rock_aux needs the unetplusplus decoder"
        model = GravelRockAuxModel(
            encoder_name=ENCODER_CHOICES[encoder],
            encoder_weights="imagenet22k",
            in_channels=9,
            classes=NUM_CLASSES,
        )
    else:
        model_cls = DECODER_CHOICES[decoder]
        kwargs = dict(
            encoder_name=ENCODER_CHOICES[encoder],
            encoder_weights="imagenet22k",
            in_channels=9,
            classes=NUM_CLASSES,
            activation=None,
        )
        if decoder_attention:
            kwargs["decoder_attention_type"] = decoder_attention
        model = model_cls(**kwargs)
    if spectral_attention:
        model = ModelWithSpectralAttention(model, num_bands=9)
    n_params  = sum(p.numel() for p in model.parameters()) / 1e6
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    tag = f"{encoder} + {decoder}" + (" + SpectralAttention" if spectral_attention else "") + (f" + {decoder_attention}" if decoder_attention else "") + (" + GravelRockAux" if gravel_rock_aux else "") + (" (single-site)" if single_attention else "")
    print(f"[Model] {tag} | total {n_params:.1f}M | trainable {trainable:.1f}M")
    return model


ENCODER_STAGE_GROUPS = ["stem_0", "stem_1", "stages_0", "stages_1", "stages_2", "stages_3"]


def freeze_encoder_stages(model, n_groups):
    if n_groups <= 0:
        return 0
    frozen_prefixes = tuple(f"encoder.model.{g}" for g in ENCODER_STAGE_GROUPS[:n_groups])
    n_frozen = 0
    for name, p in model.named_parameters():
        if name.startswith(frozen_prefixes):
            p.requires_grad = False
            n_frozen += p.numel()
    print(f"[freeze] {frozen_prefixes} frozen, {n_frozen/1e6:.1f}M parameters")
    return n_frozen


def multiclass_dice_loss(logits, target, ignore_index=IGNORE_INDEX,
                         eps=1e-6, class_mask=None):
    num_classes = logits.shape[1]
    probs  = torch.softmax(logits, dim=1)
    valid  = target != ignore_index
    tgt    = target.clone()
    tgt[~valid] = 0
    onehot = F.one_hot(tgt, num_classes).permute(0, 3, 1, 2).float()
    vm     = valid.unsqueeze(1)
    probs  = probs  * vm
    onehot = onehot * vm
    if class_mask is not None:
        cm = torch.zeros(num_classes, dtype=torch.bool, device=logits.device)
        cm[class_mask] = True
        probs  = probs[:, cm]
        onehot = onehot[:, cm]
    dims  = (0, 2, 3)
    inter = (probs * onehot).sum(dims)
    card  = probs.sum(dims) + onehot.sum(dims)
    dice  = (2 * inter + eps) / (card + eps)
    present = onehot.sum(dims) > 0
    if present.any():
        return 1.0 - dice[present].mean()
    return logits.new_tensor(0.0)


def soft_ce_loss(probs, target_q, valid_mask, eps=1e-6):
    ce = -(target_q * torch.log(probs.clamp_min(eps))).sum(dim=1)
    if valid_mask.sum() == 0:
        return probs.new_tensor(0.0)
    return ce[valid_mask].mean()


def soft_dice_loss_frac(probs, target_q, valid_mask, eps=1e-6):
    vm = valid_mask.unsqueeze(1).float()
    probs_m  = probs * vm
    target_m = target_q * vm
    dims = (0, 2, 3)
    inter = (probs_m * target_m).sum(dims)
    card  = probs_m.sum(dims) + target_m.sum(dims)
    dice  = (2 * inter + eps) / (card + eps)
    present = target_m.sum(dims) > 0
    if present.any():
        return 1.0 - dice[present].mean()
    return probs.new_tensor(0.0)


def unpack_frac_target(labs, eps=1e-6):
    counts = labs[:, :5]
    valid_cell = labs[:, 5]
    valid_mask = valid_cell > 0
    denom = valid_cell.clamp_min(1.0).unsqueeze(1)
    target_q = counts / denom
    target_q = target_q * valid_mask.unsqueeze(1).float()
    return target_q, valid_mask


def compute_frac_loss(logits, labs, label_scheme, eps=1e-6):
    target_q, valid_mask = unpack_frac_target(labs)
    if label_scheme == "frac-direct":
        probs = torch.softmax(logits, dim=1)
    else:
        occ_logit, comp_logit = logits
        m = torch.sigmoid(occ_logit).clamp(eps, 1.0 - eps)
        pi = torch.softmax(comp_logit, dim=1).clamp_min(eps)
        p_bg = 1.0 - m
        p_mat = m * pi
        probs = torch.cat([p_bg, p_mat], dim=1)
    ce = soft_ce_loss(probs, target_q, valid_mask, eps=eps)
    dice = soft_dice_loss_frac(probs, target_q, valid_mask, eps=eps)
    return ce + 0.5 * dice, probs, target_q, valid_mask


OBS_NDVI_T = 0.3
OBS_NDVI_W = 0.1


def obs_target_from_ndvi(ndvi, labs, eps=1e-6):
    o = torch.sigmoid(-(ndvi - OBS_NDVI_T) / OBS_NDVI_W)
    is_mat = (labs >= 1) & (labs <= 4)
    valid = labs != IGNORE_INDEX
    return (o * is_mat.float()), valid


def compute_obs_factor_loss(logits, labs, ndvi, class_weights=None, eps=1e-6):
    occ_logit, comp_logit = logits
    v = torch.sigmoid(occ_logit).clamp(eps, 1.0 - eps)
    s_comp = torch.softmax(comp_logit, dim=1).clamp_min(eps)
    probs = torch.cat([1.0 - v, v * s_comp], dim=1)

    valid = labs != IGNORE_INDEX
    if not valid.any():
        return probs.sum() * 0.0, probs

    logp = torch.log(probs.clamp_min(eps))
    ce_map = F.nll_loss(logp, labs.clamp_min(0), weight=class_weights, reduction="none")
    ce = ce_map[valid].mean()

    onehot = F.one_hot(labs.clamp_min(0), num_classes=probs.shape[1])
    onehot = onehot.permute(0, 3, 1, 2).float()
    dice = soft_dice_loss_frac(probs, onehot, valid, eps=eps)

    v_tgt, _ = obs_target_from_ndvi(ndvi, labs)
    vt = v_tgt[valid]
    vv = v.squeeze(1)[valid]
    pos = vt.sum()
    neg = (1.0 - vt).sum()
    pw = torch.clamp(neg / pos.clamp_min(1.0), max=50.0)
    bce = -(pw * vt * torch.log(vv.clamp_min(eps))
            + (1.0 - vt) * torch.log((1.0 - vv).clamp_min(eps))).mean()
    total = ce + 0.5 * dice + bce
    if ARM_E2_AUX_W > 0:
        mat = valid & (labs >= 1) & (labs <= 4)
        if mat.any():
            aux = F.cross_entropy(comp_logit, (labs - 1).clamp_min(0),
                                  reduction="none")[mat].mean()
            total = total + ARM_E2_AUX_W * aux
    return total, probs


def ova_bce_dice_loss(logits, target, ignore_index=IGNORE_INDEX, pos_weight_cap=50.0, eps=1e-6):
    valid = target != ignore_index
    bce_sum = logits.new_tensor(0.0)
    inter = logits.new_zeros(4)
    card = logits.new_zeros(4)
    for c in range(4):
        pos = (target == (c + 1)) & valid
        neg = valid & ~pos
        n_pos = pos.sum().clamp_min(1).float()
        n_neg = neg.sum().clamp_min(1).float()
        pos_weight = torch.clamp(n_neg / n_pos, max=pos_weight_cap)
        logit_c = logits[:, c][valid]
        target_c = pos[valid].float()
        bce_sum = bce_sum + F.binary_cross_entropy_with_logits(logit_c, target_c, pos_weight=pos_weight)
        prob_c = torch.sigmoid(logits[:, c])
        inter[c] = (prob_c[valid] * pos[valid].float()).sum()
        card[c] = prob_c[valid].sum() + pos[valid].float().sum()
    bce_avg = bce_sum / 4
    dice_per_c = (2 * inter + eps) / (card + eps)
    dice_loss = 1.0 - dice_per_c.mean()
    return bce_avg + dice_loss


def predict_ova(logits, threshold=0.5):
    probs = torch.sigmoid(logits)
    max_prob, max_idx = probs.max(dim=1)
    pred = torch.where(max_prob >= threshold, max_idx + 1, torch.zeros_like(max_idx))
    return pred


def multiclass_tversky_loss(logits, target, ignore_index=IGNORE_INDEX,
                             eps=1e-6, class_mask=None, beta=0.7):
    alpha = 1.0 - beta
    num_classes = logits.shape[1]
    probs  = torch.softmax(logits, dim=1)
    valid  = target != ignore_index
    tgt    = target.clone()
    tgt[~valid] = 0
    onehot = F.one_hot(tgt, num_classes).permute(0, 3, 1, 2).float()
    vm     = valid.unsqueeze(1)
    probs  = probs  * vm
    onehot = onehot * vm
    if class_mask is not None:
        cm = torch.zeros(num_classes, dtype=torch.bool, device=logits.device)
        cm[class_mask] = True
        probs  = probs[:, cm]
        onehot = onehot[:, cm]
    dims  = (0, 2, 3)
    tp = (probs * onehot).sum(dims)
    fp = (probs * (1 - onehot)).sum(dims)
    fn = ((1 - probs) * onehot).sum(dims)
    tversky = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    present = onehot.sum(dims) > 0
    if present.any():
        return 1.0 - tversky[present].mean()
    return logits.new_tensor(0.0)


def material_ce_loss(logits, target, class_indices, weight=None):
    ci   = torch.tensor(class_indices, dtype=torch.long, device=logits.device)
    mask = torch.isin(target, ci)
    if not mask.any():
        return logits.new_tensor(0.0)
    sel_logits = logits.permute(0, 2, 3, 1)[mask][:, ci]
    local = torch.full((NUM_CLASSES,), -1, dtype=torch.long, device=logits.device)
    for li, gi in enumerate(class_indices):
        local[gi] = li
    sel_target = local[target[mask]]
    return F.cross_entropy(sel_logits, sel_target, weight=weight)


GRAVEL_IDX, ROCK_IDX = 2, 4


def gravel_rock_asymmetry_penalty(logits, target):
    mask = target == GRAVEL_IDX
    if not mask.any():
        return logits.new_tensor(0.0)
    probs = torch.softmax(logits, dim=1)
    return probs[:, ROCK_IDX][mask].mean()


MATERIAL_ORDINAL_RANK = {1: 1, 2: 2, 3: 0, 4: 3}


def ordinal_continuum_penalty(logits, target):
    mask = torch.zeros_like(target, dtype=torch.bool)
    for idx in MATERIAL_CLASS_INDICES:
        mask = mask | (target == idx)
    if not mask.any():
        return logits.new_tensor(0.0)

    probs = torch.softmax(logits, dim=1)
    mat_probs = probs[:, MATERIAL_CLASS_INDICES]
    mat_probs = mat_probs / (mat_probs.sum(dim=1, keepdim=True) + 1e-8)
    ranks = torch.tensor([MATERIAL_ORDINAL_RANK[idx] for idx in MATERIAL_CLASS_INDICES],
                          device=logits.device, dtype=logits.dtype)
    expected_rank = (mat_probs * ranks.view(1, -1, 1, 1)).sum(dim=1)

    true_rank = torch.zeros_like(expected_rank)
    for idx, r in MATERIAL_ORDINAL_RANK.items():
        true_rank = torch.where(target == idx, true_rank.new_full((), float(r)), true_rank)

    return ((expected_rank - true_rank) ** 2)[mask].mean()


def compute_loss(logits, labels, criterion, material_weight=None,
                  gravel_rock_penalty_weight=0.0, ordinal_penalty_weight=0.0,
                  plain_loss=False, tversky_multiclass=False, tversky_beta=0.7,
                  cedice_only=False):
    if cedice_only:
        _ce = criterion(logits, labels)
        _dice = multiclass_dice_loss(logits, labels)
        return LOSS_W_CE * _ce + LOSS_W_DICE * _dice
    if plain_loss:
        return criterion(logits, labels)
    ce    = criterion(logits, labels)
    if tversky_multiclass:
        dice  = multiclass_tversky_loss(logits, labels, beta=tversky_beta)
        mdice = multiclass_tversky_loss(logits, labels, class_mask=MATERIAL_CLASS_INDICES, beta=tversky_beta)
    else:
        dice  = multiclass_dice_loss(logits, labels)
        mdice = multiclass_dice_loss(logits, labels, class_mask=MATERIAL_CLASS_INDICES)
    mce   = material_ce_loss(logits, labels, MATERIAL_CLASS_INDICES, weight=material_weight)
    loss  = (LOSS_W_CE * ce + LOSS_W_DICE * dice
             + LOSS_W_MATERIAL_CE * mce + LOSS_W_MATERIAL_DICE * mdice)
    if gravel_rock_penalty_weight > 0:
        loss = loss + gravel_rock_penalty_weight * gravel_rock_asymmetry_penalty(logits, labels)
    if ordinal_penalty_weight > 0:
        loss = loss + ordinal_penalty_weight * ordinal_continuum_penalty(logits, labels)
    return loss


def compute_loss_deep_supervision(logits_list, labels, criterion, material_weight=None,
                                   gravel_rock_penalty_weight=0.0):
    losses = [
        compute_loss(lg, labels, criterion, material_weight, gravel_rock_penalty_weight)
        for lg in logits_list
    ]
    return sum(losses) / len(losses)


def gravel_rock_aux_bce(aux_logit, target):
    mask = (target == GRAVEL_IDX) | (target == ROCK_IDX)
    if not mask.any():
        return aux_logit.new_tensor(0.0)
    binary_target = (target == ROCK_IDX).float()
    return F.binary_cross_entropy_with_logits(aux_logit[mask], binary_target[mask])


def update_iou(pred, target, inters, unions):
    pred   = pred.reshape(-1)
    target = target.reshape(-1)
    mask   = target != IGNORE_INDEX
    pred, target = pred[mask], target[mask]
    for c in range(NUM_CLASSES):
        pi = pred == c
        ti = target == c
        inters[c] += (pi & ti).sum().item()
        unions[c]  += (pi | ti).sum().item()


def compute_metrics(inters, unions, gt_pixels):
    iou = []
    for c in range(NUM_CLASSES):
        iou.append(inters[c] / unions[c] if unions[c] > 0 else float("nan"))
    miou      = float(np.nanmean(iou))
    mat_miou  = float(np.nanmean([iou[i] for i in MATERIAL_CLASS_INDICES]))
    total_gt  = sum(gt_pixels)
    fwiou     = sum(
        (gt_pixels[c] / total_gt) * iou[c]
        for c in range(NUM_CLASSES)
        if unions[c] > 0 and not np.isnan(iou[c])
    ) if total_gt > 0 else 0.0
    mat_gt    = sum(gt_pixels[i] for i in MATERIAL_CLASS_INDICES)
    mat_fwiou = sum(
        (gt_pixels[i] / mat_gt) * iou[i]
        for i in MATERIAL_CLASS_INDICES
        if unions[i] > 0 and not np.isnan(iou[i])
    ) if mat_gt > 0 else 0.0
    return {
        "per_class_iou": iou,
        "mIoU": miou,
        "material_mIoU": mat_miou,
        "FWIoU": fwiou,
        "material_FWIoU": mat_fwiou,
    }


def save_samples(model, device, dataset, indices, out_dir, max_n=16):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmap = ListedColormap(PALETTE / 255.0, N=NUM_CLASSES)
    model.eval()
    with torch.inference_mode():
        for k, idx in enumerate(indices[:max_n]):
            img_t, lab_t = dataset[idx]
            pred   = model(img_t.unsqueeze(0).to(device))
            pred_np = pred.argmax(1)[0].cpu().numpy()
            lab_np  = lab_t.numpy()
            arr, valid = load_tif_multiband(dataset.img_paths[idx])
            rgb = arr[..., :3][..., ::-1].copy()
            vals = rgb[valid]
            if vals.size > 0:
                lo = np.percentile(vals, 2, 0)
                hi = np.maximum(np.percentile(vals, 98, 0), lo + 1e-6)
                rgb = np.clip((rgb - lo) / (hi - lo), 0, 1)
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            axes[0].imshow(rgb);        axes[0].set_title("Input RGB"); axes[0].axis("off")
            axes[1].imshow(lab_np,  cmap=cmap, vmin=0, vmax=NUM_CLASSES-1)
            axes[1].set_title("GT");    axes[1].axis("off")
            axes[2].imshow(pred_np, cmap=cmap, vmin=0, vmax=NUM_CLASSES-1)
            axes[2].set_title("Pred");  axes[2].axis("off")
            fig.tight_layout()
            plt.savefig(out_dir / f"sample_{k:03d}.png", dpi=100)
            plt.close(fig)


def load_keep_tile_ids(csv_path=QC_KEEP_CSV):
    ids = set()
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            tid = row["tile"].replace("_gt_watermasked.tif", "")
            ids.add(tid)
    return ids


def spatial_split(img_paths, train_frac=0.6, val_frac=0.2, buffer_tiles=8):
    coords = []
    for p in img_paths:
        m = re.search(r"tile_r(\d+)_c(\d+)", p.stem)
        coords.append((int(m.group(1)), int(m.group(2))))

    n = len(coords)
    order = sorted(range(n), key=lambda i: (coords[i][0], coords[i][1]))

    n_train   = int(n * train_frac)
    n_val     = int(n * val_frac)
    train_end = n_train
    val_end   = n_train + n_val

    train_idx = [order[p] for p in range(0, train_end - buffer_tiles)]
    val_idx   = [order[p] for p in range(train_end + buffer_tiles, val_end - buffer_tiles)]
    test_idx  = [order[p] for p in range(val_end + buffer_tiles, n)]

    n_dropped = n - len(train_idx) - len(val_idx) - len(test_idx)
    print(f"[spatial_split] train={len(train_idx)} val={len(val_idx)} "
          f"test={len(test_idx)} buffer_dropped={n_dropped}")
    return train_idx, val_idx, test_idx


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-name", type=str, required=True,
                   help="suffix of the output folder (results_deeplabv3plus_aug_<exp-name>)")
    p.add_argument("--split", choices=["random", "spatial"], default="spatial")
    p.add_argument("--tile-filter", choices=["all", "keep"], default="all",
                   help="'keep': use only the 241 tiles in QC keep.csv")
    p.add_argument("--spatial-buffer", type=int, default=8)
    p.add_argument("--freeze-encoder-stages", type=int, default=0,
                   help="number of leading encoder groups to freeze (0-6, see ENCODER_STAGE_GROUPS)")
    p.add_argument("--cutmix-prob", type=float, default=0.3)
    p.add_argument("--grid-distortion-prob", type=float, default=0.3)
    p.add_argument("--gravel-paste-prob", type=float, default=0.0,
                   help="probability of pasting gravel masks into other tiles (0 = off)")
    p.add_argument("--encoder", choices=list(ENCODER_CHOICES.keys()), default="xlarge")
    p.add_argument("--decoder", choices=list(DECODER_CHOICES.keys()), default="deeplabv3plus")
    p.add_argument("--label-smooth-size", type=int, default=0,
                   help="majority filter window for the training labels only (0 = off)")
    p.add_argument("--gravel-weight-boost", type=float, default=1.0,
                   help="extra factor on the gravel weight of material_ce_loss")
    p.add_argument("--rock-weight-cut", type=float, default=1.0,
                   help="extra factor on the rock weight of material_ce_loss")
    p.add_argument("--gravel-rock-penalty-weight", type=float, default=0.0,
                   help="penalty weight on gravel predicted as rock (0 = off)")
    p.add_argument("--ordinal-penalty-weight", type=float, default=0.0,
                   help="weight of an ordinal loss over mud < sand < gravel < rock (0 = off)")
    p.add_argument("--merge-gravel-rock", action="store_true",
                   help="merge rock into gravel in training and evaluation")
    p.add_argument("--spectral-attention", action="store_true",
                   help="add a nine-band SE-style spectral attention module before the encoder")
    p.add_argument("--decoder-attention", choices=["scse", "se", "cbam", "ca", "eca", "strippool", "psa", "texture", "texture5", "texture7", "moment", "texture_cv"], default=None,
                   help="attention in the decoder skip blocks (unetplusplus only)")
    p.add_argument("--single-attention", action="store_true",
                   help="apply the decoder attention only at the final full-resolution output")
    p.add_argument("--seed", type=int, default=0,
                   help="seed of weight initialization, shuffling and augmentation (the split keeps seed 42)")
    p.add_argument("--gravel-rock-aux-weight", type=float, default=0.0,
                   help="loss weight of a gravel-vs-rock auxiliary head (0 = off, unetplusplus only)")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                   help="training batch size (default BATCH_SIZE)")
    p.add_argument("--lr-encoder", type=float, default=LR_ENCODER,
                   help="encoder learning rate (default LR_ENCODER)")
    p.add_argument("--lr-decoder", type=float, default=LR_DECODER,
                   help="decoder learning rate (default LR_DECODER)")
    p.add_argument("--warmup-epochs", type=int, default=0,
                   help="linear warm-up epochs before the cosine schedule (0 = off)")
    p.add_argument("--loss-mode", choices=["full", "plain", "cedice"], default="full",
                   help="'plain': frequency-weighted cross-entropy only")
    p.add_argument("--split-json", type=str, default=None,
                   help="split file (results/splits/*.json); its tiles.train/val/test lists replace "
                        "--split and --spatial-buffer "
                        "(buffer tiles are not used)")
    p.add_argument("--init-checkpoint", type=str, default=None,
                   help="start from the model_state of best_deeplabv3plus_aug.pth in this folder "
                        "instead of the pretrained initialization; "
                        "used with --fixed-epochs")
    p.add_argument("--fixed-epochs", type=int, default=None,
                   help="turn off early stopping, train exactly this many epochs "
                        "and evaluate the last checkpoint (not the best) "
                        "on the test tiles")
    p.add_argument("--train-tiles-json", type=str, default=None,
                   help="restrict the training tiles to the tile ID list "
                        "in this JSON file (k%% subsets); "
                        "validation and test tiles come from --split-json")
    p.add_argument("--gt-dir-train", type=str, default=None,
                   help="label folder of the training loader only (default: the standard labels)")
    p.add_argument("--gt-dir-eval", type=str, default=None,
                   help="label folder of the validation and test loaders only (default: the standard labels)")
    p.add_argument("--label-scheme", choices=["default", "bg6", "bg12", "maskoracle", "frac-direct", "frac-hier", "obs-factor"], default="default",
                   help="label scheme. bg6: background split by distance "
                        "into two classes (6 classes), bg12: all source classes (12 classes), "
                        "maskoracle: background set to IGNORE_INDEX, so that "
                        "only the four substrates are trained and evaluated. "
                        "The substrate indices (sand, gravel, mud, rock) stay 0-3 "
                        "in every scheme. "
                        "frac-direct and frac-hier train on "
                        "per-cell fractions from the NPZ files in --frac-dir "
                        "with soft cross-entropy + 0.5 soft Dice; frac-hier "
                        "uses two heads (occupancy sigmoid and composition softmax); --step2-head is ignored.")
    p.add_argument("--frac-dir", type=str, default=f"{_RC.CACHE_ROOT}/gt_fraction",
                   help="with --label-scheme frac-direct|frac-hier: "
                        "folder of the <tile_id>.npz files (counts, valid).")
    p.add_argument("--step2-head", choices=["none", "dice", "tversky"], default="none",
                   help="two-step detection and classification; loss of step 1 (substrate vs background). "
                        "none keeps the flat output.")
    p.add_argument("--tversky-beta", type=float, default=0.7,
                   help="FN weight (beta) of --step2-head tversky; alpha = 1 - beta")
    p.add_argument("--hier", choices=["none", "spectral", "grainsize", "dist-route"], default="none",
                   help="three-level hierarchy (spectral: {sand,gravel}|{mud,rock}, "
                        "grainsize: {mud,sand}|{gravel,rock}, dist-route: as spectral "
                        "with distance-channel FiLM at level 0 and level 2b; "
                        "needs --dist-channel). Not used with --step2-head")
    p.add_argument("--dist-channel", choices=["none", "mndwi", "gtwater", "random", "permuted", "ndvi"], default="none",
                   help="source of the distance-to-shore channel. mndwi: MNDWI > 0.5 "
                        "threshold, gtwater: water code 254 of the labels, "
                        "random: pixels shuffled within the tile, "
                        "permuted: the distance field of another tile. "
                        ""
                        ""
                        "Needs the precomputed caches "
                        "(RUN_ROOT/dist_{mndwi050,gtwater,random050,permuted}/) and "
                        "the training-tile MU/SD (dist_channel_train_stats.json).")
    p.add_argument("--dist-inject", choices=["none", "cat", "film"], default="none",
                   help="injection of the distance channel. cat: tenth input channel (in_channels=10), "
                        "film: FiLM modulation of the decoder output "
                        "(the input stays at nine channels). --hier dist-route injects "
                        "per node and ignores this option (keep none).")
    p.add_argument("--tversky-multiclass", action="store_true",
                   help="single 12-way softmax; the Dice term of compute_loss "
                        "(dice/mdice) is replaced by "
                        "Tversky (beta = --tversky-beta). "
                        "Not related to --full-combo.")
    p.add_argument("--full-combo", action="store_true",
                   help="bg12 combined with the two-step Tversky model. "
                        "Needs --label-scheme bg12; not used with --step2-head or --hier. "
                        "Heads: step 1 (substrate vs background, Tversky beta = --tversky-beta), step 2 (four substrates) and "
                        "bg8 (eight background subclasses); the final prediction is 12-way "
                        "as in bg12."
                        "")
    p.add_argument("--ova-shared", action="store_true",
                   help="one-vs-all head: the encoder and decoder "
                        "(--encoder/--decoder) are shared and the head has four channels (no background channel, "
                        "independent sigmoids for sand/gravel/mud/rock). Loss: per-channel BCE (pos_weight = "
                        "min(neg/pos, 50)) + soft Dice (1:1). Prediction: background when the largest probability is "
                        "below 0.5, otherwise that substrate. "
                        "The labels stay five-class "
                        "(predict_ova converts four channels to five classes).")
    p.add_argument("--arm-ibn", choices=["none", "ibn", "bnbn"], default="none",
                   help="arm I: 'ibn' = IBN-a (Pan et al. 2018), bn1 of layer1-3 half IN and half BN. "
                        "'bnbn': the same change with the first half "
                        "a re-initialized BN instead of IN "
                        "(control).")
    p.add_argument("--arm-ictrl", action="store_true",
                   help="arm I control: per-tile input standardization instead of the global MU/SD. "
                        "Same architecture.")
    p.add_argument("--arm-e2-aux", type=float, default=0.0,
                   help="arm E-2: weight of the auxiliary loss on s. 0 = arm E, 0.5 = E-2."
                        ""
                        "")
    p.add_argument("--arm-blurpool", type=int, default=0,
                   help="arm G: BlurPool (Zhang 2019) filter size. 0 = off, 4 = default. "
                        "Applied at the stride-2 points (stem max pool, conv2 of the first block of each stage, downsample shortcut). "
                        "No trainable parameters.")
    return p.parse_args()


def _code_fingerprint():
    import hashlib as _h
    import os as _o
    out = {}
    _d = _o.path.dirname(_o.path.abspath(__file__))
    for _f in ("train_unet_aug.py", "dataset.py", "arm_ig.py"):
        _p = _o.path.join(_d, _f)
        try:
            with open(_p, "rb") as _fh:
                out[_f] = _h.sha256(_fh.read()).hexdigest()[:16]
        except OSError:
            out[_f] = "none"
    return out


def main():
    args = parse_args()
    global NUM_CLASSES, MATERIAL_CLASS_INDICES, CLASS_NAMES, BACKGROUND_CLASS_INDEX
    global ARM_E2_AUX_W
    ARM_E2_AUX_W = args.arm_e2_aux
    ARM_IG_CFG["ibn"] = args.arm_ibn
    ARM_IG_CFG["blurpool"] = args.arm_blurpool
    assert not (args.arm_ibn != "none" and args.arm_blurpool), \
        "--arm-ibn and --arm-blurpool cannot be combined"

    assert not (args.label_scheme != "default" and (args.step2_head != "none" or args.hier != "none")), \
        "--label-scheme bg6/bg12 cannot be combined with --step2-head or --hier"
    if args.full_combo:
        assert args.label_scheme == "bg12", "--full-combo needs --label-scheme bg12"
        assert args.step2_head == "none" and args.hier == "none", \
            "--full-combo cannot be combined with --step2-head or --hier"
    if args.label_scheme == "bg6":
        label_loader = partial(load_label_tif_generic, class_map=CLASS_MAP_BG6)
        NUM_CLASSES = len(CLASS_NAMES_BG6)
        MATERIAL_CLASS_INDICES = MATERIAL_CLASS_INDICES_BG6
        CLASS_NAMES = CLASS_NAMES_BG6
        BACKGROUND_CLASS_INDEX = BG_CLASS_INDICES_BG6
    elif args.label_scheme == "bg12":
        label_loader = partial(load_label_tif_generic, class_map=CLASS_MAP_BG12)
        NUM_CLASSES = len(CLASS_NAMES_BG12)
        MATERIAL_CLASS_INDICES = MATERIAL_CLASS_INDICES_BG12
        CLASS_NAMES = CLASS_NAMES_BG12
        BACKGROUND_CLASS_INDEX = BG_CLASS_INDICES_BG12
    elif args.label_scheme == "maskoracle":
        label_loader = partial(load_label_tif_generic, class_map=CLASS_MAP_MASKORACLE)
        NUM_CLASSES = len(CLASS_NAMES_MASKORACLE)
        MATERIAL_CLASS_INDICES = MATERIAL_CLASS_INDICES_MASKORACLE
        CLASS_NAMES = CLASS_NAMES_MASKORACLE
        BACKGROUND_CLASS_INDEX = BG_CLASS_INDICES_MASKORACLE
    elif args.label_scheme in ("frac-direct", "frac-hier"):
        label_loader = load_frac_npz
    else:
        label_loader = None

    assert not (args.dist_channel != "none" and args.dist_inject == "none" and args.hier != "dist-route"), \
        "--dist-channel needs --dist-inject (cat or film) or --hier dist-route"
    assert not (args.hier == "dist-route" and args.dist_channel == "none"), \
        "--hier dist-route needs --dist-channel"
    use_split_extra = (args.dist_inject == "film") or (args.hier == "dist-route")
    use_cat_extra = (args.dist_inject == "cat")
    dist_channel_dir = None
    dist_mu, dist_sd = 0.0, 1.0
    in_channels = 9
    if args.dist_channel != "none":
        _dist_dir_map = {"mndwi": "dist_mndwi050", "gtwater": "dist_gtwater", "random": "dist_random050",
                          "permuted": "dist_permuted",
                          "ndvi": "dist_ndvi"}
        dist_channel_dir = DATA_ROOT / _dist_dir_map[args.dist_channel]
        import json as _json_mod
        with open(DATA_ROOT / "dist_channel_train_stats.json") as _f:
            _stats = _json_mod.load(_f)
        dist_mu, dist_sd = _stats[args.dist_channel]["mu"], _stats[args.dist_channel]["sd"]
        print(f"[dist-channel] source={args.dist_channel} dir={dist_channel_dir} "
              f"MU={dist_mu:.4f} SD={dist_sd:.4f} inject={args.dist_inject} "
              f"split_extra={use_split_extra}")
        if use_cat_extra:
            in_channels = 10

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    OUT_ROOT = DATA_ROOT / f"results_deeplabv3plus_aug_{args.exp_name}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}, "
              f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_path  = OUT_ROOT / "train_log.csv"
    ckpt_best = OUT_ROOT / "best_deeplabv3plus_aug.pth"
    ckpt_last = OUT_ROOT / "last_deeplabv3plus_aug.pth"

    full_ds = CoastSegDatasetAug(IMG_DIR, LAB_DIR, augment=False, img_size=IMG_SIZE,
                                  label_loader=label_loader)

    if args.tile_filter == "keep":
        keep_ids = load_keep_tile_ids()
        keep_pos = [i for i, p in enumerate(full_ds.img_paths)
                    if p.stem.replace("_sat", "") in keep_ids]
        n_before = len(full_ds.img_paths)
        full_ds.img_paths = [full_ds.img_paths[i] for i in keep_pos]
        full_ds.lab_paths = [full_ds.lab_paths[i] for i in keep_pos]
        print(f"[tile-filter=keep] QC keep.csv: {len(keep_ids)} tiles, "
              f"{len(keep_pos)} matched (of {n_before})")

    n_total = len(full_ds)

    if args.split_json:
        import json as _json
        with open(args.split_json) as _f:
            _split_data = _json.load(_f)
        _tid_to_idx = {p.stem.replace("_sat", ""): i for i, p in enumerate(full_ds.img_paths)}
        def _ids_to_idx(tid_list):
            out = []
            for tid in tid_list:
                if tid not in _tid_to_idx:
                    raise SystemExit(f"[split-json] tile_id not found in img_paths: {tid}")
                out.append(_tid_to_idx[tid])
            return out
        train_idx = _ids_to_idx(_split_data["tiles"]["train"])
        val_idx   = _ids_to_idx(_split_data["tiles"]["val"])
        test_idx  = _ids_to_idx(_split_data["tiles"]["test"])
        print(f"[split-json] using {args.split_json}: name={_split_data.get('name')} "
              f"train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} "
              f"({len(_split_data['tiles'].get('buffer', []))} buffer tiles not used)")
        if args.train_tiles_json:
            with open(args.train_tiles_json) as _tf:
                _train_tile_ids = _json.load(_tf)
            train_idx = _ids_to_idx(_train_tile_ids)
            print(f"[train-tiles-json] using {args.train_tiles_json}: training limited to "
                  f"{len(train_idx)} tiles (replaces the split-json train list)")
    elif args.split == "spatial":
        train_idx, val_idx, test_idx = spatial_split(
            full_ds.img_paths, buffer_tiles=args.spatial_buffer
        )
    else:
        n_train = int(n_total * 0.6)
        n_val   = int(n_total * 0.2)
        n_test  = n_total - n_train - n_val
        g = torch.Generator().manual_seed(42)
        train_sub, val_sub, test_sub = random_split(
            full_ds, [n_train, n_val, n_test], generator=g
        )
        train_idx = train_sub.indices
        val_idx   = val_sub.indices
        test_idx  = test_sub.indices

    print(f"Split ({args.split}): total={n_total}, train={len(train_idx)}, "
          f"val={len(val_idx)}, test={len(test_idx)}")

    if args.init_checkpoint:
        print("[init-checkpoint] mean/std taken from the checkpoint ...")
        _ms_ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        mean, std = _ms_ckpt["mean"], _ms_ckpt["std"]
        del _ms_ckpt
    else:
        print("Computing mean/std ...")
        mean, std = compute_mean_std([full_ds.img_paths[i] for i in train_idx])
    print(f"  mean: {[f'{v:.4f}' for v in mean]}")
    print(f"  std:  {[f'{v:.4f}' for v in std]}")

    def make_ds(indices, augment, label_smooth_size=0, lab_dir_override=None):
        ds = CoastSegDatasetAug(IMG_DIR, LAB_DIR, mean=mean, std=std,
                             augment=augment, img_size=IMG_SIZE,
                             cutmix_prob=args.cutmix_prob,
                             grid_distortion_prob=args.grid_distortion_prob,
                             gravel_paste_prob=args.gravel_paste_prob,
                             label_smooth_size=label_smooth_size,
                             merge_gravel_rock=args.merge_gravel_rock,
                             label_loader=label_loader,
                             extra_channel_dir=dist_channel_dir,
                             per_tile_standardize=args.arm_ictrl,
                             extra_channel_mu=dist_mu, extra_channel_sd=dist_sd,
                             split_extra_channel=use_split_extra)
        ds.img_paths = [full_ds.img_paths[i] for i in indices]
        if args.label_scheme in ("frac-direct", "frac-hier"):
            frac_dir = Path(args.frac_dir)
            ds.lab_paths = [frac_dir / f"{p.stem.replace('_sat', '')}.npz" for p in ds.img_paths]
            missing = [p for p in ds.lab_paths if not p.exists()]
            if missing:
                raise SystemExit(f"[frac-dir] missing fraction label file, e.g. {missing[0]}"
                                  f"")
        elif lab_dir_override:
            override_dir = Path(lab_dir_override)
            ds.lab_paths = [override_dir / f"{p.stem.replace('_sat', '')}_gt_watermasked.tif"
                            for p in ds.img_paths]
            missing = [p for p in ds.lab_paths if not p.exists()]
            if missing:
                raise SystemExit(f"[gt-dir override] missing label file, e.g. {missing[0]}")
        else:
            ds.lab_paths = [full_ds.lab_paths[i] for i in indices]
        return ds

    train_ds = make_ds(train_idx, augment=True, label_smooth_size=args.label_smooth_size,
                        lab_dir_override=args.gt_dir_train)
    if args.gravel_paste_prob > 0:
        gravel_tile_indices = [
            j for j, lp in enumerate(train_ds.lab_paths)
            if (load_label_tif(lp) == GRAVEL_IDX).any()
        ]
        train_ds.gravel_tile_indices = gravel_tile_indices
        print(f"[gravel-paste] {len(gravel_tile_indices)} training tiles with gravel "
              f"(of {len(train_ds)}) as the copy-paste source")
    val_ds   = make_ds(val_idx,   augment=False, lab_dir_override=args.gt_dir_eval)
    test_ds  = make_ds(test_idx,  augment=False, lab_dir_override=args.gt_dir_eval)

    if args.label_scheme in ("frac-direct", "frac-hier"):
        train_sampler = None
    else:
        train_sampler = torch.utils.data.WeightedRandomSampler(
            compute_material_weights(train_ds), num_samples=len(train_ds), replacement=True
        )
    _persist = NUM_WORKERS > 0
    train_loader  = DataLoader(train_ds, batch_size=args.batch_size,
                               sampler=train_sampler, shuffle=(train_sampler is None),
                               num_workers=NUM_WORKERS,
                               pin_memory=True, drop_last=True,
                               persistent_workers=_persist)
    try:
        import numpy as _np
        _n_tiles = len(train_ds)
        _steps = _n_tiles // args.batch_size
        _sup = None
        if args.label_scheme in ("frac-direct", "frac-hier"):
            _sup = 0
            for _lp in getattr(train_ds, "lab_paths", []):
                try:
                    _sup += int((_np.load(_lp)["valid"] > 0).sum())
                except Exception:
                    pass
        else:
            _sup = 0
            for _lp in getattr(train_ds, "lab_paths", []):
                try:
                    import rasterio as _rio
                    with _rio.open(_lp) as _s:
                        _a = _s.read(1)
                    _sup += int(((_a >= 1) & (_a <= 11)).sum() + (_a == 254).sum())
                except Exception:
                    pass
        print(f"[audit] label_scheme={args.label_scheme} train_tiles={_n_tiles} "
              f"batch={args.batch_size} steps/epoch={_steps} supervised_px={_sup:,}", flush=True)
    except Exception as _e:
        print(f"[audit] failed (ignored): {_e}", flush=True)
    try:
        _fp = _code_fingerprint()
        print("[audit code] " + " ".join(f"{k}={v}" for k, v in _fp.items())
              + f" | arm_ibn={getattr(args, 'arm_ibn', 'none')}"
              + f" arm_blurpool={getattr(args, 'arm_blurpool', 0)}", flush=True)
        import json as _js
        import sys as _sy
        _rec = {"code_sha256": _fp, "argv": _sy.argv[1:],
                "arm_ibn": getattr(args, "arm_ibn", "none"),
                "arm_blurpool": getattr(args, "arm_blurpool", 0),
                "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                "num_workers": NUM_WORKERS, "seed": args.seed}
        with open(str(OUT_ROOT / "code_fingerprint.json"), "w") as _fh:
            _js.dump(_rec, _fh, ensure_ascii=False, indent=2)
    except Exception as _e:
        print(f"[audit code] failed (ignored): {_e}", flush=True)

    val_loader    = DataLoader(val_ds, batch_size=8, shuffle=False,
                               num_workers=NUM_WORKERS, pin_memory=True,
                               persistent_workers=_persist)
    test_loader   = DataLoader(test_ds, batch_size=8, shuffle=False,
                               num_workers=NUM_WORKERS, pin_memory=True,
                               persistent_workers=_persist)

    if args.label_scheme in ("frac-direct", "frac-hier"):
        print("[class-weights] frac scheme: skipped (soft CE/Dice use no class weights)")
        criterion = None
        material_weight = None
    else:
        print("Computing class weights ...")
        counts = count_class_pixels([full_ds.lab_paths[i] for i in train_idx],
                                     num_classes=NUM_CLASSES, label_loader=label_loader)
        if args.merge_gravel_rock:
            assert args.label_scheme == "default", \
                "--merge-gravel-rock assumes the default five-class indices (2 = gravel, 4 = rock); not checked with bg6/bg12"
            counts[2] += counts[4]
            counts[4] = 0
        print(f"  counts: {counts}")
        beta  = 0.999999
        eff   = 1.0 - np.power(beta, counts.astype(np.float64))
        w     = (1.0 - beta) / np.maximum(eff, 1e-12)
        w[counts == 0] = 0.0
        nz = w[w > 0]
        if len(nz):
            w /= nz.mean()
        w = np.clip(w, 0.2, 5.0)
        for _bg_idx in (BACKGROUND_CLASS_INDEX if isinstance(BACKGROUND_CLASS_INDEX, list)
                        else [BACKGROUND_CLASS_INDEX]):
            w[_bg_idx] *= BG_CE_SCALE
        for i in MATERIAL_CLASS_INDICES:
            w[i] *= MAT_CE_SCALE
        w = np.clip(w, 0.05, 12.0)
        print(f"  class weights: {w.round(3)}")

        class_weights = torch.tensor(w, dtype=torch.float32).to(device)
        mw = w[MATERIAL_CLASS_INDICES].astype(np.float64)
        mw = mw / mw.mean()
        mw[1] *= args.gravel_weight_boost
        mw[3] *= args.rock_weight_cut
        material_weight = torch.tensor(mw, dtype=torch.float32).to(device)
        print(f"  material-only weights (sand/gravel/mud/rock) after the gravel/rock factors: {mw.round(3)}")
        criterion     = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, weight=class_weights)

    bg_weight = None
    if args.full_combo:
        bgw = w[BG_CLASS_INDICES_BG12].astype(np.float64)
        bgw = bgw / bgw.mean()
        bg_weight = torch.tensor(bgw, dtype=torch.float32).to(device)
        print(f"  bg8-only weights (river/road/ttp/soil/building/farmland/forest/water): "
              f"{bgw.round(3)}")

    if args.label_scheme == "obs-factor":
        assert args.dist_channel == "ndvi" and args.dist_inject == "cat", \
            "obs-factor (arm E) needs --dist-channel ndvi --dist-inject cat " \
            "(same input as the arm E control)"
    _step2_head_for_build = "dice" if args.label_scheme in ("frac-hier", "obs-factor") else args.step2_head
    model = build_model(args.encoder, args.decoder, spectral_attention=args.spectral_attention, decoder_attention=args.decoder_attention, gravel_rock_aux=(args.gravel_rock_aux_weight > 0), single_attention=args.single_attention, step2_head=_step2_head_for_build, hier=args.hier, full_combo=args.full_combo, dist_inject=args.dist_inject, in_channels=in_channels, ova_shared=args.ova_shared).to(device)
    if args.init_checkpoint:
        _init_ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(_init_ckpt["model_state"])
        print(f"[init-checkpoint] loaded {args.init_checkpoint} (epoch={_init_ckpt.get('epoch')})")
    freeze_encoder_stages(model, args.freeze_encoder_stages)

    enc_params = [p for n, p in model.named_parameters()
                  if "encoder" in n and p.requires_grad]
    dec_params = [p for n, p in model.named_parameters()
                  if "encoder" not in n and p.requires_grad]
    optimizer  = torch.optim.AdamW([
        {"params": enc_params, "lr": args.lr_encoder},
        {"params": dec_params, "lr": args.lr_decoder},
    ], weight_decay=WEIGHT_DECAY)

    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=LR_SCHEDULE_T_MAX, eta_min=1e-6
    )
    if args.warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, total_iters=args.warmup_epochs
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[args.warmup_epochs]
        )
    else:
        scheduler = cosine

    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow([
                "epoch", "train_loss", "val_loss",
                "mIoU", "material_mIoU", "FWIoU", "material_FWIoU",
                "iou_sand", "iou_gravel", "iou_mud", "iou_rock",
                "lr_encoder", "lr_decoder", "patience_counter", "timestamp",
            ])

    best_mat_fwiou = float("-inf") if args.label_scheme in ("frac-direct", "frac-hier") else -1.0
    if ckpt_best.exists():
        prev = torch.load(ckpt_best, map_location="cpu", weights_only=False)
        best_mat_fwiou = prev.get("metrics", {}).get("material_FWIoU", best_mat_fwiou)
        print(f"[Resume-safety] existing best checkpoint found; "
              f"comparing against material_FWIoU={best_mat_fwiou:.4f} "
              f"(a lower value never overwrites it)")
    patience_cnt   = 0

    for epoch in range(1, (args.fixed_epochs if args.fixed_epochs else NUM_EPOCHS) + 1):
        model.train()
        run_loss, n_samples = 0.0, 0
        for batch in train_loader:
            if use_split_extra:
                imgs, labs, dists = batch
                imgs, labs, dists = imgs.to(device), labs.to(device), dists.to(device)
            else:
                imgs, labs = batch
                imgs, labs = imgs.to(device), labs.to(device)
                dists = None
            optimizer.zero_grad()
            if args.hier == "dist-route" or args.dist_inject == "film":
                logits = model(imgs, dists)
            else:
                logits = model(imgs)
            if args.label_scheme == "obs-factor":
                _ndvi = imgs[:, 9] * dist_sd + dist_mu
                loss, _ = compute_obs_factor_loss(logits, labs, _ndvi, class_weights)
            elif args.ova_shared:
                loss = ova_bce_dice_loss(logits, labs)
            elif args.label_scheme in ("frac-direct", "frac-hier"):
                loss, _, _, _ = compute_frac_loss(logits, labs, args.label_scheme)
            elif args.full_combo:
                step1_logit, step2_logit, bg8_logit = logits
                step1_loss_fn = partial(binary_tversky_loss, beta=args.tversky_beta)
                loss, _, _ = compute_full_loss(step1_logit, step2_logit, bg8_logit, labs,
                                                step1_loss_fn, material_weight=material_weight,
                                                bg_weight=bg_weight)
            elif args.step2_head != "none":
                step1_logit, step2_logit = logits
                step1_loss_fn = (binary_dice_loss if args.step2_head == "dice"
                                   else partial(binary_tversky_loss, beta=args.tversky_beta))
                loss, _, _ = compute_2stage_loss(step1_logit, step2_logit, labs,
                                                  step1_loss_fn, material_weight=material_weight)
            elif args.hier == "dist-route":
                loss, _, _ = compute_dist_route_loss(*logits, labs, HIER_GROUPS["spectral"])
            elif args.hier != "none":
                loss, _, _ = compute_hier_loss(*logits, labs, HIER_GROUPS[args.hier])
            elif isinstance(logits, list):
                loss = compute_loss_deep_supervision(logits, labs, criterion, material_weight=material_weight, gravel_rock_penalty_weight=args.gravel_rock_penalty_weight)
            elif isinstance(logits, tuple):
                main_logits, aux_logit = logits
                loss = compute_loss(main_logits, labs, criterion, material_weight=material_weight, gravel_rock_penalty_weight=args.gravel_rock_penalty_weight, ordinal_penalty_weight=args.ordinal_penalty_weight, plain_loss=(args.loss_mode == "plain"), cedice_only=(args.loss_mode == "cedice"), tversky_multiclass=args.tversky_multiclass, tversky_beta=args.tversky_beta)
                loss = loss + args.gravel_rock_aux_weight * gravel_rock_aux_bce(aux_logit, labs)
            else:
                loss = compute_loss(logits, labs, criterion, material_weight=material_weight, gravel_rock_penalty_weight=args.gravel_rock_penalty_weight, ordinal_penalty_weight=args.ordinal_penalty_weight, plain_loss=(args.loss_mode == "plain"), cedice_only=(args.loss_mode == "cedice"), tversky_multiclass=args.tversky_multiclass, tversky_beta=args.tversky_beta)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            run_loss  += loss.item() * imgs.size(0)
            n_samples += imgs.size(0)

        train_loss = run_loss / max(n_samples, 1)
        scheduler.step()

        model.eval()
        val_loss, n_val = 0.0, 0
        inters = np.zeros(NUM_CLASSES)
        unions = np.zeros(NUM_CLASSES)
        gt_pix = np.zeros(NUM_CLASSES, dtype=np.int64)
        is_frac_scheme = args.label_scheme in ("frac-direct", "frac-hier")
        frac_mat_abs_err_sum, frac_mat_n = 0.0, 0

        with torch.inference_mode():
            for batch in val_loader:
                if use_split_extra:
                    imgs, labs, dists = batch
                    imgs, labs, dists = imgs.to(device), labs.to(device), dists.to(device)
                else:
                    imgs, labs = batch
                    imgs, labs = imgs.to(device), labs.to(device)
                    dists = None
                if args.hier == "dist-route" or args.dist_inject == "film":
                    logits = model(imgs, dists)
                else:
                    logits = model(imgs)
                if args.label_scheme == "obs-factor":
                    _ndvi = imgs[:, 9] * dist_sd + dist_mu
                    loss, _probs = compute_obs_factor_loss(logits, labs, _ndvi, class_weights)
                    preds = _probs.argmax(dim=1)
                elif args.ova_shared:
                    loss = ova_bce_dice_loss(logits, labs)
                    preds = predict_ova(logits)
                elif is_frac_scheme:
                    loss, probs, target_q, valid_mask = compute_frac_loss(logits, labs, args.label_scheme)
                    preds = None
                elif args.full_combo:
                    step1_logit, step2_logit, bg8_logit = logits
                    step1_loss_fn = partial(binary_tversky_loss, beta=args.tversky_beta)
                    loss, _, _ = compute_full_loss(step1_logit, step2_logit, bg8_logit, labs,
                                                    step1_loss_fn, material_weight=material_weight,
                                                    bg_weight=bg_weight)
                    preds = predict_full(step1_logit, step2_logit, bg8_logit)
                elif args.step2_head != "none":
                    step1_logit, step2_logit = logits
                    step1_loss_fn = (binary_dice_loss if args.step2_head == "dice"
                                       else partial(binary_tversky_loss, beta=args.tversky_beta))
                    loss, _, _ = compute_2stage_loss(step1_logit, step2_logit, labs,
                                                      step1_loss_fn, material_weight=material_weight)
                    preds = predict_2stage(step1_logit, step2_logit)
                elif args.hier == "dist-route":
                    loss, _, _ = compute_dist_route_loss(*logits, labs, HIER_GROUPS["spectral"])
                    preds = predict_hier(*logits, HIER_GROUPS["spectral"])
                elif args.hier != "none":
                    loss, _, _ = compute_hier_loss(*logits, labs, HIER_GROUPS[args.hier])
                    preds = predict_hier(*logits, HIER_GROUPS[args.hier])
                else:
                    loss  = compute_loss(logits, labs, criterion, material_weight=material_weight, gravel_rock_penalty_weight=args.gravel_rock_penalty_weight, ordinal_penalty_weight=args.ordinal_penalty_weight, plain_loss=(args.loss_mode == "plain"), cedice_only=(args.loss_mode == "cedice"), tversky_multiclass=args.tversky_multiclass, tversky_beta=args.tversky_beta)
                    preds = logits.argmax(1)
                if not torch.isfinite(loss):
                    continue
                val_loss += loss.item() * imgs.size(0)
                n_val    += imgs.size(0)
                if is_frac_scheme:
                    m_true = 1.0 - target_q[:, 0]
                    mat_mask = valid_mask & (m_true > 0)
                    if mat_mask.sum() > 0:
                        err = (probs[:, 1:5] - target_q[:, 1:5]).abs()
                        frac_mat_abs_err_sum += float(err.permute(1, 0, 2, 3)[:, mat_mask].sum())
                        frac_mat_n += int(mat_mask.sum().item()) * 4
                else:
                    update_iou(preds.cpu().numpy(), labs.cpu().numpy(), inters, unions)
                    for c in range(NUM_CLASSES):
                        gt_pix[c] += (labs.cpu().numpy() == c).sum()

        val_loss /= max(n_val, 1)
        if is_frac_scheme:
            mat_fwiou = -val_loss
            metrics = {"material_FWIoU": mat_fwiou, "material_mIoU": mat_fwiou,
                       "mIoU": mat_fwiou, "FWIoU": mat_fwiou,
                       "per_class_iou": [0.0] * NUM_CLASSES,
                       "frac_mat_mae_proxy": frac_mat_abs_err_sum / max(frac_mat_n, 1)}
            pci = metrics["per_class_iou"]
        else:
            metrics   = compute_metrics(inters, unions, gt_pix)
            mat_fwiou = metrics["material_FWIoU"]
            pci       = metrics["per_class_iou"]
        lr_enc    = optimizer.param_groups[0]["lr"]
        lr_dec    = optimizer.param_groups[1]["lr"]

        if mat_fwiou > best_mat_fwiou + MIN_DELTA:
            best_mat_fwiou = mat_fwiou
            patience_cnt   = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "mean": mean, "std": std,
                "metrics": metrics,
            }, ckpt_best)
            print(f"  best saved (material_FWIoU={mat_fwiou:.4f})")
        else:
            patience_cnt += 1

        if is_frac_scheme:
            print(
                f"[{epoch:4d}/{NUM_EPOCHS}] "
                f"loss {train_loss:.4f}/{val_loss:.4f} | "
                f"frac_mat_mae_proxy {metrics['frac_mat_mae_proxy']:.4f} | "
                f"patience {patience_cnt}/{PATIENCE} "
                f"(summary only)"
            )
        else:
            print(
                f"[{epoch:4d}/{NUM_EPOCHS}] "
                f"loss {train_loss:.4f}/{val_loss:.4f} | "
                f"mIoU {metrics['mIoU']:.4f} | mat_mIoU {metrics['material_mIoU']:.4f} | "
                f"mat_FWIoU {mat_fwiou:.4f} | patience {patience_cnt}/{PATIENCE}"
            )
        mi = MATERIAL_CLASS_INDICES
        if not is_frac_scheme:
            print(f"          sand={pci[mi[0]]:.3f} gravel={pci[mi[1]]:.3f} "
                  f"mud={pci[mi[2]]:.3f} rock={pci[mi[3]]:.3f}")

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, train_loss, val_loss,
                metrics["mIoU"], metrics["material_mIoU"],
                metrics["FWIoU"], mat_fwiou,
                pci[mi[0]], pci[mi[1]], pci[mi[2]], pci[mi[3]],
                lr_enc, lr_dec, patience_cnt,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ])

        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "mean": mean, "std": std,
            "metrics": metrics,
        }, ckpt_last)

        if args.fixed_epochs is None and patience_cnt >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print("\n=== Test evaluation ===")
    if args.fixed_epochs:
        model.load_state_dict(torch.load(ckpt_last, map_location=device, weights_only=False)["model_state"])
        print(f"[fixed-epochs] using the last checkpoint (epoch={args.fixed_epochs}), not the best")
    else:
        ckpt = torch.load(ckpt_best, map_location=device)
        model.load_state_dict(ckpt["model_state"])
    model.eval()

    inters = np.zeros(NUM_CLASSES)
    unions = np.zeros(NUM_CLASSES)
    gt_pix = np.zeros(NUM_CLASSES, dtype=np.int64)
    s1_tp = s1_fp = s1_fn = 0
    is_frac_scheme = args.label_scheme in ("frac-direct", "frac-hier")
    frac_test_loss_sum, frac_test_n = 0.0, 0
    frac_mat_abs_err_sum_t, frac_mat_n_t = 0.0, 0

    with torch.inference_mode():
        for batch in test_loader:
            if use_split_extra:
                imgs, labs, dists = batch
                imgs, labs, dists = imgs.to(device), labs.to(device), dists.to(device)
            else:
                imgs, labs = batch
                imgs, labs = imgs.to(device), labs.to(device)
                dists = None
            if args.hier == "dist-route" or args.dist_inject == "film":
                logits = model(imgs, dists)
            else:
                logits = model(imgs)
            if args.ova_shared:
                preds = predict_ova(logits)
            elif is_frac_scheme:
                loss, probs, target_q, valid_mask = compute_frac_loss(logits, labs, args.label_scheme)
                frac_test_loss_sum += float(loss.item()) * imgs.size(0)
                frac_test_n += imgs.size(0)
                m_true = 1.0 - target_q[:, 0]
                mat_mask = valid_mask & (m_true > 0)
                if mat_mask.sum() > 0:
                    err = (probs[:, 1:5] - target_q[:, 1:5]).abs()
                    frac_mat_abs_err_sum_t += float(err.permute(1, 0, 2, 3)[:, mat_mask].sum())
                    frac_mat_n_t += int(mat_mask.sum().item()) * 4
                continue
            if args.ova_shared:
                pass
            elif args.full_combo:
                step1_logit, step2_logit, bg8_logit = logits
                preds = predict_full(step1_logit, step2_logit, bg8_logit)
                mat_target01 = (labs < 4).float()
                valid = labs != IGNORE_INDEX
                tp, fp, fn = step1_confusion_counts(step1_logit, mat_target01, valid)
                s1_tp += tp; s1_fp += fp; s1_fn += fn
            elif args.step2_head != "none":
                step1_logit, step2_logit = logits
                preds = predict_2stage(step1_logit, step2_logit)
                material_idx_t = torch.tensor(MATERIAL_CLASS_INDICES, device=labs.device)
                mat_target01 = torch.isin(labs, material_idx_t).float()
                valid = labs != IGNORE_INDEX
                tp, fp, fn = step1_confusion_counts(step1_logit, mat_target01, valid)
                s1_tp += tp; s1_fp += fp; s1_fn += fn
            elif args.hier == "dist-route":
                preds = predict_hier(*logits, HIER_GROUPS["spectral"])
                level0_logit = logits[0]
                material_idx_t = torch.tensor(MATERIAL_CLASS_INDICES, device=labs.device)
                mat_target01 = torch.isin(labs, material_idx_t).float()
                valid = labs != IGNORE_INDEX
                tp, fp, fn = step1_confusion_counts(level0_logit, mat_target01, valid)
                s1_tp += tp; s1_fp += fp; s1_fn += fn
            elif args.hier != "none":
                preds = predict_hier(*logits, HIER_GROUPS[args.hier])
                level0_logit = logits[0]
                material_idx_t = torch.tensor(MATERIAL_CLASS_INDICES, device=labs.device)
                mat_target01 = torch.isin(labs, material_idx_t).float()
                valid = labs != IGNORE_INDEX
                tp, fp, fn = step1_confusion_counts(level0_logit, mat_target01, valid)
                s1_tp += tp; s1_fp += fp; s1_fn += fn
            elif args.label_scheme == "obs-factor":
                _occ, _comp = logits
                _v = torch.sigmoid(_occ).clamp(1e-6, 1 - 1e-6)
                _s = torch.softmax(_comp, dim=1).clamp_min(1e-6)
                preds = torch.cat([1.0 - _v, _v * _s], dim=1).argmax(1)
            else:
                preds = logits.argmax(1)
            update_iou(preds.cpu().numpy(), labs.cpu().numpy(), inters, unions)
            for c in range(NUM_CLASSES):
                gt_pix[c] += (labs.cpu().numpy() == c).sum()

    if is_frac_scheme:
        print(f"[TEST] (summary) soft_ce+0.5*dice={frac_test_loss_sum/max(frac_test_n,1):.4f} "
              f"frac_mat_mae_proxy={frac_mat_abs_err_sum_t/max(frac_mat_n_t,1):.4f}")
        print("[TEST] argmax IoU, Brier score, soft CE and occupancy AUC/F1 against the hard labels "
              "need a separate evaluation of this checkpoint.")
        test_m = {"mIoU": 0.0, "material_mIoU": 0.0, "material_FWIoU": 0.0,
                  "per_class_iou": [0.0] * NUM_CLASSES}
    else:
        test_m = compute_metrics(inters, unions, gt_pix)
        print(f"[TEST] mIoU={test_m['mIoU']:.4f} | "
              f"material_mIoU={test_m['material_mIoU']:.4f} | "
              f"material_FWIoU={test_m['material_FWIoU']:.4f}")
        for c, name in enumerate(CLASS_NAMES):
            print(f"  {name}: {test_m['per_class_iou'][c]:.4f}")

    if args.full_combo or args.step2_head != "none" or args.hier != "none":
        s1_recall, s1_precision, s1_f1 = _prf(s1_tp, s1_fp, s1_fn)
        print(f"[TEST] step1_recall={s1_recall:.4f} | "
              f"step1_precision={s1_precision:.4f} | step1_f1={s1_f1:.4f}")
        print("[Model] multi-head model: save_samples skipped (it assumes a five-way "
              "argmax).")
    elif args.ova_shared:
        print("[Model] ova-shared (four channels, no background head): save_samples skipped"
              " (model(x) is not the five-channel output).")
    elif args.label_scheme != "default":
        print(f"[Model] label-scheme={args.label_scheme}: save_samples skipped"
              f" (PALETTE/cmap assume five classes, not {NUM_CLASSES}).")
    elif use_split_extra:
        print("[Model] dist-film (nine channels and a separate dist input): save_samples skipped"
              " (the dataset returns a 3-tuple)."
              "")
    else:
        save_samples(model, device, test_ds, list(range(len(test_ds))),
                     OUT_ROOT / "samples", max_n=24)
    print(f"\nDone. Results saved to {OUT_ROOT}")


if __name__ == "__main__":
    main()
