"""Crack-direction segmenter.

A ResNet-34 reads the image. Bidirectional scans then walk along rows,
columns, and diagonals so a thin crack stays in one sequence, which is the
2025-2026 state-space idea without a custom CUDA kernel. A light decoder
predicts the crack mask. A separate head predicts alligator, longitudinal,
or transverse.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import config


class SnakeScan(nn.Module):
    """Walk each row and each column in a boustrophedon path."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = max(channels // 2, 1)
        self.row = nn.GRU(channels, hidden, batch_first=True, bidirectional=True)
        self.col = nn.GRU(channels, hidden, batch_first=True, bidirectional=True)
        self.fuse = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)
        groups = 8 if channels % 8 == 0 else 1
        self.norm = nn.GroupNorm(groups, channels)
        self.act = nn.ReLU(inplace=True)

    def _along_rows(self, gru: nn.GRU, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        seq = x.permute(0, 2, 3, 1).contiguous()
        seq = seq.clone()
        seq[:, 1::2] = torch.flip(seq[:, 1::2], dims=[2])
        out, _ = gru(seq.reshape(batch, height * width, channels))
        out = out.reshape(batch, height, width, channels)
        out = out.clone()
        out[:, 1::2] = torch.flip(out[:, 1::2], dims=[2])
        return out.permute(0, 3, 1, 2).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = self._along_rows(self.row, x)
        cols = self._along_rows(self.col, x.transpose(2, 3)).transpose(2, 3)
        return x + self.act(self.norm(self.fuse(torch.cat([rows, cols], dim=1))))


class DiagonalScan(nn.Module):
    """Walk both diagonal families so a slanted crack stays contiguous."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = max(channels // 2, 1)
        self.main = nn.GRU(channels, hidden, batch_first=True, bidirectional=True)
        self.anti = nn.GRU(channels, hidden, batch_first=True, bidirectional=True)
        self.fuse = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)
        groups = 8 if channels % 8 == 0 else 1
        self.norm = nn.GroupNorm(groups, channels)
        self.act = nn.ReLU(inplace=True)

    def _scan(self, gru: nn.GRU, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        packed = []
        lengths = []
        for offset in range(-height + 1, width):
            diag = torch.diagonal(x, offset=offset, dim1=-2, dim2=-1)
            lengths.append(diag.shape[-1])
            packed.append(diag.permute(0, 2, 1))
        longest = max(lengths)
        sequences = x.new_zeros(batch, len(packed), longest, channels)
        for index, diag in enumerate(packed):
            sequences[:, index, : lengths[index]] = diag
        out, _ = gru(sequences.reshape(batch * len(packed), longest, channels))
        out = out.reshape(batch, len(packed), longest, channels)
        canvas = x.new_zeros(batch, channels, height, width)
        for index, offset in enumerate(range(-height + 1, width)):
            if offset >= 0:
                rows = torch.arange(min(height, width - offset), device=x.device)
                cols = rows + offset
            else:
                cols = torch.arange(min(width, height + offset), device=x.device)
                rows = cols - offset
            canvas[:, :, rows, cols] = out[:, index, : lengths[index]].permute(0, 2, 1)
        return canvas

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main = self._scan(self.main, x)
        anti = self._scan(self.anti, torch.flip(x, dims=[3]))
        anti = torch.flip(anti, dims=[3])
        return x + self.act(self.norm(self.fuse(torch.cat([main, anti], dim=1))))


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        groups = 8 if out_ch % 8 == 0 else 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class CrackScanModel(nn.Module):
    def __init__(self, num_classes: int = config.NUM_CLASSES, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet34_Weights, resnet34

        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet34(weights=weights)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.scan_mid = SnakeScan(128)
        self.scan_deep = SnakeScan(512)
        self.scan_diag = DiagonalScan(512)
        self.up3 = UpBlock(512, 256, 256)
        self.up2 = UpBlock(256, 128, 128)
        self.up1 = UpBlock(128, 64, 64)
        self.up0 = UpBlock(64, 64, 32)
        self.mask = nn.Conv2d(32, 1, kernel_size=1)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.LayerNorm(512),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes),
        )
        self.encoder_lr_scale = 0.1

    def forward(self, x: torch.Tensor) -> dict:
        fine = self.relu(self.bn1(self.conv1(x)))
        features = self.layer1(self.maxpool(fine))
        mid = self.scan_mid(self.layer2(features))
        skip3 = self.layer3(mid)
        deep = self.scan_diag(self.scan_deep(self.layer4(skip3)))
        decoded = self.up3(deep, skip3)
        decoded = self.up2(decoded, mid)
        decoded = self.up1(decoded, features)
        decoded = self.up0(decoded, fine)
        mask = self.mask(decoded)
        mask = F.interpolate(mask, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {
            "class_logits": self.cls_head(deep),
            "seg_logits": mask,
        }

    def optimizer_param_groups(self, lr: float) -> list[dict]:
        encoder = [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.layer4]
        heads = [self.scan_mid, self.scan_deep, self.scan_diag, self.up3, self.up2, self.up1, self.up0, self.mask, self.cls_head]
        groups = []
        for modules, group_lr in ((encoder, lr * self.encoder_lr_scale), (heads, lr)):
            decay, plain = [], []
            for module in modules:
                for name, param in module.named_parameters():
                    if not param.requires_grad:
                        continue
                    if param.ndim == 1 or name.endswith("bias"):
                        plain.append(param)
                    else:
                        decay.append(param)
            if decay:
                groups.append({
                    "params": decay,
                    "lr": group_lr,
                    "base_lr": group_lr,
                    "weight_decay": config.WEIGHT_DECAY,
                })
            if plain:
                groups.append({
                    "params": plain,
                    "lr": group_lr,
                    "base_lr": group_lr,
                    "weight_decay": 0.0,
                })
        return groups
