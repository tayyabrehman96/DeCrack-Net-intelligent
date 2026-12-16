"""SegFormer-B2 for crack area and crack type.

The encoder is MiT-B2 with ImageNet weights. Early stages stay at high
resolution so a thin crack is not pooled away. A light all-MLP decoder
predicts the crack mask. A separate head on the deepest map predicts
alligator, longitudinal, or transverse. The repair decision stays a rule
outside this network.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

import config


class CoordinateAttention(nn.Module):
    """Reweight each row and each column so the mask stays on the crack."""

    def __init__(self, channels: int, reduction: int = 32):
        super().__init__()
        mid = max(8, channels // reduction)
        self.conv = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.GroupNorm(1, mid),
            nn.ReLU(inplace=True),
        )
        self.to_h = nn.Conv2d(mid, channels, kernel_size=1)
        self.to_w = nn.Conv2d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        pooled_h = F.adaptive_avg_pool2d(x, (height, 1))
        pooled_w = F.adaptive_avg_pool2d(x, (1, width)).permute(0, 1, 3, 2)
        joined = self.conv(torch.cat([pooled_h, pooled_w], dim=2))
        gate_h, gate_w = torch.split(joined, [height, width], dim=2)
        gate_w = gate_w.permute(0, 1, 3, 2)
        return x * torch.sigmoid(self.to_h(gate_h)) * torch.sigmoid(self.to_w(gate_w))


class DirectionMix(nn.Module):
    """Local structure plus across, along, and diagonal continuity.

    The block starts as an identity, so a saved SegFormer mask is unchanged
    until these layers learn. The three direction energies are returned for
    the crack-type head.
    """

    def __init__(self, channels: int, kernel: int):
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError("direction kernel must be odd")
        self.norm = nn.GroupNorm(1, channels)
        self.proj_in = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.local = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        pad = kernel // 2
        self.horizontal = nn.Conv2d(
            channels, channels, kernel_size=(1, kernel), padding=(0, pad), groups=channels, bias=False,
        )
        self.vertical = nn.Conv2d(
            channels, channels, kernel_size=(kernel, 1), padding=(pad, 0), groups=channels, bias=False,
        )
        self.diagonal = nn.Conv2d(
            channels, channels, kernel_size=3, padding=2, dilation=2, groups=channels, bias=False,
        )
        self.gate = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self._start_as_identity(kernel)

    def _start_as_identity(self, kernel: int) -> None:
        nn.init.dirac_(self.proj_in.weight)
        for conv in (self.local, self.diagonal):
            nn.init.zeros_(conv.weight)
            center_h, center_w = conv.weight.shape[-2] // 2, conv.weight.shape[-1] // 2
            conv.weight.data[:, 0, center_h, center_w] = 1.0
        nn.init.constant_(self.horizontal.weight, 1.0 / kernel)
        nn.init.constant_(self.vertical.weight, 1.0 / kernel)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        nn.init.zeros_(self.proj_out.weight)

    def forward(self, x: torch.Tensor, return_orientation: bool = False):
        hidden = self.proj_in(self.norm(x))
        local = self.local(hidden)
        across = self.horizontal(hidden)
        along = self.vertical(hidden)
        oblique = self.diagonal(hidden)
        directional = across + along + oblique
        gate = torch.sigmoid(self.gate(local + directional))
        mixed = x + self.proj_out(local + directional * gate)
        if not return_orientation:
            return mixed
        orientation = torch.stack([
            across.abs().mean(dim=(1, 2, 3)),
            along.abs().mean(dim=(1, 2, 3)),
            oblique.abs().mean(dim=(1, 2, 3)),
        ], dim=1)
        return mixed, orientation


class DirectionTypeHead(nn.Module):
    """Image type from the deepest map plus across, along, and diagonal energy."""

    def __init__(self, channels: int, num_classes: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels + 3)
        self.drop = nn.Dropout(0.1)
        self.fc = nn.Linear(channels + 3, num_classes)

    def forward(self, feat: torch.Tensor, orientation: torch.Tensor) -> torch.Tensor:
        pooled = feat.mean(dim=(2, 3))
        return self.fc(self.drop(self.norm(torch.cat([pooled, orientation], dim=1))))


class SegFormerDecodeHead(nn.Module):
    """Project every encoder stage to one resolution and fuse them."""

    def __init__(self, channels: list[int], embed_dim: int):
        super().__init__()
        self.project = nn.ModuleList(
            [nn.Conv2d(c, embed_dim, kernel_size=1) for c in channels]
        )
        self.fuse = nn.Conv2d(embed_dim * len(channels), embed_dim, kernel_size=1, bias=False)
        groups = 32 if embed_dim % 32 == 0 else 8
        self.norm = nn.GroupNorm(groups, embed_dim)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(0.1)
        self.predict = nn.Conv2d(embed_dim, 1, kernel_size=1)

    def forward(self, features: list[torch.Tensor], out_size: tuple[int, int]) -> torch.Tensor:
        target = features[0].shape[-2:]
        projected = []
        for layer, feat in zip(self.project, features):
            x = layer(feat)
            if x.shape[-2:] != target:
                x = F.interpolate(x, size=target, mode="bilinear", align_corners=False)
            projected.append(x)
        fused = self.drop(self.act(self.norm(self.fuse(torch.cat(projected, dim=1)))))
        mask = self.predict(fused)
        return F.interpolate(mask, size=out_size, mode="bilinear", align_corners=False)


class SegFormerCrackModel(nn.Module):
    def __init__(self, num_classes: int = config.NUM_CLASSES, pretrained: bool = True):
        super().__init__()
        try:
            from transformers import SegformerModel
        except ImportError as exc:
            raise RuntimeError("transformers is required for SegFormer-B2") from exc

        backbone = os.environ.get("SEGFORMER_BACKBONE", "nvidia/mit-b2")
        local_cfg = os.environ.get("SEGFORMER_CONFIG")
        if local_cfg:
            from transformers import SegformerConfig
            self.encoder = SegformerModel(SegformerConfig.from_pretrained(local_cfg))
        elif pretrained:
            self.encoder = SegformerModel.from_pretrained(backbone)
        else:
            from transformers import SegformerConfig
            self.encoder = SegformerModel(SegformerConfig.from_pretrained(backbone))
        channels = list(self.encoder.config.hidden_sizes)
        if len(channels) != 4:
            raise RuntimeError(f"{backbone} returned {len(channels)} stages, expected 4")
        embed = 768 if channels[-1] >= 512 else 256
        self.use_coord = bool(getattr(config, "SEGFORMER_CA", False))
        self.coord = nn.ModuleList(
            [CoordinateAttention(c) for c in channels]
        ) if self.use_coord else None
        self.use_direction = bool(getattr(config, "SEGFORMER_DIR", False))
        # Wider maps can look further along a crack. The 16x16 map stays short
        # so the kernel does not swallow the whole pavement.
        direction_kernels = (13, 13, 9, 7)
        self.direction = nn.ModuleList(
            [DirectionMix(c, k) for c, k in zip(channels, direction_kernels)]
        ) if self.use_direction else None
        self.decode = SegFormerDecodeHead(channels, embed)
        if self.use_direction:
            self.cls_head = None
            self.type_head = DirectionTypeHead(channels[-1], num_classes)
        else:
            self.cls_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.LayerNorm(channels[-1]),
                nn.Dropout(0.1),
                nn.Linear(channels[-1], num_classes),
            )
            self.type_head = None
        self.multi_head = None
        if getattr(config, "STEP4_MULTILABEL", False) and self.cls_head is not None:
            self.multi_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.LayerNorm(channels[-1]),
                nn.Dropout(0.1),
                nn.Linear(channels[-1], num_classes),
            )
        self.encoder_lr_scale = 0.1

    def _stages(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs = self.encoder(pixel_values=x, output_hidden_states=True)
        features = list(outputs.hidden_states)
        if len(features) != 4:
            raise RuntimeError(f"Expected 4 SegFormer stages, got {len(features)}")
        if features[0].ndim != 4:
            raise RuntimeError(f"Expected image features, got shape {tuple(features[0].shape)}")
        return features

    def forward(self, x: torch.Tensor) -> dict:
        features = self._stages(x)
        if self.coord is not None:
            features = [layer(feat) for layer, feat in zip(self.coord, features)]
        orientation = None
        if self.direction is not None:
            mixed = []
            for index, (layer, feat) in enumerate(zip(self.direction, features)):
                if index == len(features) - 1:
                    feat, orientation = layer(feat, return_orientation=True)
                else:
                    feat = layer(feat)
                mixed.append(feat)
            features = mixed
        if self.type_head is not None:
            class_logits = self.type_head(features[-1], orientation)
        else:
            class_logits = self.cls_head(features[-1])
        result = {
            "class_logits": class_logits,
            "seg_logits": self.decode(features, out_size=x.shape[-2:]),
        }
        if self.multi_head is not None:
            result["multi_logits"] = self.multi_head(features[-1])
        return result

    def optimizer_param_groups(self, lr: float) -> list[dict]:
        """Smaller step on the pretrained encoder than on the new heads."""
        groups = []
        specs = [
            (self.encoder, lr * self.encoder_lr_scale),
            (self.decode, lr),
        ]
        if self.cls_head is not None:
            specs.append((self.cls_head, lr))
        if self.multi_head is not None:
            specs.append((self.multi_head, lr))
        if self.type_head is not None:
            specs.append((self.type_head, lr))
        if self.coord is not None:
            specs.append((self.coord, lr))
        if self.direction is not None:
            specs.append((self.direction, lr))
        for module, group_lr in specs:
            decay, plain = [], []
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
