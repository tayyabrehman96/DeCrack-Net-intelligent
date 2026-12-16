"""
Multi-task pavement crack model - paper reproduction.

Architecture (Ashraf et al. 2024, Section 3):
  Backbone  : ResNet-50 (shared) - feature extraction at 4 scales (C2-C5)
  FPN       : Feature Pyramid Network - multi-scale aggregation (Eq.4-6)
  Attention : Vision Transformer encoder - self-attention on patch tokens (Eq.7-9)
  Detection : RetinaNet-style head on P3 - focal loss (Eq.10)
  Classify  : ResNet-34 residual branch - cross-entropy loss (Eq.11)
  Segment   : U-Net decoder with FPN skip connections - Dice loss (Eq.12)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from config import ATTENTION_SIZE, FPN_OUT_CHANNELS, NUM_CLASSES


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class DoubleConv(nn.Module):
    """Two-layer conv block with BN+ReLU, used in U-Net decoder."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BasicBlock(nn.Module):
    """ResNet-34 building block (two 3x3 convs with residual shortcut)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


# ---------------------------------------------------------------------------
# Feature Pyramid Network (Section 3.2)
# ---------------------------------------------------------------------------

class FPNBlock(nn.Module):
    """Top-down FPN fusing C2-C5 -> P2-P5 (all FPN_OUT_CHANNELS channels)."""

    def __init__(self, in_channels_list, out_channels: int = FPN_OUT_CHANNELS):
        super().__init__()
        self.lateral = nn.ModuleList(
            [nn.Conv2d(in_ch, out_channels, 1) for in_ch in in_channels_list]
        )
        self.output = nn.ModuleList(
            [nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in in_channels_list]
        )

    def forward(self, feats):
        laterals = [lat(f) for lat, f in zip(self.lateral, feats)]
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:], mode="nearest"
            )
        return [conv(f) for conv, f in zip(self.output, laterals)]


# ---------------------------------------------------------------------------
# Transformer attention (Section 3.3)
# ---------------------------------------------------------------------------

class TransformerAttentionBlock(nn.Module):
    """Patch-based ViT encoder for self-attention over FPN features (Eq.7-9)."""

    def __init__(self, embed_dim: int = FPN_OUT_CHANNELS, num_heads: int = 8,
                 depth: int = 2, dropout: float = 0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, batch_first=True,
            dropout=dropout, dim_feedforward=embed_dim * 4,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2).contiguous()   # [B, H*W, C]
        tokens = self.encoder(tokens)
        tokens = self.norm(tokens)
        return tokens.transpose(1, 2).contiguous().reshape(b, c, h, w)


# ---------------------------------------------------------------------------
# Detection head - RetinaNet-style (Section 3.4a)
# ---------------------------------------------------------------------------

class DetectionHead(nn.Module):
    """
    Four-conv tower per RetinaNet design, applied on a single FPN level (P3).
    Outputs per-spatial-location class logits and box regression deltas.
    Bias initialised for focal loss stability (RetinaNet prior π = 0.01).
    """

    def __init__(self, in_ch: int = FPN_OUT_CHANNELS, num_classes: int = NUM_CLASSES,
                 num_convs: int = 4):
        super().__init__()
        cls_layers, box_layers = [], []
        for _ in range(num_convs):
            cls_layers += [nn.Conv2d(in_ch, in_ch, 3, padding=1), nn.ReLU(inplace=True)]
            box_layers += [nn.Conv2d(in_ch, in_ch, 3, padding=1), nn.ReLU(inplace=True)]
        self.cls_tower = nn.Sequential(*cls_layers)
        self.box_tower = nn.Sequential(*box_layers)
        self.cls_logits = nn.Conv2d(in_ch, num_classes, 1)
        self.box_reg = nn.Conv2d(in_ch, 4, 1)

        # Focal loss bias init: prior probability for positive class
        prior_prob = 0.01
        bias_init = -np.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_logits.bias, bias_init)

    def forward(self, feat: torch.Tensor):
        return self.cls_logits(self.cls_tower(feat)), self.box_reg(self.box_tower(feat))


# ---------------------------------------------------------------------------
# ResNet-34 classification branch (Section 3.4b)
# ---------------------------------------------------------------------------

class ResNet34ClassificationBranch(nn.Module):
    """
    ResNet-34 style branch: takes fused FPN features [B, 256, 56, 56] and
    produces image-level class logits via 3 residual stages + GAP.
    Architecture mirrors ResNet-34 blocks-per-stage [3, 4, 6] compressed to [2, 2, 2].
    """

    def __init__(self, in_ch: int = FPN_OUT_CHANNELS, num_classes: int = NUM_CLASSES,
                 dropout: float = 0.3):
        super().__init__()
        self.stage1 = nn.Sequential(
            BasicBlock(in_ch, 256),
            BasicBlock(256, 256),
        )  # spatial: 56x56
        self.stage2 = nn.Sequential(
            BasicBlock(256, 512, stride=2),
            BasicBlock(512, 512),
        )  # spatial: 28x28
        self.stage3 = nn.Sequential(
            BasicBlock(512, 512, stride=2),
            BasicBlock(512, 512),
        )  # spatial: 14x14
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)   # [B, 256, 56, 56]
        x = self.stage2(x)   # [B, 512, 28, 28]
        x = self.stage3(x)   # [B, 512, 14, 14]
        x = self.pool(x)     # [B, 512, 1, 1]
        x = self.dropout(x.flatten(1))
        return self.fc(x)    # [B, num_classes]


# ---------------------------------------------------------------------------
# U-Net decoder with FPN skip connections (Section 3.4c)
# ---------------------------------------------------------------------------

class UNetDecoder(nn.Module):
    """
    U-Net encoder-decoder with skip connections (Eq.12 / Section 3.4c).

    Bottleneck : attended feature  [B, 256, 14x14]
    Skip P3    : FPN P3            [B, 256, 28x28]
    Skip P2    : FPN P2            [B, 256, 56x56]
    Output     :                   [B, 1,  224x224]

    Upsampling path: 14 -> 28 -> 56 -> 112 -> 224
    """

    def __init__(self, fpn_ch: int = FPN_OUT_CHANNELS, out_classes: int = 1):
        super().__init__()
        half = fpn_ch // 2  # 128

        # 14x14 -> 28x28, concat with P3 (256ch)
        self.up1 = nn.ConvTranspose2d(fpn_ch, half, 2, stride=2)    # 256->128
        self.dec1 = DoubleConv(half + fpn_ch, half)                  # 128+256=384 -> 128

        # 28x28 -> 56x56, concat with P2 (256ch)
        self.up2 = nn.ConvTranspose2d(half, half // 2, 2, stride=2)  # 128->64
        self.dec2 = DoubleConv(half // 2 + fpn_ch, half // 2)        # 64+256=320 -> 64

        # 56x56 -> 112x112 (no skip available; plain DoubleConv)
        self.up3 = nn.ConvTranspose2d(half // 2, 32, 2, stride=2)    # 64->32
        self.dec3 = DoubleConv(32, 32)

        # 112x112 -> 224x224
        self.up4 = nn.ConvTranspose2d(32, 16, 2, stride=2)           # 32->16
        self.dec4 = DoubleConv(16, 16)

        self.out_conv = nn.Conv2d(16, out_classes, 1)

    def forward(self, bottleneck: torch.Tensor, p3_skip: torch.Tensor,
                p2_skip: torch.Tensor, out_size=None) -> torch.Tensor:
        # Skip connections are interpolated to match decoder feature map sizes
        # so this works at any input resolution (224, 384, etc.).
        x = self.up1(bottleneck)
        if p3_skip.shape[-2:] != x.shape[-2:]:
            p3_skip = F.interpolate(
                p3_skip, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
        x = torch.cat([x, p3_skip], dim=1)
        x = self.dec1(x)

        x = self.up2(x)
        if p2_skip.shape[-2:] != x.shape[-2:]:
            p2_skip = F.interpolate(
                p2_skip, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
        x = torch.cat([x, p2_skip], dim=1)
        x = self.dec2(x)

        x = self.up3(x)
        x = self.dec3(x)
        x = self.up4(x)
        x = self.dec4(x)
        x = self.out_conv(x)

        if out_size is not None and x.shape[-2:] != out_size:
            x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return x


# ---------------------------------------------------------------------------
# Unified multi-task model (Section 3.4 / Table 3)
# ---------------------------------------------------------------------------

class MultiTaskCrackModel(nn.Module):
    """
    Unified model for crack detection, classification and segmentation (Table 3).

    Step 1 - Feature extraction : ResNet-50 backbone extracts C2-C5.
    Step 2 - FPN               : Top-down aggregation to P2-P5 (all 256ch).
    Step 3 - Feature fusion    : P2 + up(P3) + up(P4) + up(P5) -> fused [256, 56x56].
    Step 4 - Transformer attn  : Run at 14x14 to capture long-range dependencies.
    Step 5 - Detection branch  : RetinaNet-style head on P3, focal loss supervision.
    Step 6 - Classification    : ResNet-34 residual branch on attended_full features.
    Step 7 - Segmentation      : U-Net decoder with P3 and P2 as skip connections.
    Step 8 - Joint optimisation: L = λ1·L_det + λ2·L_cls + λ3·L_seg
    """

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True):
        super().__init__()

        # ── ResNet-50 backbone ──────────────────────────────────────────────
        try:
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            backbone = models.resnet50(weights=weights)
        except AttributeError:
            backbone = models.resnet50(pretrained=pretrained)

        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
        )  # 224 -> 56x56, 64ch
        self.layer1 = backbone.layer1   # C2: 56x56, 256ch
        self.layer2 = backbone.layer2   # C3: 28x28, 512ch
        self.layer3 = backbone.layer3   # C4: 14x14, 1024ch
        self.layer4 = backbone.layer4   # C5:  7x7,  2048ch

        # ── FPN ─────────────────────────────────────────────────────────────
        self.fpn = FPNBlock([256, 512, 1024, 2048], out_channels=FPN_OUT_CHANNELS)

        # ── Transformer attention (at 14x14) ─────────────────────────────
        self.attention = TransformerAttentionBlock(
            embed_dim=FPN_OUT_CHANNELS, num_heads=8, depth=2
        )

        # ── Task heads ───────────────────────────────────────────────────
        self.det_head = DetectionHead(in_ch=FPN_OUT_CHANNELS, num_classes=num_classes)
        self.cls_branch = ResNet34ClassificationBranch(
            in_ch=FPN_OUT_CHANNELS, num_classes=num_classes
        )
        self.seg_decoder = UNetDecoder(fpn_ch=FPN_OUT_CHANNELS, out_classes=1)

    def _encode(self, x: torch.Tensor):
        """Shared backbone -> FPN -> transformer bottleneck (used by forward + Phase B)."""
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        p2, p3, p4, p5 = self.fpn([c2, c3, c4, c5])

        fused = p2
        fused = fused + F.interpolate(p3, size=p2.shape[-2:], mode="nearest")
        fused = fused + F.interpolate(p4, size=p2.shape[-2:], mode="nearest")
        fused = fused + F.interpolate(p5, size=p2.shape[-2:], mode="nearest")

        attn_in = F.adaptive_avg_pool2d(fused, (ATTENTION_SIZE, ATTENTION_SIZE))
        attended = self.attention(attn_in)
        attended_full = F.interpolate(
            attended, size=p2.shape[-2:], mode="bilinear", align_corners=False
        )
        return {
            "p2": p2,
            "p3": p3,
            "p4": p4,
            "p5": p5,
            "attended": attended,
            "attended_full": attended_full,
        }

    def extract_features(self, x: torch.Tensor) -> dict:
        """Return multi-scale FPN + attended features for Phase B seg enhancer."""
        return self._encode(x)

    def forward(self, x: torch.Tensor) -> dict:
        inp_size = x.shape[-2:]
        feats = self._encode(x)
        p2, p3 = feats["p2"], feats["p3"]
        attended = feats["attended"]
        attended_full = feats["attended_full"]

        det_logits, det_boxes = self.det_head(p3)
        class_logits = self.cls_branch(attended_full)
        seg_logits = self.seg_decoder(attended, p3, p2, out_size=inp_size)

        return {
            "det_logits": det_logits,
            "det_boxes": det_boxes,
            "class_logits": class_logits,
            "seg_logits": seg_logits,
        }


class CrackDetectionModel(MultiTaskCrackModel):
    """Compatibility alias for train.py imports."""


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CrackDetectionModel(num_classes=NUM_CLASSES).to(device)
    x = torch.randn(2, 3, 224, 224, device=device)
    out = model(x)
    print(f"Parameters: {count_parameters(model):,}")
    for k, v in out.items():
        print(f"  {k}: {tuple(v.shape)}")
