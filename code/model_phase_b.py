"""
CTAG-Seg - Crack-Type Aware Guided Segmentation (Phase B novelty)

Method (vs Ashraf et al. 2024 baseline):
  1. Task-Decoupled Inference (TDI)
       • Classification + detection stay on JMTP checkpoint @ 224px (frozen)
       • Segmentation runs @ 384px on a dedicated enhancer head
  2. Crack-Type FiLM Conditioning (CTFC)
       • Image-level crack semantics modulate seg features (γ, β from class probs)
       • Training: GT class for typed samples; predicted cls for seg-only (CRACK500)
  3. Multi-Scale ASPP + Boundary Refinement (MABR)
       • Atrous spatial pyramid on bottleneck for thin-crack context
       • Lightweight feature adapters on FPN skips (P2/P3)
  4. Composite boundary-aware loss (Dice + Tversky + Focal BCE + edge BCE)

Reference baseline: MultiTaskCrackModel (Phase A JMTP checkpoint).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from model import MultiTaskCrackModel, UNetDecoder


def _gn(ch: int) -> nn.GroupNorm:
    """GroupNorm - stable for batch size 1 (unlike BatchNorm on 1x1 maps)."""
    groups = min(32, ch)
    while groups > 1 and ch % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, ch)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ClassFiLM(nn.Module):
    """Feature-wise Linear Modulation from crack-type semantics."""

    def __init__(self, num_classes: int, channels: int):
        super().__init__()
        self.gamma = nn.Linear(num_classes, channels)
        self.beta = nn.Linear(num_classes, channels)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

    def forward(self, feat: torch.Tensor, class_probs: torch.Tensor) -> torch.Tensor:
        gamma = self.gamma(class_probs).unsqueeze(-1).unsqueeze(-1)
        beta = self.beta(class_probs).unsqueeze(-1).unsqueeze(-1)
        return feat * (1.0 + gamma) + beta


class ASPPModule(nn.Module):
    """Atrous Spatial Pyramid Pooling - multi-scale crack context."""

    def __init__(self, in_ch: int, out_ch: int, rates=(6, 12, 18)):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                _gn(out_ch),
                nn.ReLU(inplace=True),
            )
        ])
        for r in rates:
            self.branches.append(nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=r, dilation=r, bias=False),
                _gn(out_ch),
                nn.ReLU(inplace=True),
            ))
        # No norm after global pool - spatial 1x1 + batch 1 breaks BatchNorm in train mode
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.project = nn.Sequential(
            nn.Conv2d(out_ch * (len(rates) + 2), out_ch, 1, bias=False),
            _gn(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        feats = [b(x) for b in self.branches]
        gp = self.global_pool(x)
        gp = F.interpolate(gp, size=(h, w), mode="bilinear", align_corners=False)
        feats.append(gp)
        return self.project(torch.cat(feats, dim=1))


class CrossTaskGate(nn.Module):
    """Gate seg bottleneck using det-head spatial confidence (cross-task fusion)."""

    def __init__(self, seg_ch: int, det_classes: int):
        super().__init__()
        self.det_proj = nn.Conv2d(det_classes, seg_ch, 1, bias=False)
        self.gate = nn.Sequential(
            nn.Conv2d(seg_ch * 2, seg_ch, 1, bias=False),
            _gn(seg_ch),
            nn.Sigmoid(),
        )

    def forward(self, seg_feat: torch.Tensor, det_logits: torch.Tensor) -> torch.Tensor:
        det_map = F.interpolate(
            self.det_proj(det_logits), size=seg_feat.shape[-2:],
            mode="bilinear", align_corners=False,
        )
        gate = self.gate(torch.cat([seg_feat, det_map], dim=1))
        return seg_feat * gate + seg_feat


class EnhancedSegDecoder(UNetDecoder):
    """Deeper U-Net decoder with extra refinement conv after upsampling."""

    def __init__(self, fpn_ch: int = 256, out_classes: int = 1):
        super().__init__(fpn_ch=fpn_ch, out_classes=out_classes)
        self.refine = nn.Sequential(
            nn.Conv2d(out_classes, 16, 3, padding=1, bias=False),
            _gn(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, out_classes, 1),
        )

    def forward(self, bottleneck, p3_skip, p2_skip, out_size=None):
        x = super().forward(bottleneck, p3_skip, p2_skip, out_size=out_size)
        return self.refine(x)


# ---------------------------------------------------------------------------
# CTAG-Seg unified model
# ---------------------------------------------------------------------------

class CTAGSegModel(nn.Module):
    """
    Phase B model: frozen JMTP base + trainable CTAG seg enhancer.

    forward_tasks(x_224)  -> cls + det outputs (Phase A quality preserved)
    forward_seg(x_hires, class_condition) -> high-res seg logits
    """

    CLS_SIZE = 224

    def __init__(
        self,
        num_classes: int = config.NUM_CLASSES,
        base_checkpoint: str | None = None,
        *,
        use_aspp: bool = True,
        use_film: bool = True,
    ):
        super().__init__()
        self.use_aspp = use_aspp
        self.use_film = use_film
        self.base = MultiTaskCrackModel(num_classes=num_classes, pretrained=False)
        if base_checkpoint:
            self._load_base(base_checkpoint)

        ch = config.FPN_OUT_CHANNELS
        self.bn_adapter = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            _gn(ch),
            nn.ReLU(inplace=True),
        )
        self.p3_adapter = nn.Conv2d(ch, ch, 1, bias=False)
        self.p2_adapter = nn.Conv2d(ch, ch, 1, bias=False)
        self.class_film = ClassFiLM(num_classes, ch)
        rates = getattr(config, "PHASE_B_ASPP_RATES", (6, 12, 18))
        self.aspp = ASPPModule(ch, ch, rates=rates)
        self.cross_gate = CrossTaskGate(ch, num_classes)
        self.seg_decoder = EnhancedSegDecoder(fpn_ch=ch, out_classes=1)

        self._freeze_base()
        if not self.use_film:
            for p in self.class_film.parameters():
                p.requires_grad = False
        if not self.use_aspp:
            for p in self.aspp.parameters():
                p.requires_grad = False

    def _load_base(self, path):
        state = torch.load(path, map_location="cpu")
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        self.base.load_state_dict(state, strict=True)

    def _freeze_base(self):
        for p in self.base.parameters():
            p.requires_grad = False
        self.base.eval()

    def trainable_parameters(self):
        return [p for n, p in self.named_parameters() if p.requires_grad]

    def forward_tasks(self, x: torch.Tensor) -> dict:
        """Classification + detection @ 224px (frozen JMTP)."""
        if x.shape[-1] != self.CLS_SIZE or x.shape[-2] != self.CLS_SIZE:
            x = F.interpolate(x, size=(self.CLS_SIZE, self.CLS_SIZE),
                              mode="bilinear", align_corners=False)
        self.base.eval()
        with torch.no_grad():
            return self.base(x)

    def _class_condition(self, class_logits: torch.Tensor,
                         gt_labels: torch.Tensor | None,
                         seg_only: torch.Tensor | None,
                         use_gt: bool) -> torch.Tensor:
        """Build conditioning vector: GT for typed samples when training."""
        probs = F.softmax(class_logits, dim=1)
        if not use_gt or gt_labels is None:
            return probs
        gt_onehot = F.one_hot(gt_labels, num_classes=probs.size(1)).float()
        if seg_only is not None:
            typed = ~seg_only
            cond = torch.where(typed.unsqueeze(1), gt_onehot, probs)
            return cond
        return gt_onehot

    def forward_seg(self, x: torch.Tensor,
                    gt_labels: torch.Tensor | None = None,
                    seg_only: torch.Tensor | None = None,
                    use_gt_conditioning: bool = True) -> torch.Tensor:
        """
        High-resolution segmentation with CTAG conditioning.
        Class semantics from 224px cls branch; seg features from full-res input.
        """
        out_size = x.shape[-2:]
        x_cls = F.interpolate(x, size=(self.CLS_SIZE, self.CLS_SIZE),
                              mode="bilinear", align_corners=False)

        with torch.no_grad():
            # High-res features for seg; 224px features for cls/det (TDI)
            feats_cls = self.base.extract_features(x_cls)
            class_logits = self.base.cls_branch(feats_cls["attended_full"])
            det_logits, _ = self.base.det_head(feats_cls["p3"])
            if x_cls.shape == x.shape:
                feats = feats_cls
            else:
                feats = self.base.extract_features(x)
                if config.DEVICE.type == "cuda":
                    torch.cuda.empty_cache()

        if gt_labels is not None:
            gt_labels = gt_labels.to(class_logits.device)
        if seg_only is not None:
            seg_only = seg_only.to(class_logits.device)

        class_cond = self._class_condition(
            class_logits, gt_labels, seg_only, use_gt_conditioning
        )

        attended = self.bn_adapter(feats["attended"])
        if self.use_film:
            attended = self.class_film(attended, class_cond)
        if self.use_aspp:
            attended = self.aspp(attended)
        attended = self.cross_gate(attended, det_logits)

        p3 = self.p3_adapter(feats["p3"])
        p2 = self.p2_adapter(feats["p2"])
        return self.seg_decoder(attended, p3, p2, out_size=out_size)

    def forward(self, x: torch.Tensor, mode: str = "seg", **kwargs):
        if mode == "tasks":
            return self.forward_tasks(x)
        return self.forward_seg(x, **kwargs)


class ConsolidatedCrackModel(nn.Module):
    """One network for type, location, and crack area.

    The backbone, classification head, detection head, and CTAG segmentation
    head (FiLM, ASPP, cross-task gate, enhanced decoder) are trained together.
    Nothing is frozen and there is no second training stage.
    """

    def __init__(self, num_classes: int = config.NUM_CLASSES, pretrained: bool = True):
        super().__init__()
        self.base = MultiTaskCrackModel(num_classes=num_classes, pretrained=pretrained)
        for parameter in self.base.seg_decoder.parameters():
            parameter.requires_grad = False

        channels = config.FPN_OUT_CHANNELS
        self.bn_adapter = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            _gn(channels),
            nn.ReLU(inplace=True),
        )
        self.p3_adapter = nn.Conv2d(channels, channels, 1, bias=False)
        self.p2_adapter = nn.Conv2d(channels, channels, 1, bias=False)
        self.class_film = ClassFiLM(num_classes, channels)
        rates = getattr(config, "PHASE_B_ASPP_RATES", (6, 12, 18))
        self.aspp = ASPPModule(channels, channels, rates=rates)
        self.cross_gate = CrossTaskGate(channels, num_classes)
        self.seg_decoder = EnhancedSegDecoder(fpn_ch=channels, out_classes=1)

    def forward(self, x: torch.Tensor) -> dict:
        features = self.base._encode(x)
        det_logits, det_boxes = self.base.det_head(features["p3"])
        class_logits = self.base.cls_branch(features["attended_full"])
        class_probs = F.softmax(class_logits, dim=1)

        attended = self.bn_adapter(features["attended"])
        attended = self.class_film(attended, class_probs)
        attended = self.aspp(attended)
        attended = self.cross_gate(attended, det_logits)
        seg_logits = self.seg_decoder(
            attended,
            self.p3_adapter(features["p3"]),
            self.p2_adapter(features["p2"]),
            out_size=x.shape[-2:],
        )
        return {
            "det_logits": det_logits,
            "det_boxes": det_boxes,
            "class_logits": class_logits,
            "seg_logits": seg_logits,
        }


def count_trainable(model: CTAGSegModel) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = CTAGSegModel().to(device)
    x384 = torch.randn(2, 3, 384, 384, device=device)
    seg = m.forward_seg(x384)
    tasks = m.forward_tasks(x384)
    print(f"Trainable params: {count_trainable(m):,}")
    print(f"Seg logits: {tuple(seg.shape)}")
    print(f"Cls logits: {tuple(tasks['class_logits'].shape)}")
