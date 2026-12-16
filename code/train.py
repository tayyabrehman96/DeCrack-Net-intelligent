"""
Multi-task training - paper reproduction (Ashraf et al. 2024).

Joint loss (Eq.13):
  L = λ1·L_detection + λ2·L_classification + λ3·L_segmentation

  L_detection    = Focal loss on detection head (Eq.10, γ=2.0)
  L_classification = Cross-entropy on ResNet-34 branch (Eq.11)
  L_segmentation   = Dice loss (+ BCE for gradient stability) (Eq.12)

Target metrics (Table 12 - With Transformer):
  Detection    P/R/F1/IoU  : 94.3 / 95.1 / 94.4 / 93.2
  Classification P/R/F1    : 94.8 / 94.2 / 94.5
  Segmentation IoU/Dice    : 92.3 / 94.7
"""

import argparse
import contextlib
import csv
import json
import math
import os
import random
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, precision_score, recall_score,
)
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from tqdm import tqdm

import config
from model import CrackDetectionModel, count_parameters
from data_loader import get_data_loaders, _step4_windows


def _is_main() -> bool:
    return int(os.environ.get("LOCAL_RANK", "0")) == 0


def _setup_distributed() -> tuple[int, int]:
    """One process per GPU. Single-GPU runs leave this unset."""
    if "LOCAL_RANK" not in os.environ:
        return 0, 1
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    config.DEVICE = torch.device(f"cuda:{local}")
    # Rank 0 validates and tests alone. That wait is longer than NCCL's
    # default 10 minutes at 384px, which aborts the idle rank.
    dist.init_process_group(backend="nccl", timeout=timedelta(hours=4))
    return local, dist.get_world_size()


def _raw_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice loss for binary segmentation (Eq.12)."""
    probs = torch.sigmoid(logits).flatten(1)
    targets = targets.flatten(1)
    inter = (probs * targets).sum(dim=1)
    union = probs.sum(dim=1) + targets.sum(dim=1)
    return 1.0 - ((2.0 * inter + eps) / (union + eps)).mean()


def focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor,
                   gamma: float = 2.0, alpha: float = 0.75) -> torch.Tensor:
    """Focal BCE loss for segmentation - focuses on hard-to-segment crack boundary pixels."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    return (alpha * ((1.0 - pt) ** gamma) * bce).mean()


def focal_multiclass_loss(logits: torch.Tensor, targets: torch.Tensor,
                          gamma: float = 2.0) -> torch.Tensor:
    """Multi-class focal loss - proxy supervision for detection head (Eq.10)."""
    ce = F.cross_entropy(logits, targets, reduction="none")
    pt = torch.exp(-ce)
    return (((1.0 - pt) ** gamma) * ce).mean()


def _mean_box(boxes_tensor: torch.Tensor):
    if boxes_tensor.numel() == 0:
        return None
    return boxes_tensor.float().mean(dim=0)


def _centerline_loss(logits: torch.Tensor, masks: torch.Tensor, steps: int = 3) -> torch.Tensor:
    """Punish a crack prediction whose centerline does not cover the true centerline."""
    probs = torch.sigmoid(logits)
    pred_line = _soft_centerline(probs, steps)
    true_line = _soft_centerline(masks, steps)
    precision = (pred_line * masks).sum() / pred_line.sum().clamp_min(1.0)
    recall = (true_line * probs).sum() / true_line.sum().clamp_min(1.0)
    score = (2.0 * precision * recall) / (precision + recall).clamp_min(1e-6)
    return 1.0 - score


def _soft_centerline(image: torch.Tensor, steps: int) -> torch.Tensor:
    line = torch.zeros_like(image)
    current = image
    for _ in range(steps):
        eroded = -F.max_pool2d(-current, kernel_size=3, stride=1, padding=1)
        opened = F.max_pool2d(eroded, kernel_size=3, stride=1, padding=1)
        delta = F.relu(current - opened)
        line = line + F.relu(delta - line * delta)
        current = eroded
    return line


def _seg_image_counts(probs, masks, threshold: float):
    """Per-image intersection, union, and pixel sums. No proxy images included."""
    seg_bin = (probs > threshold).float()
    inter = (seg_bin * masks).sum(dim=(1, 2, 3))
    union = ((seg_bin + masks) > 0).float().sum(dim=(1, 2, 3))
    pred_sum = seg_bin.sum(dim=(1, 2, 3))
    true_sum = masks.sum(dim=(1, 2, 3))
    return (
        inter.detach().cpu(),
        union.detach().cpu(),
        pred_sum.detach().cpu(),
        true_sum.detach().cpu(),
    )


def _seg_from_counts(inter, union, pred_sum, true_sum) -> dict:
    """Per-image mean over the whole set, plus one pooled score."""
    if inter is None or inter.numel() == 0:
        zeros = {"iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0, "n": 0}
        return {"per_image": zeros, "pooled": dict(zeros)}
    per_iou = inter / union.clamp_min(1.0)
    per_dice = (2.0 * inter) / (pred_sum + true_sum).clamp_min(1e-6)
    per_precision = inter / pred_sum.clamp_min(1e-6)
    per_recall = inter / true_sum.clamp_min(1e-6)
    per_image = {
        "iou": per_iou.mean().item(),
        "dice": per_dice.mean().item(),
        "precision": per_precision.mean().item(),
        "recall": per_recall.mean().item(),
        "n": int(inter.shape[0]),
    }
    pooled = {
        "iou": (inter.sum() / union.sum().clamp_min(1.0)).item(),
        "dice": (2.0 * inter.sum() / (pred_sum.sum() + true_sum.sum()).clamp_min(1e-6)).item(),
        "precision": (inter.sum() / pred_sum.sum().clamp_min(1e-6)).item(),
        "recall": (inter.sum() / true_sum.sum().clamp_min(1e-6)).item(),
        "n": int(inter.shape[0]),
    }
    return {"per_image": per_image, "pooled": pooled}


def _seg_batch_metrics(probs, masks, threshold: float):
    """Per-image mean on the images in this tensor. Callers pass real masks only."""
    inter, union, pred_sum, true_sum = _seg_image_counts(probs, masks, threshold)
    return _seg_from_counts(inter, union, pred_sum, true_sum)["per_image"]


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    def __init__(self, model, train_loader, val_loader, test_loader,
                 class_weights=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        # Optimizer starts at LR/WARMUP_EPOCHS; warmup linearly raises it to LR.
        # This prevents NaN on first batches with randomly initialised heads.
        warmup = max(config.WARMUP_EPOCHS, 1)
        init_lr = config.LEARNING_RATE / warmup
        raw = _raw_model(model)
        param_groups = None
        if hasattr(raw, "optimizer_param_groups"):
            param_groups = raw.optimizer_param_groups(config.LEARNING_RATE)
        if config.OPTIMIZER == "adamw":
            self.optimizer = optim.AdamW(
                param_groups if param_groups is not None else model.parameters(),
                lr=config.LEARNING_RATE,
                weight_decay=config.WEIGHT_DECAY,
            )
        elif config.OPTIMIZER == "adam":
            self.optimizer = optim.Adam(
                model.parameters(),
                lr=init_lr,
                weight_decay=config.WEIGHT_DECAY,
            )
        else:
            self.optimizer = optim.SGD(
                model.parameters(),
                lr=init_lr,
                weight_decay=config.WEIGHT_DECAY,
                momentum=0.9,
            )

        # Classification loss with optional class weighting
        if class_weights is not None and config.USE_CLASS_WEIGHTS:
            try:
                w = class_weights.to(config.DEVICE)
            except Exception:
                w = torch.tensor(class_weights, dtype=torch.float32, device=config.DEVICE)
            self.cls_criterion = nn.CrossEntropyLoss(weight=w)
            print("Using class-weighted CrossEntropyLoss")
        else:
            self.cls_criterion = nn.CrossEntropyLoss()

        # Focal BCE used for segmentation instead of vanilla BCE (see focal_bce_loss)
        self.box_criterion = nn.SmoothL1Loss(reduction="none")

        # LR scheduler - cosine annealing (Table 5: LR decay 0.0001 = eta_min)
        if config.USE_SCHEDULER:
            if config.SCHEDULER_TYPE == "cosine":
                self.scheduler = CosineAnnealingLR(
                    self.optimizer,
                    T_max=config.NUM_EPOCHS,
                    eta_min=config.SCHEDULER_ETA_MIN,
                )
            else:
                self.scheduler = StepLR(
                    self.optimizer,
                    step_size=config.LR_DECAY_STEPS,
                    gamma=config.LR_DECAY_FACTOR,
                )
        else:
            self.scheduler = None

        self.history: dict = {
            "total_loss": [], "det_loss": [], "cls_loss": [], "seg_loss": [],
            "val_total_loss": [], "val_det_loss": [], "val_cls_loss": [], "val_seg_loss": [],
            "val_precision": [], "val_recall": [], "val_f1": [],
            "val_seg_iou": [], "val_seg_dice": [],
            "val_seg_precision": [], "val_seg_recall": [],
            "lr": [],
        }
        self.best_val_f1 = 0.0
        self.best_composite = 0.0     # harmonic mean of F1 and Dice
        self.best_epoch = 0
        self.best_val_dice = 0.0
        self.best_val_dice_pooled = 0.0
        self.best_val_iou = 0.0
        self.best_seg_n = 0
        self.best_val_rdd_f1 = 0.0
        self.best_val_rcd_dice = 0.0
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.seg_threshold = config.SEG_THRESHOLD_DEFAULT
        self.phase_a_microstep = 0
        self.phase_a_nonfinite = {}
        self.phase_a_max_grad_before_nan = None
        self.phase_a_nan_seen = False
        self.phase_a_stop = False

    # ------------------------------------------------------------------
    # Batch loss computation
    # ------------------------------------------------------------------

    def _batch_losses(self, batch: dict, loss_weights: dict | None = None) -> dict:
        images      = batch["images"].to(config.DEVICE)
        cls_labels  = batch["class_labels"].to(config.DEVICE)   # [B]
        seg_masks   = batch["seg_masks"].to(config.DEVICE)       # [B,1,H,W]
        boxes       = batch["boxes"]                              # list[Tensor]
        seg_only       = batch.get("seg_only", None)        # [B] bool
        seg_supervised = batch.get("seg_supervised", None)  # [B] bool - False = proxy rect -> skip seg loss
        if seg_only is not None:
            seg_only = seg_only.to(config.DEVICE)
        if seg_supervised is not None:
            seg_supervised = seg_supervised.to(config.DEVICE)

        outputs = self.model(images)
        class_logits = outputs["class_logits"]  # [B, C]
        seg_logits   = outputs["seg_logits"]    # [B, 1, H, W]

        # SegFormer predicts the mask and the crack type. It has no box head.
        if "det_logits" not in outputs:
            det_loss = class_logits.sum() * 0.0
        else:
            det_logits = outputs["det_logits"]    # [B, C, 28, 28]
            det_boxes  = outputs["det_boxes"]     # [B, 4, 28, 28]
            B = images.size(0)
            C = det_logits.size(1)

            # ── Detection loss (Eq.10 - focal on pooled detection map) ──────
            det_pool = F.adaptive_avg_pool2d(det_logits, (1, 1)).view(B, C)
            det_focal = focal_multiclass_loss(det_pool, cls_labels, gamma=config.FOCAL_LOSS_GAMMA)

            # Box regression proxy: supervise with mean GT box (normalised [0,1])
            pred_box = torch.sigmoid(
                F.adaptive_avg_pool2d(det_boxes, (1, 1)).view(B, 4)
            )
            box_targets, box_mask = [], []
            for i in range(B):
                mb = _mean_box(boxes[i])
                if mb is None:
                    box_targets.append(torch.zeros(4, device=config.DEVICE))
                    box_mask.append(0.0)
                else:
                    box_targets.append((mb.to(config.DEVICE) / float(config.IMAGE_SIZE)).clamp(0, 1))
                    box_mask.append(1.0)
            box_targets = torch.stack(box_targets)
            box_mask_t  = torch.tensor(box_mask, dtype=torch.float32, device=config.DEVICE).view(-1, 1)
            raw_box_loss = self.box_criterion(pred_box, box_targets).mean(dim=1, keepdim=True)
            det_box_loss = (raw_box_loss * box_mask_t).sum() / box_mask_t.sum().clamp_min(1.0)

            det_loss = det_focal + config.BOX_LOSS_WEIGHT * det_box_loss

        # ── Classification loss (Eq.11 - cross-entropy) ─────────────────
        # For seg-only samples (e.g. CRACK500 with no crack type labels),
        # exclude them from classification loss to avoid label noise.
        if seg_only is not None and seg_only.any():
            typed_mask = ~seg_only                    # True for fully-supervised samples
            if typed_mask.sum() > 0:
                cls_loss = self.cls_criterion(class_logits[typed_mask], cls_labels[typed_mask])
            else:
                cls_loss = class_logits.sum() * 0.0
        else:
            cls_loss = self.cls_criterion(class_logits, cls_labels)

        # ── Segmentation loss (Eq.12 - Dice + Focal BCE, real masks only) ──
        # Only compute on samples with real polygon/pixel masks.
        # Focal BCE focuses gradient on hard boundary pixels (vs vanilla BCE).
        if seg_supervised is not None and seg_supervised.any():
            real_logits = seg_logits[seg_supervised]
            real_masks  = seg_masks[seg_supervised]
        elif seg_supervised is not None and not seg_supervised.any():
            # Entire batch has no real masks - use zero seg loss
            real_logits = seg_logits[:0]
            real_masks  = seg_masks[:0]
        else:
            real_logits = seg_logits
            real_masks  = seg_masks

        det_focal = class_logits.sum() * 0.0
        seg_dice = seg_logits.sum() * 0.0
        seg_bce = seg_logits.sum() * 0.0
        if "det_logits" in outputs:
            det_focal = focal_multiclass_loss(det_pool, cls_labels, gamma=config.FOCAL_LOSS_GAMMA)
        if real_logits.numel() > 0:
            seg_dice = dice_loss(real_logits, real_masks)
            seg_bce = focal_bce_loss(real_logits, real_masks)
            seg_loss = config.SEG_DICE_WEIGHT * seg_dice + config.SEG_BCE_WEIGHT * seg_bce
            paper_seg = getattr(config, "STEP3_PAPER_SEG_LOSS", False)
            if (not paper_seg) and (
                getattr(config, "CONSOLIDATED_MODEL", False)
                or getattr(config, "SEGFORMER", False)
                or getattr(config, "CRACK_SCAN", False)
            ):
                edge = F.max_pool2d(real_masks, 3, stride=1, padding=1)
                edge = edge - (-F.max_pool2d(-real_masks, 3, stride=1, padding=1))
                seg_loss = seg_loss + config.PHASE_B_BOUNDARY_LOSS_WEIGHT * focal_bce_loss(
                    real_logits, edge.clamp(0.0, 1.0), gamma=2.0, alpha=0.9
                )
            if getattr(config, "SEGFORMER_CA", False):
                seg_loss = seg_loss + 0.3 * _centerline_loss(real_logits, real_masks)
            if getattr(config, "CRACK_SCAN", False):
                core = -F.max_pool2d(-real_masks, 3, stride=1, padding=1)
                empty = core.flatten(1).sum(dim=1) == 0
                if empty.any():
                    core = core.clone()
                    core[empty] = real_masks[empty]
                cover = (torch.sigmoid(real_logits) * core).sum() / core.sum().clamp_min(1.0)
                seg_loss = seg_loss + 0.2 * (1.0 - cover)
        else:
            seg_loss = seg_logits.sum() * 0.0

        # ── Joint optimisation (Eq.13) ───────────────────────────────────
        lw = loss_weights if loss_weights is not None else config.PAPER_LOSS_WEIGHTS
        total_loss = lw["detection"] * det_loss + lw["classification"] * cls_loss + lw["segmentation"] * seg_loss
        if "multi_logits" in outputs:
            multi_target = batch["multi_labels"].to(config.DEVICE)
            if seg_only is not None and bool(seg_only.any()):
                typed = ~seg_only
                if bool(typed.any()):
                    multi_loss = F.binary_cross_entropy_with_logits(
                        outputs["multi_logits"][typed], multi_target[typed]
                    )
                else:
                    multi_loss = class_logits.sum() * 0.0
            else:
                multi_loss = F.binary_cross_entropy_with_logits(outputs["multi_logits"], multi_target)
            total_loss = total_loss + 0.3 * multi_loss

        raw_total = total_loss.detach()
        if not torch.isfinite(total_loss):
            print(f"\n  [NaN warning] det={det_loss.item():.4f} "
                  f"cls={cls_loss.item():.4f} seg={seg_loss.item():.4f} - zeroing batch")
            # Still backpropagate so both GPUs hit the same gradient sync.
            total_loss = torch.nan_to_num(class_logits).sum() * 0.0
        class_logits, seg_logits = self._replace_large_image_predictions(
            batch, class_logits, seg_logits
        )

        return {
            "total_loss":      total_loss,
            "det_loss":        det_loss.detach(),
            "cls_loss":        cls_loss.detach(),
            "seg_loss":        seg_loss.detach(),
            "class_logits":    class_logits.detach(),
            "class_labels":    cls_labels.detach(),
            "seg_logits":      seg_logits.detach(),
            "seg_masks":       seg_masks.detach(),
            "seg_only_mask":   seg_only,
            "seg_supervised":  seg_supervised,   # for metric filtering
            "det_focal":       det_focal.detach(),
            "seg_dice_term":   seg_dice.detach(),
            "seg_bce_term":    seg_bce.detach(),
            "raw_total":       raw_total,
        }

    def _predict_tiled(self, path: str, width: int, height: int):
        """Tile a large image at native resolution and stitch the mask."""
        from PIL import Image
        import torchvision.transforms.functional as TF

        image = Image.open(path).convert("RGB")
        width, height = image.size
        device = config.DEVICE
        accumulator = torch.zeros(height, width, device=device)
        coverage = torch.zeros(height, width, device=device)
        mean = torch.tensor(config.NORMALIZE_MEAN, dtype=torch.float32, device=device).view(3, 1, 1)
        std = torch.tensor(config.NORMALIZE_STD, dtype=torch.float32, device=device).view(3, 1, 1)
        crack_probabilities = []
        all_probabilities = []
        for x0, y0, x1, y1 in _step4_windows(width, height):
            crop = image.crop((x0, y0, x1, y1))
            crop_w, crop_h = crop.size
            canvas = Image.new("RGB", (512, 512))
            canvas.paste(crop, (0, 0))
            tensor = TF.to_tensor(canvas).to(device)
            tensor = (tensor - mean) / std
            outputs = self.model(tensor.unsqueeze(0))
            probability = torch.sigmoid(outputs["seg_logits"][0, 0, :crop_h, :crop_w])
            accumulator[y0:y1, x0:x1] += probability
            coverage[y0:y1, x0:x1] += 1
            class_probability = torch.softmax(outputs["class_logits"][0], dim=0)
            all_probabilities.append(class_probability)
            if float((probability >= self.seg_threshold).sum()) > 0:
                crack_probabilities.append(class_probability)
        chosen = crack_probabilities or all_probabilities
        mean_probability = torch.stack(chosen).mean(dim=0).clamp(1e-6, 1.0)
        class_logits = torch.log(mean_probability)
        stitched = (accumulator / coverage.clamp_min(1)).clamp(1e-4, 1 - 1e-4)
        resized = F.interpolate(
            stitched.view(1, 1, height, width),
            size=(config.IMAGE_SIZE, config.IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )[0]
        seg_logits = torch.log(resized / (1 - resized))
        return class_logits, seg_logits

    def _replace_large_image_predictions(self, batch, class_logits, seg_logits):
        if self.model.training or os.environ.get("STEP4_TILE") != "1":
            return class_logits, seg_logits
        paths = batch.get("image_paths") or []
        widths = batch.get("orig_w") or []
        heights = batch.get("orig_h") or []
        if not any(max(int(width), int(height)) > 1024 for width, height in zip(widths, heights)):
            return class_logits, seg_logits
        class_logits = class_logits.detach().clone()
        seg_logits = seg_logits.detach().clone()
        for index, path in enumerate(paths):
            width, height = int(widths[index]), int(heights[index])
            if max(width, height) <= 1024 or not path:
                continue
            class_item, seg_item = self._predict_tiled(path, width, height)
            class_logits[index] = class_item
            seg_logits[index] = seg_item
        return class_logits, seg_logits

    # ------------------------------------------------------------------
    # Epoch runner
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _collect_seg_probs(self, loader):
        """Collect sigmoid seg probabilities and masks (real-mask samples only)."""
        prob_chunks, mask_chunks = [], []
        model = _raw_model(self.model)
        model.eval()
        for batch in loader:
            images = batch["images"].to(config.DEVICE)
            masks = batch["seg_masks"].to(config.DEVICE)
            seg_sup = batch.get("seg_supervised")
            if seg_sup is not None:
                seg_sup = seg_sup.to(config.DEVICE)
            out = model(images)
            probs = torch.sigmoid(out["seg_logits"])
            if seg_sup is not None and seg_sup.any():
                probs = probs[seg_sup]
                masks = masks[seg_sup]
            elif seg_sup is not None and not seg_sup.any():
                continue
            if probs.numel() == 0:
                continue
            prob_chunks.append(probs.cpu())
            mask_chunks.append(masks.cpu())
        if not prob_chunks:
            return None, None
        return torch.cat(prob_chunks, dim=0), torch.cat(mask_chunks, dim=0)

    def tune_seg_threshold(self, loader=None) -> float:
        """Pick threshold that maximises Dice on validation (real-mask samples)."""
        if not getattr(config, "TUNE_SEG_THRESHOLD", True):
            return self.seg_threshold

        loader = loader or self.val_loader
        probs, masks = self._collect_seg_probs(loader)
        if probs is None:
            return self.seg_threshold

        t_min = getattr(config, "SEG_THRESHOLD_MIN", 0.30)
        t_max = getattr(config, "SEG_THRESHOLD_MAX", 0.80)
        t_step = getattr(config, "SEG_THRESHOLD_STEP", 0.05)
        thresholds = np.arange(t_min, t_max + t_step * 0.5, t_step)

        best_t, best_dice = self.seg_threshold, -1.0
        print("\n  Seg threshold search (maximise val Dice on real-mask samples):")
        for t in thresholds:
            m = _seg_batch_metrics(probs, masks, float(t))
            dice_pct = m["dice"] * 100
            tag = " <<<" if dice_pct > best_dice else ""
            if dice_pct > best_dice:
                best_dice, best_t = dice_pct, float(t)
            print(f"    t={t:.2f}  Dice={dice_pct:.2f}%  "
                  f"P={m['precision']*100:.2f}%  R={m['recall']*100:.2f}%{tag}")

        self.seg_threshold = best_t
        print(f"  -> Selected threshold: {self.seg_threshold:.2f}  (val Dice={best_dice:.2f}%)")
        return self.seg_threshold

    def _phase_a_observe(self, out: dict) -> None:
        """Record each Phase A loss term. Training math is unchanged."""
        diag = os.environ.get("PHASE_A_DIAG") == "1"
        abort_epochs = int(os.environ.get("PHASE_A_ABORT_NAN_EPOCHS", "0") or "0")
        if not diag and abort_epochs <= 0:
            return
        self.phase_a_microstep += 1
        terms = {
            "det_focal": float(out["det_focal"].item()),
            "cls_ce": float(out["cls_loss"].item()),
            "seg_dice": float(out["seg_dice_term"].item()),
            "seg_bce": float(out["seg_bce_term"].item()),
            "total": float(out["raw_total"].item()),
        }
        self._phase_a_last_terms = terms
        bad = [name for name, value in terms.items() if not math.isfinite(value)]
        if bad and not self.phase_a_nan_seen:
            self.phase_a_nan_seen = True
        for name in bad:
            self.phase_a_nonfinite.setdefault(name, self.phase_a_microstep)
        if diag and (self.phase_a_microstep % 20 == 0 or bad):
            shown = " ".join(f"{name}={value:.6g}" for name, value in terms.items())
            print(
                f"[phase-a step {self.phase_a_microstep}] AMP=off {shown}",
                flush=True,
            )
        epoch = getattr(self, "_current_epoch", 0)
        if abort_epochs > 0 and bad and epoch < abort_epochs:
            first = ", ".join(f"{name} at step {self.phase_a_nonfinite[name]}" for name in bad)
            print(f"[phase-a] non-finite loss in epoch {epoch + 1}: {first}. Stopping.", flush=True)
            self.phase_a_stop = True

    def _phase_a_record_grad(self, grad_norm) -> None:
        if os.environ.get("PHASE_A_DIAG") != "1":
            return
        value = float(grad_norm)
        if not self.phase_a_nan_seen and math.isfinite(value):
            if self.phase_a_max_grad_before_nan is None or value > self.phase_a_max_grad_before_nan:
                self.phase_a_max_grad_before_nan = value
        elif not self.phase_a_nan_seen and not math.isfinite(value):
            self.phase_a_nonfinite.setdefault("grad_norm", self.phase_a_microstep)
        if self.phase_a_microstep % 20 == 0 or not math.isfinite(value):
            print(f"[phase-a step {self.phase_a_microstep}] grad_norm={value:.6g}", flush=True)

    def _write_phase_a_diag(self) -> None:
        if os.environ.get("PHASE_A_DIAG") != "1":
            return
        payload = {
            "amp": False,
            "precision": "fp32",
            "learning_rate": config.LEARNING_RATE,
            "warmup_epochs": config.WARMUP_EPOCHS,
            "grad_clip": config.GRAD_CLIP_NORM,
            "microsteps": self.phase_a_microstep,
            "first_nonfinite_step": self.phase_a_nonfinite,
            "max_grad_norm_before_nan": self.phase_a_max_grad_before_nan,
        }
        path = config.RESULTS_DIR / "nan_diag.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[phase-a] diagnosis written to {path}", flush=True)

    def _run_epoch(self, loader, train_mode: bool, loss_weights: dict | None = None,
                   seg_threshold: float | None = None, collect_rows: bool = False) -> dict:
        self.model.train() if train_mode else self.model.eval()

        total_loss = det_loss_sum = cls_loss_sum = seg_loss_sum = 0.0
        y_true, y_pred = [], []
        cls_datasets = []
        rcd_dice = []
        multi_true, multi_pred = [], []
        prediction_rows = []
        seg_inter, seg_union, seg_pred, seg_true = [], [], [], []

        thresh = self.seg_threshold if seg_threshold is None else seg_threshold
        desc = "Training" if train_mode else "Validating"
        accum_steps = max(1, int(getattr(config, "GRAD_ACCUM_STEPS", 1)))
        pending_grads = 0
        # Eval must use the unwrapped module. A DDP forward syncs buffers with
        # the other GPU, and that GPU is not in the forward, so the job hangs.
        outer_model = self.model
        if not train_mode:
            self.model = _raw_model(outer_model)
        self.model.train() if train_mode else self.model.eval()
        if train_mode:
            self.optimizer.zero_grad()
        show_bar = _is_main()
        try:
            for batch in tqdm(loader, desc=desc, leave=False, disable=not show_bar):
                with torch.set_grad_enabled(train_mode):
                    out = self._batch_losses(batch, loss_weights=loss_weights)
                    if out is None:
                        raise RuntimeError("A batch was skipped on one GPU, which desynchronises the other GPU")
                    if train_mode:
                        self._phase_a_observe(out)
                        (out["total_loss"] / accum_steps).backward()
                        pending_grads += 1
                        if pending_grads == accum_steps:
                            grad_norm = torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), config.GRAD_CLIP_NORM
                            )
                            self._phase_a_record_grad(grad_norm)
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                            pending_grads = 0
                        if self.phase_a_stop:
                            break

                total_loss    += out["total_loss"].item()
                det_loss_sum  += out["det_loss"].item()
                cls_loss_sum  += out["cls_loss"].item()
                seg_loss_sum  += out["seg_loss"].item()

                # Only count typed samples (not seg-only) in classification metrics
                preds = out["class_logits"].argmax(dim=1)
                so = out.get("seg_only_mask")
                datasets = batch.get("datasets", [])
                if so is not None:
                    typed_index = (~so.cpu()).nonzero(as_tuple=False).flatten().tolist()
                else:
                    typed_index = list(range(out["class_labels"].shape[0]))
                for index in typed_index:
                    y_true.append(int(out["class_labels"][index].item()))
                    y_pred.append(int(preds[index].item()))
                    cls_datasets.append(datasets[index] if index < len(datasets) else "")
                if "multi_labels" in batch:
                    multi_true.extend(batch["multi_labels"][typed_index].tolist())
                    multi_pred.extend(preds.detach().cpu()[typed_index].tolist())

                # Real-mask images only. A batch of box-proxy masks is not scored.
                seg_sup = out.get("seg_supervised")
                image_dice = None
                if seg_sup is not None and bool(seg_sup.any()):
                    eval_logits = out["seg_logits"][seg_sup]
                    eval_masks = out["seg_masks"][seg_sup]
                    if eval_logits.numel() > 0:
                        inter, union, pred_sum, true_sum = _seg_image_counts(
                            torch.sigmoid(eval_logits), eval_masks, thresh
                        )
                        seg_inter.append(inter)
                        seg_union.append(union)
                        seg_pred.append(pred_sum)
                        seg_true.append(true_sum)
                        per_dice = (2.0 * inter) / (pred_sum + true_sum).clamp_min(1e-6)
                        image_dice = [""] * out["class_logits"].shape[0]
                        supervised_idx = seg_sup.detach().cpu().nonzero(as_tuple=False).flatten().tolist()
                        datasets = batch.get("datasets", [])
                        for local, value, a, b, c, d in zip(
                            supervised_idx,
                            per_dice.tolist(),
                            inter.tolist(),
                            union.tolist(),
                            pred_sum.tolist(),
                            true_sum.tolist(),
                        ):
                            image_dice[local] = (value, a, b, c, d)
                            if local < len(datasets) and datasets[local] == "rcd_iium":
                                rcd_dice.append(float(value))
                if collect_rows:
                    probabilities = torch.softmax(out["class_logits"], dim=1).detach().cpu()
                    predicted_index = probabilities.argmax(dim=1)
                    old_labels = batch.get("old_labels")
                    typed_mask = (~so.cpu()) if so is not None else None
                    for index, source_id in enumerate(batch["source_ids"]):
                        if typed_mask is not None and not bool(typed_mask[index]):
                            continue
                        new_index = int(out["class_labels"][index].item())
                        old_index = int(old_labels[index].item()) if old_labels is not None else new_index
                        pred_index = int(predicted_index[index].item())
                        dice_value = image_dice[index] if image_dice is not None else ""
                        prediction_rows.append({
                            "id": source_id,
                            "dataset": batch.get("datasets", [""] * len(batch["source_ids"]))[index],
                            "country": batch.get("countries", [""] * len(batch["source_ids"]))[index],
                            "group": batch.get("group_ids", [""] * len(batch["source_ids"]))[index],
                            "true_old": config.CLASS_NAMES[old_index],
                            "true_new": config.CLASS_NAMES[new_index],
                            "predicted": config.CLASS_NAMES[pred_index],
                            "prob_alligator": f"{probabilities[index, 0].item():.6f}",
                            "prob_longitudinal": f"{probabilities[index, 1].item():.6f}",
                            "prob_transverse": f"{probabilities[index, 2].item():.6f}",
                            "dice": "" if dice_value == "" else f"{dice_value[0]:.6f}",
                            "_multi": batch["multi_labels"][index].tolist() if "multi_labels" in batch else [0, 0, 0],
                            "_pred": pred_index,
                            "_inter": None if dice_value == "" else dice_value[1],
                            "_union": None if dice_value == "" else dice_value[2],
                            "_pred_sum": None if dice_value == "" else dice_value[3],
                            "_true_sum": None if dice_value == "" else dice_value[4],
                        })
        finally:
            self.model = outer_model

        if train_mode and pending_grads:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.GRAD_CLIP_NORM)
            self.optimizer.step()
            self.optimizer.zero_grad()

        n = max(len(loader), 1)
        if seg_inter:
            seg_scores = _seg_from_counts(
                torch.cat(seg_inter), torch.cat(seg_union), torch.cat(seg_pred), torch.cat(seg_true)
            )
        else:
            seg_scores = _seg_from_counts(None, None, None, None)
        per_image = seg_scores["per_image"]
        pooled = seg_scores["pooled"]
        rdd_true = [truth for truth, dataset in zip(y_true, cls_datasets) if dataset == "rdd_2022"]
        rdd_pred = [pred for pred, dataset in zip(y_pred, cls_datasets) if dataset == "rdd_2022"]
        if rdd_true:
            rdd_f1 = f1_score(rdd_true, rdd_pred, average="macro", labels=[0, 1, 2], zero_division=0) * 100
        else:
            rdd_f1 = 0.0
        rcd_dice_mean = float(np.mean(rcd_dice) * 100) if rcd_dice else 0.0
        return {
            "total_loss":     total_loss / n,
            "det_loss":       det_loss_sum / n,
            "cls_loss":       cls_loss_sum / n,
            "seg_loss":       seg_loss_sum / n,
            "precision":      precision_score(y_true, y_pred, average="macro", zero_division=0) * 100,
            "recall":         recall_score(y_true, y_pred, average="macro", zero_division=0) * 100,
            "f1":             f1_score(y_true, y_pred, average="macro", zero_division=0) * 100,
            "rdd_f1":         rdd_f1,
            "rcd_dice":       rcd_dice_mean,
            "seg_iou":        per_image["iou"] * 100,
            "seg_dice":       per_image["dice"] * 100,
            "seg_precision":  per_image["precision"] * 100,
            "seg_recall":     per_image["recall"] * 100,
            "seg_iou_pooled": pooled["iou"] * 100,
            "seg_dice_pooled": pooled["dice"] * 100,
            "seg_precision_pooled": pooled["precision"] * 100,
            "seg_recall_pooled": pooled["recall"] * 100,
            "seg_n":          per_image["n"],
            "y_true":         y_true,
            "y_pred":         y_pred,
            "multi_true":     multi_true,
            "multi_pred":     multi_pred,
            "rows":           prediction_rows,
        }

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self, start_epoch: int = 0):
        print("\n" + "=" * 60)
        print("STARTING MULTI-TASK TRAINING (paper reproduction)")
        print("=" * 60)
        lw = config.PAPER_LOSS_WEIGHTS
        print(f"Loss weights: λ1(det)={lw['detection']}  λ2(cls)={lw['classification']}  λ3(seg)={lw['segmentation']}")
        print(f"LR={config.LEARNING_RATE}  BS={config.BATCH_SIZE} per GPU "
              f"(effective {config.BATCH_SIZE * getattr(config, 'GRAD_ACCUM_STEPS', 1) * max(dist.get_world_size(), 1) if dist.is_initialized() else config.BATCH_SIZE * getattr(config, 'GRAD_ACCUM_STEPS', 1)})  "
              f"Epochs={config.NUM_EPOCHS}  WD={config.WEIGHT_DECAY}")
        print(f"Seg loss = Dice + Focal BCE (real masks only, proxy rects excluded)")
        if start_epoch > 0:
            print(f"[RESUME] Next epoch is {start_epoch + 1} of {config.NUM_EPOCHS}")

        for epoch in range(start_epoch, config.NUM_EPOCHS):
            # Linear warmup: ramp LR over first WARMUP_EPOCHS epochs
            if epoch < config.WARMUP_EPOCHS:
                scale = (epoch + 1) / max(config.WARMUP_EPOCHS, 1)
                for pg in self.optimizer.param_groups:
                    base = pg.get("base_lr", config.LEARNING_RATE)
                    pg["lr"] = base * scale

            self._current_epoch = epoch
            train_m = self._run_epoch(self.train_loader, train_mode=True)
            if self.phase_a_stop:
                self._write_phase_a_diag()
                raise SystemExit(2)
            if _is_main():
                val_m = self._run_epoch(self.val_loader, train_mode=False)
                lr_now = self.optimizer.param_groups[0]["lr"]

                for key in ("total_loss", "det_loss", "cls_loss", "seg_loss"):
                    self.history[key].append(train_m[key])
                for key in ("total_loss", "det_loss", "cls_loss", "seg_loss"):
                    self.history[f"val_{key}"].append(val_m[key])
                self.history["val_precision"].append(val_m["precision"])
                self.history["val_recall"].append(val_m["recall"])
                self.history["val_f1"].append(val_m["f1"])
                self.history["val_seg_iou"].append(val_m["seg_iou"])
                self.history["val_seg_dice"].append(val_m["seg_dice"])
                self.history["val_seg_precision"].append(val_m["seg_precision"])
                self.history["val_seg_recall"].append(val_m["seg_recall"])
                self.history["lr"].append(lr_now)

                vf1 = val_m["f1"]
                vdice = val_m["seg_dice"]
                composite = (2.0 * vf1 * vdice / max(vf1 + vdice, 1e-6)) if (vf1 + vdice) > 0 else 0.0

                print(f"\nEpoch [{epoch+1:>3}/{config.NUM_EPOCHS}]  LR={lr_now:.6f}")
                print(f"  Train loss  total/det/cls/seg : "
                      f"{train_m['total_loss']:.4f} / {train_m['det_loss']:.4f} / "
                      f"{train_m['cls_loss']:.4f} / {train_m['seg_loss']:.4f}")
                print(f"  Val   loss  total/det/cls/seg : "
                      f"{val_m['total_loss']:.4f} / {val_m['det_loss']:.4f} / "
                      f"{val_m['cls_loss']:.4f} / {val_m['seg_loss']:.4f}")
                print(f"  Val   cls   P/R/F1            : "
                      f"{val_m['precision']:.2f}% / {val_m['recall']:.2f}% / {vf1:.2f}%")
                print(f"  Val   seg   IoU/Dice/P/R      : "
                      f"{val_m['seg_iou']:.2f}% / {vdice:.2f}% / "
                      f"{val_m['seg_precision']:.2f}% / {val_m['seg_recall']:.2f}%"
                      f"  (per-image mean, n={val_m['seg_n']} real masks)")
                print(f"  Val   seg   pooled IoU/Dice/P/R : "
                      f"{val_m['seg_iou_pooled']:.2f}% / {val_m['seg_dice_pooled']:.2f}% / "
                      f"{val_m['seg_precision_pooled']:.2f}% / {val_m['seg_recall_pooled']:.2f}%")
                print(f"  Composite (hmean F1+Dice)     : {composite:.2f}%")
                print(
                    f"  Val RDD macro F1 {val_m.get('rdd_f1', 0):.2f}%   "
                    f"Val RCD Dice {val_m.get('rcd_dice', 0):.2f}%"
                )
                print(f"  [Paper targets -> cls F1={config.PAPER_TARGET_METRICS['classification_f1']}%  "
                      f"seg Dice={config.PAPER_TARGET_METRICS['segmentation_dice']}%]")

                if config.SAVE_CHECKPOINT_INTERVAL > 0 and (epoch + 1) % config.SAVE_CHECKPOINT_INTERVAL == 0:
                    self.save_checkpoint(epoch)

                mask_only = os.environ.get("STEP10_MASK_ONLY") == "1"
                if mask_only:
                    improved = float(val_m.get("rcd_dice", 0.0)) > self.best_val_rcd_dice
                else:
                    improved = composite > self.best_composite
                if improved:
                    self.best_composite = composite
                    self.best_val_f1 = vf1
                    self.best_epoch = epoch + 1
                    self.best_val_dice = vdice
                    self.best_val_dice_pooled = val_m["seg_dice_pooled"]
                    self.best_val_iou = val_m["seg_iou"]
                    self.best_seg_n = val_m["seg_n"]
                    self.best_val_rdd_f1 = val_m.get("rdd_f1", 0.0)
                    self.best_val_rcd_dice = val_m.get("rcd_dice", 0.0)
                    self.patience_counter = 0
                    if config.SAVE_BEST_MODEL:
                        self.save_best_model()
                elif val_m["total_loss"] < self.best_val_loss - config.EARLY_STOPPING_MIN_DELTA:
                    self.best_val_loss = val_m["total_loss"]
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1

            # Rank 0 has finished validation with no NCCL call. Both ranks
            # meet here before the next epoch, so neither starts a new allreduce early.
            if dist.is_initialized():
                dist.barrier()

            if self.scheduler and epoch >= config.WARMUP_EPOCHS:
                self.scheduler.step()

        if _is_main():
            print("\n" + "=" * 60)
            print("TRAINING COMPLETE - Loading best model for test evaluation")
            print("=" * 60)
            best_path = config.MODELS_DIR / f"{config.MODEL_NAME}_best.pt"
            target = _raw_model(self.model)
            if best_path.exists():
                print(f"  Loading best model: {best_path}  (composite={self.best_composite:.2f}%  F1={self.best_val_f1:.2f}%)")
                state = torch.load(best_path, map_location=config.DEVICE)
                if isinstance(state, dict) and "model_state_dict" in state:
                    state = state["model_state_dict"]
                target.load_state_dict(state)
            else:
                print("  Best model file not found; using final epoch weights.")

            if getattr(config, "TUNE_SEG_THRESHOLD", True):
                self.tune_seg_threshold(self.val_loader)
            self._write_validation_summary(best_path)
            self._write_phase_a_diag()
            if os.environ.get("PHASE_A_SKIP_TEST") == "1" or os.environ.get("PHASE_A_DIAG") == "1" or os.environ.get("STEP4_SKIP_TEST") == "1" or os.environ.get("STEP9_SKIP_TEST") == "1":
                print("[phase-a] test scoring skipped", flush=True)
            else:
                self._evaluate_test()
        if dist.is_initialized():
            dist.barrier()
        return self.history

    # ------------------------------------------------------------------
    # Final test evaluation with full paper metrics table
    # ------------------------------------------------------------------

    def _write_validation_summary(self, best_path: Path):
        """Validation numbers only. This is written before the test score."""
        if os.environ.get("STEP3_REQUIRE_V3") != "1" and os.environ.get("STEP5C_PROTOCOL") != "1":
            return
        payload = {
            "manifest": str(Path(config.SPLIT_MANIFEST_DIR).resolve()),
            "split_seed": 42 if os.environ.get("STEP5C_PROTOCOL") == "1" else 776,
            "run_seed": int(os.environ.get("STEP3_SEED", "42")),
            "model": config.MODEL_NAME,
            "best_epoch": self.best_epoch,
            "best_val_macro_f1": self.best_val_f1,
            "best_val_dice_per_image": self.best_val_dice,
            "best_val_dice_pooled": self.best_val_dice_pooled,
            "best_val_iou_per_image": self.best_val_iou,
            "val_real_masks": self.best_seg_n,
            "best_val_rdd_macro_f1": self.best_val_rdd_f1,
            "best_val_rcd_dice": self.best_val_rcd_dice,
            "best_composite": self.best_composite,
            "seg_threshold_from_validation": self.seg_threshold,
            "checkpoint": str(best_path),
            "note": "validation only; the test set has not been scored",
        }
        path = config.RESULTS_DIR / "validation_summary.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("\nVALIDATION ONLY")
        print(f"  epoch {self.best_epoch}  val macro F1 {self.best_val_f1:.2f}")
        print(
            f"  val Dice per-image {self.best_val_dice:.2f}  "
            f"pooled {self.best_val_dice_pooled:.2f}  n={self.best_seg_n}"
        )
        print(f"  threshold {self.seg_threshold:.2f} chosen on validation")
        print(f"  checkpoint {best_path}")
        print(f"  wrote {path}")

    def _evaluate_test(self):
        print(f"\n  Test evaluation using seg threshold = {self.seg_threshold:.2f}")
        collect_rows = os.environ.get("STEP3_REQUIRE_V3") == "1" or os.environ.get("STEP5C_PROTOCOL") == "1"
        test_m = self._run_epoch(
            self.test_loader, train_mode=False,
            seg_threshold=self.seg_threshold, collect_rows=collect_rows,
        )
        if collect_rows:
            self._write_step3_test(test_m)

        report = classification_report(
            test_m["y_true"], test_m["y_pred"],
            target_names=config.CLASS_NAMES, zero_division=0,
        )
        matrix = confusion_matrix(test_m["y_true"], test_m["y_pred"]).tolist()
        if test_m.get("multi_true"):
            from presence import presence_line
            print("  " + presence_line(test_m["multi_true"], test_m["multi_pred"]))

        self.history["test_metrics"] = {
            "classification_precision": test_m["precision"],
            "classification_recall":    test_m["recall"],
            "classification_f1":        test_m["f1"],
            "segmentation_iou":         test_m["seg_iou"],
            "segmentation_dice":        test_m["seg_dice"],
            "segmentation_precision":   test_m["seg_precision"],
            "segmentation_recall":      test_m["seg_recall"],
            "seg_threshold":            self.seg_threshold,
            "classification_report":    report,
            "confusion_matrix":         matrix,
        }

        print("\n" + "=" * 60)
        print("FINAL TEST RESULTS vs PAPER TARGETS")
        print("=" * 60)
        tgt = config.PAPER_TARGET_METRICS
        rows = [
            ("Cls Precision (%)", test_m["precision"],      tgt["classification_precision"]),
            ("Cls Recall    (%)", test_m["recall"],          tgt["classification_recall"]),
            ("Cls F1        (%)", test_m["f1"],              tgt["classification_f1"]),
            ("Seg IoU       (%)", test_m["seg_iou"],         tgt["segmentation_iou"]),
            ("Seg Dice      (%)", test_m["seg_dice"],        tgt["segmentation_dice"]),
            ("Seg Precision (%)", test_m["seg_precision"],   tgt["segmentation_precision"]),
            ("Seg Recall    (%)", test_m["seg_recall"],      tgt["segmentation_recall"]),
        ]
        print(f"  {'Metric':<22} {'Ours':>8}  {'Paper':>8}  {'Gap':>8}")
        print("  " + "-" * 52)
        for label, ours, paper in rows:
            gap = ours - paper
            flag = "[OK]" if ours >= paper - 2.0 else "[FAIL]"
            print(f"  {label:<22} {ours:>7.2f}%  {paper:>7.2f}%  {gap:>+7.2f}%  {flag}")

        print("\nClassification Report:")
        print(report)
        print("Confusion Matrix:")
        for row in matrix:
            print(f"  {row}")

    def _write_step3_test(self, test_m: dict):
        rows = test_m.get("rows") or []
        if not rows:
            raise RuntimeError("Test predictions are empty. Stopping before writing a score file.")
        csv_path = config.RESULTS_DIR / "predictions.csv"
        if csv_path.exists():
            raise RuntimeError(f"Refusing to overwrite {csv_path}")
        columns = [
            "id", "dataset", "country", "group", "true_old", "true_new", "predicted",
            "prob_alligator", "prob_longitudinal", "prob_transverse", "dice",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

        def label_index(name):
            return config.CLASS_NAMES.index(name)

        def classification(subset, label_key):
            truth = [label_index(row[label_key]) for row in subset]
            pred = [label_index(row["predicted"]) for row in subset]
            per_class = f1_score(truth, pred, average=None, labels=[0, 1, 2], zero_division=0)
            return {
                "n": len(subset),
                "macro_precision": float(precision_score(truth, pred, average="macro", labels=[0, 1, 2], zero_division=0) * 100),
                "macro_recall": float(recall_score(truth, pred, average="macro", labels=[0, 1, 2], zero_division=0) * 100),
                "macro_f1": float(f1_score(truth, pred, average="macro", labels=[0, 1, 2], zero_division=0) * 100),
                "per_class_f1": {
                    name: float(score * 100) for name, score in zip(config.CLASS_NAMES, per_class)
                },
            }

        def dice_block(subset):
            supervised = [row for row in subset if row["_inter"] is not None]
            if not supervised:
                return {"n": 0}
            inter = sum(row["_inter"] for row in supervised)
            union = sum(row["_union"] for row in supervised)
            pred_sum = sum(row["_pred_sum"] for row in supervised)
            true_sum = sum(row["_true_sum"] for row in supervised)
            count = len(supervised)
            return {
                "n": count,
                "dice_per_image": sum(float(row["dice"]) for row in supervised) / count * 100,
                "iou_per_image": sum(row["_inter"] / max(row["_union"], 1e-6) for row in supervised) / count * 100,
                "precision_per_image": sum(row["_inter"] / max(row["_pred_sum"], 1e-6) for row in supervised) / count * 100,
                "recall_per_image": sum(row["_inter"] / max(row["_true_sum"], 1e-6) for row in supervised) / count * 100,
                "dice_pooled": 2 * inter / max(pred_sum + true_sum, 1e-6) * 100,
                "iou_pooled": inter / max(union, 1e-6) * 100,
                "precision_pooled": inter / max(pred_sum, 1e-6) * 100,
                "recall_pooled": inter / max(true_sum, 1e-6) * 100,
            }

        from presence import presence_scores

        slices = [("all", rows)]
        for dataset in sorted({row["dataset"] for row in rows}):
            subset = [row for row in rows if row["dataset"] == dataset]
            slices.append((dataset, subset))
            if dataset == "rdd_2022":
                for country in sorted({row["country"] for row in subset}):
                    slices.append((
                        f"rdd_2022/{country}",
                        [row for row in subset if row["country"] == country],
                    ))
        report = {}
        for name, subset in slices:
            report[name] = {
                "new_label": classification(subset, "true_new"),
                "old_label": classification(subset, "true_old"),
                "real_mask": dice_block(subset),
                "presence": presence_scores(
                    [row["_multi"] for row in subset],
                    [row["_pred"] for row in subset],
                ),
            }
        payload = {
            "manifest": str(Path(config.SPLIT_MANIFEST_DIR).resolve()),
            "split_seed": 42 if os.environ.get("STEP5C_PROTOCOL") == "1" else 776,
            "run_seed": int(os.environ.get("STEP3_SEED", "42")),
            "model": config.MODEL_NAME,
            "checkpoint": str(config.MODELS_DIR / f"{config.MODEL_NAME}_best.pt"),
            "seg_threshold": self.seg_threshold,
            "averaging": "macro F1 over three classes; Dice is the per-image mean and the pooled sum",
            "slices": report,
        }
        report_path = config.RESULTS_DIR / "test_report.json"
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  Wrote {csv_path} ({len(rows)} images)")
        print(f"  Wrote {report_path}")

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    def save_checkpoint(self, epoch: int):
        ckpt = {
            "epoch": epoch,
            "model_state_dict":     _raw_model(self.model).state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "history":              self.history,
            "best_val_f1":          self.best_val_f1,
            "best_composite":       self.best_composite,
            "best_val_loss":        self.best_val_loss,
            "patience_counter":     self.patience_counter,
        }
        path = config.MODELS_DIR / f"checkpoint_epoch_{epoch+1}.pt"
        ckpt["best_epoch"] = self.best_epoch
        ckpt["best_val_dice"] = self.best_val_dice
        ckpt["best_val_dice_pooled"] = self.best_val_dice_pooled
        ckpt["best_val_iou"] = self.best_val_iou
        ckpt["best_seg_n"] = self.best_seg_n
        ckpt["best_val_rdd_f1"] = self.best_val_rdd_f1
        ckpt["best_val_rcd_dice"] = self.best_val_rcd_dice
        torch.save(ckpt, path)
        print(f"  [OK] Checkpoint: {path}")
        if config.SAVE_LATEST_CHECKPOINT:
            torch.save(ckpt, config.MODELS_DIR / "latest_checkpoint.pt")
        if getattr(config, "JOURNAL_FRESH", False):
            old = sorted(
                config.MODELS_DIR.glob("checkpoint_epoch_*.pt"),
                key=lambda item: item.stat().st_mtime,
            )
            for stale in old[:-2]:
                stale.unlink()

    def load_checkpoint(self, checkpoint_path: str) -> int:
        print(f"\n[RESUME] Loading {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=config.DEVICE)
        state = ckpt["model_state_dict"]
        if any(key.startswith("module.") for key in state):
            state = {key.removeprefix("module."): value for key, value in state.items()}
        _raw_model(self.model).load_state_dict(state)
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.scheduler and ckpt.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.history          = ckpt.get("history", self.history)
        self.best_val_f1      = ckpt.get("best_val_f1", 0.0)
        self.best_composite   = ckpt.get("best_composite", 0.0)
        self.best_val_loss    = ckpt.get("best_val_loss", float("inf"))
        self.patience_counter = ckpt.get("patience_counter", 0)
        self.best_epoch = int(ckpt.get("best_epoch", self.best_epoch))
        self.best_val_dice = float(ckpt.get("best_val_dice", self.best_val_dice))
        self.best_val_dice_pooled = float(ckpt.get("best_val_dice_pooled", self.best_val_dice_pooled))
        self.best_val_iou = float(ckpt.get("best_val_iou", self.best_val_iou))
        self.best_seg_n = int(ckpt.get("best_seg_n", self.best_seg_n))
        self.best_val_rdd_f1 = float(ckpt.get("best_val_rdd_f1", self.best_val_rdd_f1))
        self.best_val_rcd_dice = float(ckpt.get("best_val_rcd_dice", 0.0))
        if self.history.get("val_seg_dice"):
            scores = [float(value) for value in self.history["val_seg_dice"]]
            index = max(range(len(scores)), key=lambda item: scores[item])
            if scores[index] >= self.best_val_rcd_dice:
                self.best_val_rcd_dice = scores[index]
                self.best_val_dice = scores[index]
                self.best_epoch = index + 1
                if index < len(self.history.get("val_seg_iou", [])):
                    self.best_val_iou = float(self.history["val_seg_iou"][index])
                if index < len(self.history.get("val_f1", [])):
                    self.best_val_f1 = float(self.history["val_f1"][index])
        sidecar = config.MODELS_DIR / "resume_best.json"
        if sidecar.exists():
            extra = json.loads(sidecar.read_text(encoding="utf-8"))
            if self.best_val_dice_pooled == 0.0:
                self.best_val_dice_pooled = float(extra.get("best_val_dice_pooled", 0.0))
            if self.best_seg_n == 0:
                self.best_seg_n = int(extra.get("val_real_masks", 0))
            logged = float(extra.get("best_val_rcd_dice", 0.0))
            if logged > self.best_val_rcd_dice:
                self.best_val_rcd_dice = logged
                self.best_epoch = int(extra.get("best_epoch", self.best_epoch))
                self.best_val_dice = float(extra.get("best_val_dice", logged))
                self.best_val_iou = float(extra.get("best_val_iou", self.best_val_iou))
        start_epoch = ckpt["epoch"] + 1
        print(
            f"  [OK] Next epoch is {start_epoch + 1}. "
            f"Best validation RCD Dice so far {self.best_val_rcd_dice:.4f} at epoch {self.best_epoch}."
        )
        return start_epoch

    def load_weights(self, checkpoint_path: str) -> int:
        """Load model weights only and keep a fresh optimiser for fine-tuning."""
        print(f"\n[INIT] Loading weights {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=config.DEVICE)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        self.model.load_state_dict(state, strict=True)
        print("  [OK] Weights loaded. Optimiser starts at the fine-tune learning rate.")
        return 0

    def save_best_model(self):
        path = config.MODELS_DIR / f"{config.MODEL_NAME}_best.pt"
        torch.save(_raw_model(self.model).state_dict(), path)
        print(f"  [OK] Best model: {path}  (composite={self.best_composite:.2f}%  F1={self.best_val_f1:.2f}%)")

    # ------------------------------------------------------------------
    # Plot training history
    # ------------------------------------------------------------------

    def plot_results(self):
        if not config.PLOT_RESULTS:
            return
        fig, axes = plt.subplots(1, 4, figsize=(20, 4))
        axes[0].plot(self.history["total_loss"],     label="Train Total")
        axes[0].plot(self.history["val_total_loss"], label="Val Total")
        axes[0].set_title("Joint Loss")
        axes[0].legend(); axes[0].grid(True, alpha=0.3)

        axes[1].plot(self.history["val_f1"],        label="Val Cls F1")
        axes[1].axhline(config.PAPER_TARGET_METRICS["classification_f1"],
                        color="r", linestyle="--", label="Paper target")
        axes[1].set_title("Classification F1 (%)")
        axes[1].legend(); axes[1].grid(True, alpha=0.3)

        axes[2].plot(self.history["val_seg_iou"],  label="Val Seg IoU")
        axes[2].plot(self.history["val_seg_dice"], label="Val Seg Dice")
        axes[2].axhline(config.PAPER_TARGET_METRICS["segmentation_dice"],
                        color="r", linestyle="--", label="Paper Dice target")
        axes[2].set_title("Segmentation (%)")
        axes[2].legend(); axes[2].grid(True, alpha=0.3)

        axes[3].plot(self.history["lr"], label="LR")
        axes[3].set_title("Learning Rate")
        axes[3].set_yscale("log")
        axes[3].legend(); axes[3].grid(True, alpha=0.3)

        plt.tight_layout()
        path = config.RESULTS_DIR / f"training_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"\n[OK] Training plot saved: {path}")


# ---------------------------------------------------------------------------
# Checkpoint lookup
# ---------------------------------------------------------------------------

def find_latest_checkpoint():
    latest = config.MODELS_DIR / "latest_checkpoint.pt"
    if latest.exists():
        return latest
    files = sorted(
        config.MODELS_DIR.glob("checkpoint_epoch_*.pt"),
        key=lambda p: int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else 0,
    )
    return files[-1] if files else None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _require_step3_manifest(eval_only: bool = False, resume: bool = False):
    if os.environ.get("STEP5C_PROTOCOL") == "1":
        if os.environ.get("STEP3_REQUIRE_V3") == "1":
            raise SystemExit("Stopping. The protocol run must not request the v3 split.")
        seed = int(os.environ.get("STEP3_SEED", "42"))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        manifest = Path(config.SPLIT_MANIFEST_DIR).resolve()
        assignment = json.loads((manifest / "assignment.json").read_text(encoding="utf-8"))
        print(f"SPLIT MANIFEST {manifest}")
        print(f"SPLIT SEED {assignment['seed']}")
        if manifest.name != "split_manifests_mdpi_protocol" or int(assignment["seed"]) != 42:
            raise SystemExit(f"Stopping. This run loaded {manifest} seed {assignment.get('seed')}.")
        best = config.MODELS_DIR / f"{config.MODEL_NAME}_best.pt"
        predictions = config.RESULTS_DIR / "predictions.csv"
        if eval_only:
            if predictions.exists():
                raise SystemExit(f"Stopping. Test predictions already exist at {predictions}")
            if not best.exists():
                raise SystemExit(f"Stopping. No checkpoint to score at {best}")
            return
        if best.exists() or predictions.exists():
            latest = config.MODELS_DIR / "latest_checkpoint.pt"
            if resume and latest.exists() and not predictions.exists():
                print(f"Resuming an unfinished protocol run. Existing best stays unless a later epoch is better: {best}")
                return
            raise SystemExit(f"Stopping. Refusing to overwrite {best}")
        return
    if os.environ.get("STEP3_REQUIRE_V3") != "1":
        return
    seed = int(os.environ.get("STEP3_SEED", "42"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    manifest = Path(config.SPLIT_MANIFEST_DIR).resolve()
    assignment = json.loads((manifest / "assignment.json").read_text(encoding="utf-8"))
    print(f"SPLIT MANIFEST {manifest}")
    print(f"SPLIT SEED {assignment['seed']}")
    if manifest.name != "split_manifests_grouped_v3" or int(assignment["seed"]) != 776:
        raise SystemExit(f"Stopping. This run loaded {manifest} seed {assignment.get('seed')}.")
    best = config.MODELS_DIR / f"{config.MODEL_NAME}_best.pt"
    predictions = config.RESULTS_DIR / "predictions.csv"
    if eval_only:
        if predictions.exists():
            raise SystemExit(f"Stopping. Test predictions already exist at {predictions}")
        if not best.exists():
            raise SystemExit(f"Stopping. No checkpoint to score at {best}")
        return
    if best.exists() or predictions.exists():
        latest = config.MODELS_DIR / "latest_checkpoint.pt"
        if resume and latest.exists() and not predictions.exists():
            print(f"Resuming an unfinished run. Existing best stays unless a later epoch is better: {best}")
            return
        raise SystemExit(f"Stopping. Refusing to overwrite {best}")


def main():
    local_rank, world_size = _setup_distributed()
    parser = argparse.ArgumentParser(description="Pavement Crack Multi-Task Training")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--init-weights", type=str, default=None,
                        help="Load model weights only, then fine-tune with a new optimiser")
    parser.add_argument("--eval-only", action="store_true",
                        help="Score the saved checkpoint on test once")
    parser.add_argument("--val-only", action="store_true",
                        help="Score the loaded checkpoint on validation and do not touch the test set")
    args = parser.parse_args()

    if os.environ.get("PHASE_A_FP32") == "1":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    if _is_main():
        _require_step3_manifest(eval_only=args.eval_only, resume=args.resume)
        print("=" * 60)
        print("PAVEMENT CRACK DETECTION - MULTI-TASK PAPER REPRODUCTION")
        print("=" * 60)
        print(f"  Device:       {config.DEVICE}")
        print(f"  GPUs:         {world_size}")
        print(f"  Model:        {config.MODEL_NAME}")
        print(f"  Datasets:     {config.DATASET_NAMES}")
        print(f"  LR:           {config.LEARNING_RATE}")
        print(f"  Batch size:   {config.BATCH_SIZE} per GPU")
        print(f"  Epochs:       {config.NUM_EPOCHS}")
        print(f"  Image size:   {config.IMAGE_SIZE}x{config.IMAGE_SIZE}")
        if os.environ.get("STEP3_PHASE_A") == "1":
            print("  AMP:          off")
            print(f"  Warmup:       {config.WARMUP_EPOCHS}")
            print(f"  Grad clip:    {config.GRAD_CLIP_NORM}")

    if _is_main():
        print("\n[1] Loading data...")
    train_loader, val_loader, test_loader, class_weights = get_data_loaders(config.BATCH_SIZE)
    if train_loader is None:
        print("[FAIL] Failed to load data!")
        return

    if _is_main():
        print("\n[2] Building model...")
    if getattr(config, "CRACK_SCAN", False):
        from model_crack_scan import CrackScanModel
        model = CrackScanModel(
            num_classes=config.NUM_CLASSES, pretrained=True
        ).to(config.DEVICE)
        if _is_main():
            print("  Architecture: crack-direction scan (row, column, diagonal) + 3-class head")
    elif getattr(config, "SEGFORMER", False):
        from model_segformer import SegFormerCrackModel
        model = SegFormerCrackModel(
            num_classes=config.NUM_CLASSES, pretrained=True
        ).to(config.DEVICE)
        if _is_main():
            if getattr(config, "SEGFORMER_DIR", False):
                label = "direction mix + orientation type head"
                if getattr(config, "SEGFORMER_CA", False):
                    label += " + coordinate attention + centerline loss"
            elif getattr(config, "SEGFORMER_CA", False):
                label = "coordinate attention + centerline loss"
            else:
                label = "mask decoder + 3-class head"
            backbone = os.environ.get("SEGFORMER_BACKBONE", "nvidia/mit-b2")
            print(f"  Architecture: SegFormer {backbone} ({label})")
    elif getattr(config, "CONSOLIDATED_MODEL", False):
        from model_phase_b import ConsolidatedCrackModel
        model = ConsolidatedCrackModel(
            num_classes=config.NUM_CLASSES, pretrained=True
        ).to(config.DEVICE)
        if _is_main():
            print("  Architecture: one network (backbone + type + boxes + CTAG mask)")
    else:
        model = CrackDetectionModel(num_classes=config.NUM_CLASSES).to(config.DEVICE)

    if args.init_weights:
        if not Path(args.init_weights).exists():
            print(f"[FAIL] Weight file not found: {args.init_weights}")
            return
        if _is_main():
            print(f"\n[INIT] Loading weights {args.init_weights}")
        ckpt = torch.load(args.init_weights, map_location=config.DEVICE)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        strict = not (
            getattr(config, "SEGFORMER_CA", False) or getattr(config, "SEGFORMER_DIR", False)
        )
        missing, unexpected = model.load_state_dict(state, strict=strict)
        if _is_main():
            print("  [OK] Weights loaded. Optimiser starts at the fine-tune learning rate.")
            if not strict:
                print(f"  New layers left untrained: {len(missing)}. Extra checkpoint keys: {len(unexpected)}.")

    if world_size > 1:
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
            broadcast_buffers=False,
        )
        if _is_main():
            print(f"  Distributed across {world_size} GPUs")
    if _is_main():
        print(f"  Parameters: {count_parameters(_raw_model(model)):,}")

    if _is_main():
        print("\n[3] Initialising trainer...")
    trainer = Trainer(model, train_loader, val_loader, test_loader, class_weights=class_weights)

    start_epoch = 0
    if args.init_weights:
        start_epoch = 0
    elif args.checkpoint:
        if Path(args.checkpoint).exists():
            start_epoch = trainer.load_checkpoint(args.checkpoint)
        else:
            print(f"[FAIL] Checkpoint not found: {args.checkpoint}")
            return
    elif args.resume:
        ckpt_path = find_latest_checkpoint()
        if ckpt_path:
            start_epoch = trainer.load_checkpoint(str(ckpt_path))
        elif _is_main():
            print("[FAIL] No checkpoint found. Starting from scratch...")

    if args.val_only:
        if not args.init_weights:
            print("[FAIL] --val-only needs --init-weights")
            return
        state = torch.load(args.init_weights, map_location=config.DEVICE)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        _raw_model(model).load_state_dict(state)
        metrics = trainer._run_epoch(trainer.val_loader, train_mode=False)
        payload = {
            "checkpoint": args.init_weights,
            "val_macro_f1": metrics["f1"],
            "val_dice": metrics["seg_dice"],
            "val_rdd_macro_f1": metrics["rdd_f1"],
            "val_rcd_dice": metrics["rcd_dice"],
            "val_real_masks": metrics["seg_n"],
        }
        path = config.RESULTS_DIR / "validation_slices.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        print(f"wrote {path}")
        return

    if args.eval_only:
        best_path = config.MODELS_DIR / f"{config.MODEL_NAME}_best.pt"
        state = torch.load(best_path, map_location=config.DEVICE)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        _raw_model(model).load_state_dict(state)
        summary_path = config.RESULTS_DIR / "validation_summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            trainer.seg_threshold = float(summary["seg_threshold_from_validation"])
        elif getattr(config, "TUNE_SEG_THRESHOLD", True):
            trainer.tune_seg_threshold(trainer.val_loader)
        if _is_main():
            print("\n[4] Scoring the saved checkpoint on test once...")
            trainer._evaluate_test()
        return

    if _is_main():
        print("\n[4] Training...")
    history = trainer.train(start_epoch=start_epoch)

    if _is_main():
        print("\n[5] Saving plots and history...")
        trainer.plot_results()
        hist_path = config.RESULTS_DIR / f"training_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(hist_path, "w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)
        print(f"[OK] History saved: {hist_path}")
        print("\n" + "=" * 60)
        print("ALL DONE - check results/ directory for outputs")
        print("=" * 60)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
