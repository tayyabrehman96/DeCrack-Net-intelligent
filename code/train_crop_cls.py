"""Crack-crop type classifier.

The image is cropped to the annotated crack, then a pretrained ConvNeXt
classifies alligator, longitudinal, or transverse. Augmentation keeps the
crack axis: flips and a small tilt only, never a quarter turn. The test
split is scored once, after the best validation checkpoint is chosen.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

os.environ.setdefault("JOURNAL_FRESH", "1")

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

import config
from data_loader import collect_multitask_samples, resolve_source_splits

CROP_SIZE = 384
EPOCHS = 24
BATCH = int(os.environ.get("CROP_BATCH", "8"))
ACCUM = int(os.environ.get("CROP_ACCUM", "1"))
TIMM_NAME = os.environ.get("CROP_TIMM", "convnext_tiny")
SEED = config.SPLIT_SEED
OUT_DIR = config.MODELS_DIR / "crop_cls"
RESULT_DIR = config.RESULTS_DIR / "crop_cls"
BEST_PATH = OUT_DIR / os.environ.get("CROP_BEST_NAME", "convnext_tiny_crop_best.pt")
RESULT_NAME = os.environ.get("CROP_RESULT_NAME", "crop_cls_test.json")


def _region(sample: dict) -> tuple[float, float, float, float]:
    mask = np.asarray(sample["seg_mask"])
    height, width = mask.shape[:2]
    if sample.get("seg_supervised"):
        ys, xs = np.where(mask > 0.5)
        if len(xs) >= 8:
            return float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1
    boxes = sample.get("boxes_xyxy") or []
    if boxes:
        x0 = min(float(b[0]) for b in boxes)
        y0 = min(float(b[1]) for b in boxes)
        x1 = max(float(b[2]) for b in boxes)
        y1 = max(float(b[3]) for b in boxes)
        return x0, y0, x1, y1
    return 0.0, 0.0, float(width), float(height)


def _crop(image: Image.Image, box, augment: bool) -> Image.Image:
    width, height = image.size
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0, 16.0) * (random.uniform(1.15, 1.7) if augment else 1.45)
    cx = (x0 + x1) / 2 + (random.uniform(-0.08, 0.08) * side if augment else 0.0)
    cy = (y0 + y1) / 2 + (random.uniform(-0.08, 0.08) * side if augment else 0.0)
    left = int(round(cx - side / 2))
    top = int(round(cy - side / 2))
    right = int(round(left + side))
    bottom = int(round(top + side))
    pad_l, pad_t = max(0, -left), max(0, -top)
    pad_r, pad_b = max(0, right - width), max(0, bottom - height)
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    crop = image.crop((left, top, right, bottom))
    if pad_l or pad_t or pad_r or pad_b:
        canvas = Image.new("RGB", (crop.width + pad_l + pad_r, crop.height + pad_t + pad_b))
        canvas.paste(crop, (pad_l, pad_t))
        crop = canvas
    if augment and random.random() < 0.5:
        crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if augment and random.random() < 0.5:
        crop = crop.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if augment:
        crop = crop.rotate(random.uniform(-8, 8), resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
    return crop.resize((CROP_SIZE, CROP_SIZE), Image.Resampling.BILINEAR)


def _region_from_mask(mask) -> tuple[float, float, float, float]:
    array = np.asarray(mask)
    height, width = array.shape[:2]
    ys, xs = np.where(array > 0.5)
    if len(xs) >= 8:
        return float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1
    return 0.0, 0.0, float(width), float(height)


def attach_predicted_masks(samples, checkpoint: str, image_size: int = 512, variant: str = "direction"):
    """Crop source for a test row: the SegFormer mask, not the annotation.

    `variant` is segformer, ca, or direction, and must match the checkpoint.
    Ground-truth masks on the samples are left unchanged for the oracle row.
    """
    config.SEGFORMER = True
    config.SEGFORMER_CA = variant in ("ca", "direction")
    config.SEGFORMER_DIR = variant == "direction"
    from model_segformer import SegFormerCrackModel

    device = config.DEVICE
    model = SegFormerCrackModel(pretrained=False).to(device)
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state)
    model.eval()
    normalise = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(config.NORMALIZE_MEAN, config.NORMALIZE_STD),
    ])
    copies = []
    with torch.no_grad():
        for sample in samples:
            if sample.get("seg_only"):
                continue
            with Image.open(sample["image_path"]) as handle:
                image = handle.convert("RGB")
            width, height = image.size
            batch = normalise(image).unsqueeze(0).to(device)
            logits = model(batch)["seg_logits"]
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            mask = np.array(
                Image.fromarray((prob > 0.5).astype(np.uint8) * 255).resize(
                    (width, height), Image.Resampling.NEAREST
                )
            ) > 0
            copied = dict(sample)
            copied["pred_mask"] = mask
            copied["crop_source"] = "predicted"
            copies.append(copied)
    return copies


class CropDataset(Dataset):
    def __init__(self, samples, augment: bool, crop_source: str = "oracle"):
        self.samples = [s for s in samples if not s.get("seg_only", False)]
        self.augment = augment
        self.crop_source = crop_source
        self.color = transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.1)
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(config.NORMALIZE_MEAN, config.NORMALIZE_STD),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(sample["image_path"]) as handle:
            image = handle.convert("RGB")
        if self.crop_source == "predicted":
            box = _region_from_mask(sample["pred_mask"])
        else:
            box = _region(sample)
        crop = _crop(image, box, self.augment)
        if self.augment:
            crop = self.color(crop)
        multi = sample.get("multi_label", [0, 0, 0])
        return self.to_tensor(crop), int(sample["class_label"]), torch.tensor(multi, dtype=torch.float32)


def _loader(samples, augment, weights=None, crop_source: str = "oracle"):
    dataset = CropDataset(samples, augment, crop_source=crop_source)
    sampler = None
    shuffle = False
    if weights is not None:
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=BATCH,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def _evaluate(model, loader):
    model.eval()
    truth, pred, multi = [], [], []
    for images, labels, multi_label in loader:
        images = images.to(config.DEVICE, non_blocking=True)
        logits = model(images)
        pred.extend(logits.argmax(dim=1).cpu().tolist())
        truth.extend(labels.tolist())
        multi.extend(multi_label.tolist())
    f1 = f1_score(truth, pred, average="macro", zero_division=0) * 100
    per = f1_score(truth, pred, average=None, labels=[0, 1, 2], zero_division=0) * 100
    return f1, per, truth, pred, multi


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    samples = collect_multitask_samples()
    train_s, val_s, test_s = resolve_source_splits(samples)
    print(f"Typed images  train {len(train_s)}  val {len(val_s)}  test {len(test_s)}")

    labels = np.array([s["class_label"] for s in train_s])
    counts = np.bincount(labels, minlength=3).astype(np.float64)
    # Square-root balance. Full inverse-frequency made every image look transverse.
    class_w = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    class_w = class_w / class_w.mean()
    sample_w = class_w[labels]
    print("Class weights alligator, longitudinal, transverse:", [round(float(v), 3) for v in class_w])

    train_loader = _loader(train_s, True, torch.tensor(sample_w, dtype=torch.double))
    val_loader = _loader(val_s, False)
    test_loader = _loader(test_s, False)

    print(f"Crop model {TIMM_NAME}  batch {BATCH}  accum {ACCUM}  -> {BEST_PATH}")
    model = timm.create_model(TIMM_NAME, pretrained=True, num_classes=3).to(config.DEVICE)
    head, backbone = [], []
    for name, param in model.named_parameters():
        (head if "head" in name else backbone).append(param)
    probe = CropDataset(train_s[:8], False)
    probe_means = []
    probe_labels = []
    for index in range(len(probe)):
        image, label, _multi = probe[index]
        probe_means.append(round(float(image.mean()), 3))
        probe_labels.append(label)
    print(f"Crop check means={probe_means} labels={probe_labels}")

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone, "lr": 1e-5},
            {"params": head, "lr": 1e-4},
        ],
        weight_decay=0.05,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_w = torch.tensor(class_w, dtype=torch.float32, device=config.DEVICE)

    best_f1 = -1.0
    best_epoch = -1
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        seen = 0
        optimizer.zero_grad(set_to_none=True)
        for step, (images, labels_b, _multi) in enumerate(train_loader):
            images = images.to(config.DEVICE, non_blocking=True)
            labels_b = labels_b.to(config.DEVICE, non_blocking=True)
            loss = F.cross_entropy(model(images), labels_b, weight=loss_w)
            (loss / ACCUM).backward()
            if (step + 1) % ACCUM == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            total += float(loss.item()) * labels_b.shape[0]
            seen += labels_b.shape[0]
        if seen and (step + 1) % ACCUM != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        val_f1, val_per, _, _, _ = _evaluate(model, val_loader)
        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}]  loss={total / max(seen, 1):.4f}  "
            f"val F1={val_f1:.2f}  "
            f"alli={val_per[0]:.1f} long={val_per[1]:.1f} trans={val_per[2]:.1f}"
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch + 1
            torch.save({"model": model.state_dict(), "epoch": best_epoch, "val_f1": best_f1}, BEST_PATH)
            print(f"  [OK] Best crop classifier: {BEST_PATH}  val F1={best_f1:.2f}")

    state = torch.load(BEST_PATH, map_location=config.DEVICE)
    model.load_state_dict(state["model"])
    test_f1, test_per, truth, pred, test_multi = _evaluate(model, test_loader)
    report = classification_report(
        truth, pred, target_names=config.CLASS_NAMES, digits=3, zero_division=0
    )
    matrix = confusion_matrix(truth, pred, labels=[0, 1, 2]).tolist()
    print("\nHeld-out test, scored once")
    print(f"Best validation epoch {best_epoch}  val F1={best_f1:.2f}")
    rows = [{
        "name": "oracle",
        "crop_source": "ground_truth",
        "test_macro_f1": test_f1,
        "test_per_class_f1": test_per.round(4).tolist(),
        "confusion": matrix,
        "report": report,
    }]
    mask_checkpoint = os.environ.get("CROP_MASK_CHECKPOINT", "").strip()
    if mask_checkpoint:
        predicted_samples = attach_predicted_masks(
            test_s,
            mask_checkpoint,
            image_size=int(os.environ.get("CROP_MASK_SIZE", "512")),
            variant=os.environ.get("CROP_MASK_VARIANT", "direction"),
        )
        predicted_loader = _loader(predicted_samples, False, crop_source="predicted")
        pred_f1, pred_per, pred_truth, pred_hat, pred_multi = _evaluate(model, predicted_loader)
        pred_report = classification_report(
            pred_truth, pred_hat, target_names=config.CLASS_NAMES, digits=3, zero_division=0
        )
        pred_matrix = confusion_matrix(pred_truth, pred_hat, labels=[0, 1, 2]).tolist()
        rows.append({
            "name": "predicted",
            "crop_source": "segformer_mask",
            "checkpoint": mask_checkpoint,
            "test_macro_f1": pred_f1,
            "test_per_class_f1": pred_per.round(4).tolist(),
            "confusion": pred_matrix,
            "report": pred_report,
        })
        print(presence_line(pred_multi, pred_hat))
        print(f"Predicted-crop test macro F1={pred_f1:.2f}  per class {pred_per.round(2).tolist()}")
        print(pred_report)
    from presence import presence_line
    print(presence_line(test_multi, pred))
    print(f"Oracle test macro F1={test_f1:.2f}  per class {test_per.round(2).tolist()}")
    print(report)
    print("Confusion", matrix)
    payload = {
        "best_epoch": best_epoch,
        "val_macro_f1": best_f1,
        "test_macro_f1": test_f1,
        "test_per_class_f1": test_per.round(4).tolist(),
        "confusion": matrix,
        "report": report,
        "rows": rows,
    }
    out_name = "crop_cls_predicted_oracle.json" if mask_checkpoint else RESULT_NAME
    out = RESULT_DIR / out_name
    if out.exists():
        raise RuntimeError(f"Refusing to overwrite {out}")
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
