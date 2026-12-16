"""TRACE-Pave v2 inference: YOLO11-s for type and boxes, SegFormer-B2 for the mask.

The type is the class of the highest YOLO box at confidence 0.001.
A box is drawn only when its confidence is at least 0.25.
The mask is SegFormer-B2 at 512 px, ImageNet normalization, threshold 0.45.
If the top box is missing or below 0.25 and the mask finds no crack, the
reading is "no crack".
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

import config
from geometry_pci import analyze_mask
from maintenance_rules import recommend

CODE = Path(__file__).resolve().parents[1] / "code"


CLASS_NAMES = ["alligator", "longitudinal", "transverse"]


class JournalEngine:
    def __init__(self):
        self.device = config.DEVICE
        self.mm_per_pixel = config.MM_PER_PIXEL
        self.seg_threshold = config.MASK_THRESHOLD
        self.class_names = CLASS_NAMES
        self._load_segformer()
        from ultralytics import YOLO

        self.yolo = YOLO(str(config.YOLO_WEIGHT))
        self.transform = T.Compose([
            T.Resize((config.SEG_SIZE, config.SEG_SIZE)),
            T.ToTensor(),
            T.Normalize(mean=config.NORMALIZE_MEAN, std=config.NORMALIZE_STD),
        ])

    def _load_segformer(self) -> None:
        import os

        os.environ["SEGFORMER_CONFIG"] = str(config.SEG_CONFIG)
        os.environ.pop("SEGFORMER_CA", None)
        os.environ.pop("SEGFORMER_DIR", None)
        saved = sys.modules.get("config")
        sys.path.insert(0, str(CODE))
        sys.modules.pop("config", None)
        sys.modules.pop("model_segformer", None)
        try:
            from model_segformer import SegFormerCrackModel

            model = SegFormerCrackModel(num_classes=3, pretrained=False)
        finally:
            if saved is not None:
                sys.modules["config"] = saved
        state = torch.load(config.SEG_WEIGHT, map_location="cpu", weights_only=False)
        model.load_state_dict(state, strict=True)
        self.segformer = model.to(self.device).eval()

    @torch.no_grad()
    def _mask(self, pil: Image.Image) -> np.ndarray:
        x = self.transform(pil).unsqueeze(0).to(self.device)
        logits = self.segformer(x)["seg_logits"]
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        small = (prob > self.seg_threshold).astype(np.uint8) * 255
        return np.array(Image.fromarray(small).resize(pil.size, Image.NEAREST))

    def _boxes(self, pil: Image.Image) -> list[dict]:
        bgr = np.array(pil)[:, :, ::-1]
        pred = self.yolo.predict(
            bgr,
            imgsz=config.YOLO_IMGSZ,
            conf=config.YOLO_CONF,
            verbose=False,
        )[0]
        boxes = []
        if pred.boxes is None or len(pred.boxes) == 0:
            return boxes
        for box in pred.boxes:
            cls_idx = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            boxes.append({
                "class_index": cls_idx,
                "class": CLASS_NAMES[cls_idx] if 0 <= cls_idx < 3 else str(cls_idx),
                "confidence": conf,
                "xyxy": [x1, y1, x2, y2],
            })
        boxes.sort(key=lambda b: b["confidence"], reverse=True)
        return boxes

    def predict(self, pil: Image.Image) -> dict:
        pil = pil.convert("RGB")
        orig_w, orig_h = pil.size
        mask = self._mask(pil)
        boxes = self._boxes(pil)
        geom = analyze_mask(mask, (orig_h, orig_w), self.mm_per_pixel)
        top = boxes[0] if boxes else None
        weak = top is None or top["confidence"] < config.DISPLAY_CONF
        if weak and not geom.get("crack_detected", False):
            cls_name = "no crack"
            cls_idx = -1
            cls_conf = 0.0
            maint = {
                "maintenance_action": "No treatment — no crack found",
                "urgency": "None",
                "time_window": "—",
            }
        elif top is None:
            cls_name = "unclassified"
            cls_idx = -1
            cls_conf = 0.0
            maint = {
                "maintenance_action": "Crack found — no YOLO box, type not assigned",
                "urgency": "Review",
                "time_window": "—",
            }
        else:
            cls_name = top["class"]
            cls_idx = top["class_index"]
            cls_conf = top["confidence"] * 100.0
            maint = recommend(cls_name, geom["severity_level"], geom["pci"], geom["severity_label"])
        shown = [
            b for b in boxes if b["confidence"] >= config.DISPLAY_CONF
        ]
        probs = {}
        if cls_idx >= 0:
            probs[cls_name] = round(cls_conf, 2)
        return {
            "classification": {
                "class": cls_name,
                "class_index": cls_idx,
                "confidence_pct": round(cls_conf, 2),
                "accuracy_note": "confidence is the highest YOLO box; other classes are not scored",
                "probabilities_pct": probs,
            },
            "segmentation": {
                "threshold": self.seg_threshold,
                "coverage_pct": geom["coverage_pct"],
                "mask": mask,
            },
            "geometry": geom,
            "maintenance": maint,
            "boxes": shown,
            "image_size": {"width": orig_w, "height": orig_h},
        }
