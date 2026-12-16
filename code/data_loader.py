"""
Data loading for paper reproduction (Ashraf et al. 2024).

Datasets used (Table 1):
  RCD-IIUM  - 2210 images, all used (primary; download on Linux server)
  RDD2020   - 26,336 available, max 2000 used
  CRACK500  - 500 images, all used

Augmentations (Section 3.1):
  • Controlled rotation ±10° (Eq.1)
  • Random cropping (Eq.1, bullet 2)
  • Gaussian noise injection (Eq.2, σ=0.05)
  • Contrast adjustment via ColorJitter (Eq.3)
  • Horizontal flip

Outputs per sample:
  image         - [3, H, W] float tensor, ImageNet-normalised
  class_label   - int (0=alligator, 1=longitudinal, 2=transverse)
  boxes         - [N, 4] float tensor (xyxy pixel coords at IMAGE_SIZE scale)
  box_labels    - [N] int tensor (class index per box)
  seg_mask      - [1, H, W] float tensor in [0, 1]
"""

from pathlib import Path
import json
import os
import random
import re
import xml.etree.ElementTree as ET

import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF

import config

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# RDD YOLO category mapping (D00=longitudinal, D10=transverse, D20=alligator)
YOLO_CLASS_TO_NAME = {
    0: "longitudinal",
    1: "transverse",
    2: "alligator",
}
# RCD-IIUM Roboflow export uses its own ordering (verify against data.yaml if available)
RCD_YOLO_CLASS_TO_NAME = {
    0: "alligator",
    1: "longitudinal",
    2: "transverse",
}
NAME_TO_CLASS = {name: idx for idx, name in enumerate(config.CLASS_NAMES)}
_ROBOFLOW_MARK = re.compile(r"_(?:jpg|jpeg|png)\.rf\.", re.IGNORECASE)
_FRAME_STEM = re.compile(r"^frame(\d+)$", re.IGNORECASE)
_PHASH_MATRIX = None


# ---------------------------------------------------------------------------
# Annotation helpers
# ---------------------------------------------------------------------------

def _class_name_from_token(token: str):
    t = token.lower().strip()
    if t in ("d20", "alligator", "fatigue", "alligatora", "alligator crack"):
        return "alligator"
    if t in ("d00", "longitudinal", "long", "longitudinal crack"):
        return "longitudinal"
    if t in ("d10", "transverse", "trans", "lateral", "transverse crack"):
        return "transverse"
    return None


def _dataset_key(path) -> str:
    text = str(path).lower()
    if "rdd" in text:
        return "rdd"
    if "rcd" in text or "iium" in text:
        return "rcd"
    return "default"


def _class_name_from_id(cls_id: int, path) -> str | None:
    key = _dataset_key(path)
    if key == "rdd":
        return YOLO_CLASS_TO_NAME.get(cls_id)
    if key == "rcd":
        return RCD_YOLO_CLASS_TO_NAME.get(cls_id)
    # Unknown datasets (e.g. crack_500 where class 0="crack" ≠ "longitudinal"):
    # return None to force path-based inference or skip - never silently mislabel.
    return None


def _infer_class_from_path(path) -> str | None:
    text = str(path).lower()
    hits = []
    for token in ("alligator", "d20", "fatigue"):
        if token in text:
            hits.append("alligator")
            break
    for token in ("longitudinal", "d00"):
        if token in text:
            hits.append("longitudinal")
            break
    for token in ("transverse", "d10", "trans", "lateral"):
        if token in text:
            hits.append("transverse")
            break
    hits = list(set(hits))
    return hits[0] if len(hits) == 1 else None


def _coords_are_normalized(values) -> bool:
    return bool(values) and max(values) <= 1.5


def _box_area(box) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def _polygon_area(polygon) -> float:
    area = 0.0
    for index, (x_coord, y_coord) in enumerate(polygon):
        next_x, next_y = polygon[(index + 1) % len(polygon)]
        area += x_coord * next_y - next_x * y_coord
    return abs(area) * 0.5


def _polygon_to_xyxy(polygon, width, height):
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return [
        max(0.0, min(xs)), max(0.0, min(ys)),
        min(float(width - 1), max(xs)), min(float(height - 1), max(ys)),
    ]


def _yolo_row_to_target(row, width, height):
    cls_id = int(row["class_id"])
    if row["type"] == "bbox":
        cx, cy, bw, bh = row["values"]
        x1 = max(0.0, (cx - bw / 2.0) * width)
        y1 = max(0.0, (cy - bh / 2.0) * height)
        x2 = min(float(width - 1), (cx + bw / 2.0) * width)
        y2 = min(float(height - 1), (cy + bh / 2.0) * height)
        return [x1, y1, x2, y2], cls_id, None

    values = row["values"]
    polygon = []
    normalized = _coords_are_normalized(values)
    for idx in range(0, len(values) - 1, 2):
        x = values[idx] * width if normalized else values[idx]
        y = values[idx + 1] * height if normalized else values[idx + 1]
        polygon.append((float(x), float(y)))
    if len(polygon) < 3:
        return None, cls_id, None
    return _polygon_to_xyxy(polygon, width, height), cls_id, polygon


def _find_label_path(img_path: Path):
    """
    Locate the YOLO .txt label for an image, handling two layouts:
      1. Flat  : image.jpg  ->  image.txt  (same directory)
      2. YOLO  : .../images/foo.jpg  ->  .../labels/foo.txt  (sibling folder)
    """
    # Layout 1 - same directory
    sibling = img_path.with_suffix(".txt")
    if sibling.exists():
        return sibling
    # Layout 2 - images/ -> labels/
    parts = img_path.parts
    try:
        idx = [p.lower() for p in parts].index("images")
        before = parts[:idx]
        after  = parts[idx + 1:]
        if before:
            label = Path(*before) / "labels" / Path(*after) if after else None
            if label is not None:
                label = label.with_suffix(".txt")
                if label.exists():
                    return label
    except ValueError:
        pass
    return None


def _parse_yolo_annotation(txt_path):
    rows = []
    try:
        lines = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return rows
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            values = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if len(values) == 4:
            rows.append({"class_id": cls_id, "type": "bbox", "values": values})
        elif len(values) >= 6 and len(values) % 2 == 0:
            rows.append({"class_id": cls_id, "type": "polygon", "values": values})
    return rows


def _build_rdd_txt_index(dataset_paths):
    """Index RDD label files by stem for fast annotation lookup."""
    index = {}
    n = 0
    for root in dataset_paths:
        root = Path(root)
        if "rdd" not in root.name.lower():
            continue
        for txt_path in root.rglob("*.txt"):
            rows = _parse_yolo_annotation(txt_path)
            if rows:
                index[txt_path.stem.lower()] = rows
                n += 1
    return index, n


def _parse_xml_annotation(xml_path):
    boxes = []
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError:
        return boxes
    for obj in root.findall(".//object"):
        name_node = obj.find("name")
        bnd = obj.find("bndbox")
        if name_node is None or bnd is None or not name_node.text:
            continue
        cls_name = _class_name_from_token(name_node.text)
        if cls_name is None:
            continue
        try:
            xmin = float(bnd.find("xmin").text)
            ymin = float(bnd.find("ymin").text)
            xmax = float(bnd.find("xmax").text)
            ymax = float(bnd.find("ymax").text)
        except (TypeError, ValueError, AttributeError):
            continue
        boxes.append(([xmin, ymin, xmax, ymax], NAME_TO_CLASS[cls_name]))
    return boxes


def _build_segmentation_mask(width, height, boxes_xyxy, polygons=None):
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for polygon in (polygons or []):
        if len(polygon) >= 3:
            draw.polygon(polygon, fill=255)
    if not polygons:
        for x1, y1, x2, y2 in boxes_xyxy:
            draw.rectangle([x1, y1, x2, y2], fill=255)
    return np.array(mask, dtype=np.uint8) / 255.0


# ---------------------------------------------------------------------------
# Transforms - paper augmentation pipeline (Section 3.1)
# ---------------------------------------------------------------------------

class GaussianNoise:
    """Gaussian noise injection (Eq.2, σ configurable)."""

    def __init__(self, sigma: float = 0.05):
        self.sigma = sigma

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return (tensor + torch.randn_like(tensor) * self.sigma).clamp(0.0, 1.0)


def _get_transforms(augment: bool = False):
    normalize = T.Normalize(config.NORMALIZE_MEAN, config.NORMALIZE_STD)
    aug_cfg = config.AUGMENTATION_CONFIG

    if augment:
        return T.Compose([
            # Random crop + resize (Section 3.1 - "random cropping")
            T.RandomResizedCrop(
                config.IMAGE_SIZE,
                scale=(aug_cfg["random_crop_scale_min"], 1.0),
                ratio=(0.9, 1.1),
            ),
            # Controlled rotation (Eq.1)
            T.RandomRotation(aug_cfg["rotation"]),
            # Horizontal flip
            T.RandomHorizontalFlip(0.5),
            # Contrast adjustment (Eq.3)
            T.ColorJitter(
                brightness=aug_cfg["brightness"],
                contrast=aug_cfg["contrast"],
            ),
            T.ToTensor(),
            # Gaussian noise injection (Eq.2)
            GaussianNoise(sigma=aug_cfg["gaussian_noise_sigma"]),
            normalize,
        ])

    return T.Compose([
        T.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        T.ToTensor(),
        normalize,
    ])


def _resize_boxes_xyxy(boxes_xyxy, src_w, src_h, dst_w, dst_h):
    if not boxes_xyxy:
        return []
    sx = float(dst_w) / max(float(src_w), 1.0)
    sy = float(dst_h) / max(float(src_h), 1.0)
    return [[b[0]*sx, b[1]*sy, b[2]*sx, b[3]*sy] for b in boxes_xyxy]


# ---------------------------------------------------------------------------
# Dataset collection
# ---------------------------------------------------------------------------

def _collect_images_per_dataset(dataset_paths):
    """
    Gather image paths grouped by dataset root.
    Enforces DATASET_MAX_IMAGES limits (e.g. RDD capped at 2000 per paper).
    Returns flat list of (img_path, dataset_root) pairs.
    """
    rng = random.Random(42)
    max_images = getattr(config, "DATASET_MAX_IMAGES", {})
    all_pairs = []

    for root in dataset_paths:
        root = Path(root)
        if not root.exists():
            continue
        imgs = sorted(
            (p for p in root.rglob("*")
             if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: p.as_posix().lower(),
        )
        dataset_name = root.name
        limit = max_images.get(dataset_name)
        total_found = len(imgs)
        # RDD is capped only after images without D00/D10/D20 boxes are removed.
        if dataset_name == "rdd_2022":
            print(
                f"  [{dataset_name}] {total_found} candidates; "
                f"cap {limit} applies after D00/D10/D20 filtering"
            )
        elif limit is not None and len(imgs) > limit:
            rng.shuffle(imgs)
            imgs = imgs[:limit]
            print(f"  [{dataset_name}] Capped at {limit} of {total_found} images")
        else:
            print(f"  [{dataset_name}] Using all {total_found} images")
        all_pairs.extend((p, root) for p in imgs)

    return all_pairs


def collect_multitask_samples():
    dataset_paths = getattr(config, "DATASET_PATHS", [config.DATASET_PATH])

    print("\n" + "=" * 60)
    print("LOADING MULTI-TASK DATASETS (paper: RCD-IIUM + CRACK500 + RDD2020)")
    print("=" * 60)

    present = [p for p in dataset_paths if Path(p).exists()]
    missing = [p for p in dataset_paths if not Path(p).exists()]
    if missing:
        print(f"WARNING - missing dataset folders (will be skipped): {missing}")
    if not present:
        raise FileNotFoundError(f"No dataset folders found in: {dataset_paths}")

    rdd_txt_index, rdd_txt_files = _build_rdd_txt_index(present)
    print(f"RDD YOLO label files indexed: {rdd_txt_files}")

    image_pairs = _collect_images_per_dataset(present)
    image_pairs = _limit_rdd_before_decode(image_pairs, rdd_txt_index)
    print(f"Total images after per-dataset caps: {len(image_pairs)}")

    samples = []
    skipped = 0
    xml_count = 0
    yolo_count = 0
    real_mask_count = 0
    proxy_mask_count = 0

    for img_path, dataset_root in image_pairs:
        class_name = _infer_class_from_path(img_path)

        label_path = _find_label_path(img_path)
        xml_path = img_path.with_suffix(".xml")
        yolo_rows = _parse_yolo_annotation(label_path) if label_path is not None else []
        if not yolo_rows:
            yolo_rows = rdd_txt_index.get(img_path.stem.lower(), [])
        xml_rows = _parse_xml_annotation(xml_path) if xml_path.exists() else []

        if yolo_rows:
            yolo_count += 1
        if xml_rows:
            xml_count += 1

        try:
            with Image.open(img_path) as img:
                width, height = img.size
        except Exception:
            skipped += 1
            continue

        boxes_xyxy, box_labels, polygons = [], [], []
        class_areas = [0.0, 0.0, 0.0]
        multi_label = [0, 0, 0]
        first_box_label = None
        if yolo_rows:
            for row in yolo_rows:
                box_xyxy, cls_id, polygon = _yolo_row_to_target(row, width, height)
                if box_xyxy is None:
                    continue
                cname = _class_name_from_id(cls_id, img_path)
                if cname in NAME_TO_CLASS:
                    cls_index = NAME_TO_CLASS[cname]
                    boxes_xyxy.append(box_xyxy)
                    box_labels.append(cls_index)
                    if polygon is not None:
                        polygons.append(polygon)
                    area = _polygon_area(polygon) if polygon is not None else _box_area(box_xyxy)
                    class_areas[cls_index] += area
                    multi_label[cls_index] = 1
                    if first_box_label is None:
                        first_box_label = cls_index
        elif xml_rows:
            for box_xyxy, cls_id in xml_rows:
                boxes_xyxy.append(box_xyxy)
                box_labels.append(cls_id)
                class_areas[int(cls_id)] += _box_area(box_xyxy)
                multi_label[int(cls_id)] = 1
                if first_box_label is None:
                    first_box_label = int(cls_id)

        dataset_name = _dataset_name(img_path)
        if dataset_name == "rdd_2022" and not box_labels:
            skipped += 1
            continue

        old_name = class_name
        if old_name is None and first_box_label is not None:
            old_name = config.CLASS_NAMES[int(first_box_label)]
        label_tied = False
        if sum(class_areas) > 0:
            largest = max(class_areas)
            winners = [index for index, area in enumerate(class_areas) if area == largest and area > 0]
            label_tied = len(winners) > 1
            class_name = config.CLASS_NAMES[winners[0]]
        if class_name is None:
            skipped += 1
            continue

        class_label = NAME_TO_CLASS[class_name]
        old_class_label = NAME_TO_CLASS[old_name] if old_name in NAME_TO_CLASS else class_label

        # Real segmentation mask (look for companion mask file in same dir or sibling mask dirs)
        real_mask = None
        _mask_candidates = []
        # Same directory variants
        for suffix in ("_mask.png", "_mask.jpg", "_label.png", "_seg.png", ".png"):
            _mask_candidates.append(img_path.with_name(img_path.stem + suffix))
        # Sibling mask/masks directory (CRACK500 layout: images/ -> mask/)
        for mask_dir_name in ("mask", "masks", "labels", "label"):
            parts = img_path.parts
            try:
                img_dir_idx = len(parts) - 1  # parent dir index
                parent = Path(*parts[:img_dir_idx])
                mask_dir = parent.parent / mask_dir_name
                if mask_dir.is_dir():
                    for suffix in (".png", ".jpg", "_mask.png"):
                        _mask_candidates.append(mask_dir / (img_path.stem + suffix))
            except (IndexError, ValueError):
                pass
        for candidate in _mask_candidates:
            if candidate.exists() and candidate != img_path:
                try:
                    with Image.open(candidate) as m:
                        real_mask = np.array(m.convert("L"), dtype=np.uint8) > 0
                    real_mask_count += 1
                    break
                except Exception:
                    pass

        # Determine segmentation supervision quality
        # Only train segmentation on real masks (polygon or pixel-level).
        # Proxy rectangle masks from bbox datasets (RDD) corrupt segmentation learning.
        has_real_mask = real_mask is not None
        if real_mask is None:
            if config.USE_BOX_PROXY_MASKS_IF_MISSING and boxes_xyxy:
                real_mask = _build_segmentation_mask(
                    width, height, boxes_xyxy, polygons=polygons
                ) > 0
                has_real_mask = bool(polygons)   # polygon = real; bare bbox = proxy
                if has_real_mask:
                    real_mask_count += 1
                else:
                    proxy_mask_count += 1
            else:
                real_mask = np.full(
                    (height, width), config.SEGMENTATION_EMPTY_MASK_VALUE, dtype=np.float32
                )

        samples.append({
            "image_path": str(img_path),
            "source_id": _source_id(img_path),
            "class_label": int(class_label),
            "old_class_label": int(old_class_label),
            "label_changed": int(old_class_label) != int(class_label),
            "label_tied": label_tied,
            "class_areas": class_areas,
            "multi_label": multi_label,
            "dataset": dataset_name,
            "boxes_xyxy": boxes_xyxy,
            "box_labels": box_labels,
            "seg_mask": real_mask.astype(np.float32),
            "orig_size": (width, height),
            "seg_only": False,
            "seg_supervised": has_real_mask,  # False = proxy rect -> skip seg loss
        })

    if not samples:
        raise RuntimeError("No valid samples collected. Check dataset paths and annotations.")

    samples = _cap_usable_rdd(samples)
    changed = sum(1 for s in samples if s.get("label_changed"))
    multi = sum(1 for s in samples if sum(s.get("multi_label", [])) > 1)
    print(f"Labels changed by largest-area rule: {changed}")
    print(f"Images with more than one crack type: {multi}")

    labels = np.array([s["class_label"] for s in samples])

    # Per-dataset class breakdown for debugging
    from collections import defaultdict
    dataset_class_counts: dict = defaultdict(lambda: defaultdict(int))
    for s in samples:
        ds = Path(s["image_path"]).parts
        # Find which configured dataset this image belongs to
        ds_name = "unknown"
        for dn in getattr(config, "DATASET_NAMES", []):
            if any(dn.lower() in p.lower() for p in ds):
                ds_name = dn
                break
        dataset_class_counts[ds_name][config.CLASS_NAMES[s["class_label"]]] += 1

    print(f"\nFound {len(samples)} valid samples ({skipped} skipped)")
    print(f"  YOLO annotations used: {yolo_count}")
    print(f"  XML annotations used:  {xml_count}")
    print(f"  Real masks (file+polygon): {real_mask_count}")
    print(f"  Proxy masks (bbox only):   {proxy_mask_count}")
    print("\nClass distribution (total):")
    for idx, name in enumerate(config.CLASS_NAMES):
        n = int((labels == idx).sum())
        bar = "█" * (n // 50)
        print(f"  {name:<14}: {n:>5}  {bar}")
    print("\nPer-dataset breakdown:")
    for ds_name in sorted(dataset_class_counts):
        counts = dataset_class_counts[ds_name]
        total_ds = sum(counts.values())
        detail = "  ".join(f"{k}:{v}" for k, v in sorted(counts.items()))
        print(f"  [{ds_name}] {total_ds} images  ->  {detail}")

    return samples


def _crack500_official_role(path: Path) -> str:
    """Official CRACK500 folder, or test/other. Test is never a training image."""
    parts = [part.lower() for part in Path(path).parts]
    if any("test" in part for part in parts):
        return "test"
    for name in ("traincrop", "traindata", "valcrop", "valdata"):
        if name in parts:
            return name
    return "other"


def collect_seg_only_samples(official_train_val_only: bool = False):
    """
    Load segmentation-only samples from SEG_ONLY_DATASET_PATHS (e.g. CRACK500).
    These have real binary masks but no reliable crack-type labels.
    They contribute to segmentation loss only - classification loss is zeroed out.
    """
    seg_paths = getattr(config, "SEG_ONLY_DATASET_PATHS", [])
    if not seg_paths:
        return []

    seg_samples = []
    skipped = real_found = proxy_found = 0
    excluded_test = 0
    excluded_other = 0

    for root in seg_paths:
        root = Path(root)
        if not root.exists():
            print(f"  [seg-only] {root.name}: not found, skipping")
            continue
        imgs = sorted(
            (p for p in root.rglob("*")
             if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: p.as_posix().lower(),
        )
        print(f"  [seg-only] {root.name}: {len(imgs)} images found")

        for img_path in imgs:
            if os.environ.get("STEP10_CRACK500_TEST") == "1":
                role = _crack500_official_role(img_path)
                if role != "test":
                    continue
            elif official_train_val_only:
                role = _crack500_official_role(img_path)
                if role == "test":
                    excluded_test += 1
                    continue
                if role == "other":
                    excluded_other += 1
                    continue
            else:
                role = ""
            try:
                with Image.open(img_path) as img:
                    width, height = img.size
            except Exception:
                skipped += 1
                continue

            # Find real mask (same dir or sibling mask/ dir)
            real_mask = None
            _mask_candidates = []
            for suffix in ("_mask.png", "_mask.jpg", "_label.png", "_seg.png", ".png"):
                _mask_candidates.append(img_path.with_name(img_path.stem + suffix))
            for mask_dir_name in ("mask", "masks", "labels", "label"):
                parts = img_path.parts
                img_dir_idx = len(parts) - 1
                parent = Path(*parts[:img_dir_idx])
                mask_dir = parent.parent / mask_dir_name
                if mask_dir.is_dir():
                    for suffix in (".png", ".jpg", "_mask.png"):
                        _mask_candidates.append(mask_dir / (img_path.stem + suffix))
            for candidate in _mask_candidates:
                if candidate.exists() and candidate != img_path:
                    try:
                        with Image.open(candidate) as m:
                            arr = np.array(m.convert("L"), dtype=np.uint8)
                            real_mask = (arr > 0).astype(np.float32)
                        real_found += 1
                        break
                    except Exception:
                        pass

            # Also check YOLO bbox as proxy mask if no real mask found
            if real_mask is None:
                label_path = _find_label_path(img_path)
                yolo_rows = _parse_yolo_annotation(label_path) if label_path else []
                if yolo_rows:
                    boxes_xyxy, polygons = [], []
                    for row in yolo_rows:
                        box_xyxy, cls_id, polygon = _yolo_row_to_target(row, width, height)
                        if box_xyxy:
                            boxes_xyxy.append(box_xyxy)
                            if polygon:
                                polygons.append(polygon)
                    if boxes_xyxy:
                        real_mask = _build_segmentation_mask(
                            width, height, boxes_xyxy, polygons=polygons
                        ).astype(np.float32)
                        proxy_found += 1

            if real_mask is None:
                skipped += 1
                continue

            # Use alligator (0) as dummy class - cls loss will be masked out in training
            seg_samples.append({
                "image_path": str(img_path),
                "source_id": _source_id(img_path),
                "class_label": 0,
                "boxes_xyxy": [],
                "box_labels": [],
                "seg_mask": real_mask,
                "orig_size": (width, height),
                "seg_only": True,
                "seg_supervised": True,   # real pixel masks - full seg supervision
                "dataset": "crack_500",
                "crack500_split": role,
            })

    print(f"\n[seg-only] Loaded {len(seg_samples)} samples "
          f"(real masks={real_found}, proxy={proxy_found}, skipped={skipped})")
    if official_train_val_only:
        print(
            "CRACK500 rule: training only; segmentation loss on; classification loss masked. "
            "Official train and val only (traindata, traincrop, valdata, valcrop). "
            "Official test is excluded (testdata, testcrop, and test-result files)."
        )
        print(f"CRACK500 official test files excluded: {excluded_test}")
        if excluded_other:
            raise RuntimeError(f"CRACK500 files outside the official train/val/test folders: {excluded_other}")
        by_folder = {}
        for sample in seg_samples:
            by_folder[sample["crack500_split"]] = by_folder.get(sample["crack500_split"], 0) + 1
        for name in ("traindata", "traincrop", "valdata", "valcrop"):
            print(f"CRACK500 {name} with a mask: {by_folder.get(name, 0)}")
    return seg_samples


def apply_paper_balanced_subset(samples):
    """
    Balance to paper's distribution (Table 2):
      alligator 3200, longitudinal 3600, transverse 3200 -> 10,000 total.

    When a class has fewer images than the target, all available samples are
    used (no oversampling) and a warning is printed.
    """
    if not getattr(config, "USE_PAPER_BALANCED_SUBSET", False):
        return samples

    rng = np.random.default_rng(getattr(config, "BALANCED_SUBSET_SEED", 42))
    labels = np.array([s["class_label"] for s in samples])
    selected = []

    print("\nApplying paper-style balanced subset (Table 2):")
    shortfall = False
    for class_idx, class_name in enumerate(config.CLASS_NAMES):
        target = config.PAPER_CLASS_COUNTS[class_name]
        indices = np.where(labels == class_idx)[0]
        available = len(indices)
        if available < target:
            shortfall = True
            # Oversample with replacement to reach target - augmentation provides visual diversity
            chosen = rng.choice(indices, size=target, replace=True)
            print(f"  ! {class_name}: oversampled {available} -> {target} (replace=True; augmentation varies them)")
        else:
            chosen = rng.choice(indices, size=target, replace=False)
            print(f"  [OK] {class_name}: selected {target} of {available}")
        selected.extend(chosen.tolist())
    if shortfall:
        print("  [NOTE] Some classes oversampled - training augmentation (rotation/noise/crop) provides visual diversity")

    selected = rng.permutation(selected)
    balanced = [samples[i] for i in selected]
    print(f"Balanced subset total: {len(balanced)} samples")
    return balanced


def _source_id(path: Path | str) -> str:
    """Stable source-image identity, independent of machine-specific root."""
    p = Path(path)
    try:
        return p.resolve().relative_to(Path(config.DATA_DIR).resolve()).as_posix().lower()
    except ValueError:
        return p.resolve().as_posix().lower()


def _dataset_name(path) -> str:
    parts = [piece.lower() for piece in Path(path).parts]
    names = list(getattr(config, "DATASET_NAMES", [])) + list(getattr(config, "SEG_ONLY_DATASET_NAMES", []))
    for name in names:
        if name.lower() in parts:
            return name
    return _dataset_key(path)


def _typed_yolo_rows(img_path: Path, rdd_txt_index) -> list:
    label_path = _find_label_path(img_path)
    rows = _parse_yolo_annotation(label_path) if label_path is not None else []
    if not rows:
        rows = rdd_txt_index.get(img_path.stem.lower(), [])
    return [
        row for row in rows
        if _class_name_from_id(int(row["class_id"]), img_path) in NAME_TO_CLASS
    ]


def _limit_rdd_before_decode(image_pairs, rdd_txt_index):
    """Drop RDD images with no D00/D10/D20 box, then keep 2,000, before masks are built."""
    limit = getattr(config, "DATASET_MAX_IMAGES", {}).get("rdd_2022")
    other = []
    usable = []
    for img_path, root in image_pairs:
        if Path(root).name != "rdd_2022":
            other.append((img_path, root))
            continue
        if _typed_yolo_rows(img_path, rdd_txt_index):
            usable.append((img_path, root))
    print(f"RDD images with D00/D10/D20 boxes: {len(usable)}")
    if limit and len(usable) > int(limit):
        usable = sorted(usable, key=lambda pair: pair[0].as_posix().lower())
        rng = random.Random(42)
        rng.shuffle(usable)
        usable = usable[: int(limit)]
        print(f"RDD cap after filtering: {len(usable)} usable images")
    return other + usable


def _cap_usable_rdd(samples):
    """Keep 2,000 RDD images that already have a D00, D10, or D20 box."""
    limit = getattr(config, "DATASET_MAX_IMAGES", {}).get("rdd_2022")
    if not limit:
        return samples
    rdd = [sample for sample in samples if sample.get("dataset") == "rdd_2022"]
    other = [sample for sample in samples if sample.get("dataset") != "rdd_2022"]
    print(f"RDD images with D00/D10/D20 boxes: {len(rdd)}")
    if len(rdd) > int(limit):
        ordered = sorted(rdd, key=lambda sample: sample["source_id"])
        rng = random.Random(42)
        rng.shuffle(ordered)
        rdd = ordered[: int(limit)]
        print(f"RDD cap after filtering: {len(rdd)} of the usable images")
    return other + rdd


def _original_stem(path: Path) -> str:
    stem = path.stem
    mark = _ROBOFLOW_MARK.search(stem)
    if mark:
        return stem[: mark.start()]
    return stem


def _rdd_country(source_id: str) -> str | None:
    text = str(source_id).lower()
    if "rdd" not in text:
        return None
    stem = Path(source_id).stem.lower()
    match = re.match(r"(.+?)_\d+$", stem)
    return match.group(1) if match else stem


def _base_group(path, block: int = 100) -> tuple[str, int | None]:
    """Group id beside the source id. The source id itself is not changed."""
    dataset = _dataset_name(path)
    original = _original_stem(Path(path))
    frame = _FRAME_STEM.match(original)
    if frame:
        number = int(frame.group(1))
        return f"{dataset}|frame|{number // block:05d}", number
    if "rdd" in dataset.lower():
        return f"{dataset}|{Path(path).stem.lower()}", None
    return f"{dataset}|{original.lower()}", None


def _dct_matrix(size: int) -> np.ndarray:
    positions = np.arange(size)
    grid = np.pi * (2 * positions.reshape(1, -1) + 1) * positions.reshape(-1, 1) / (2 * size)
    matrix = np.cos(grid)
    matrix[0] *= np.sqrt(1.0 / size)
    matrix[1:] *= np.sqrt(2.0 / size)
    return matrix


def _perceptual_hash(path: Path) -> int:
    """64-bit DCT hash. A Hamming distance of 6 or less is a near-duplicate."""
    global _PHASH_MATRIX
    if _PHASH_MATRIX is None:
        _PHASH_MATRIX = _dct_matrix(32)
    with Image.open(path) as handle:
        image = handle.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(image, dtype=np.float64)
    frequency = _PHASH_MATRIX @ pixels @ _PHASH_MATRIX.T
    low = frequency[:8, :8].reshape(-1)
    median = float(np.median(low[1:]))
    value = 0
    for bit in low > median:
        value = (value << 1) | int(bit)
    return value


def _link_first_image(reps: list[tuple[str, int]]) -> dict[str, str]:
    """Join a group to an earlier group's first image only. Do not chain through members."""
    parent = {name: name for name, _ in reps}
    for index, (name, value) in enumerate(reps):
        best = None
        best_dist = 99
        for other_name, other_value in reps[:index]:
            if parent[other_name] != other_name:
                continue
            distance = (value ^ other_value).bit_count()
            if distance <= 6 and (best is None or distance < best_dist or (distance == best_dist and other_name < best)):
                best = other_name
                best_dist = distance
        if best is not None:
            parent[name] = best
    return parent


def _assign_groups(samples) -> int:
    """Merge base groups whose images have perceptual-hash distance 6 or less."""
    parent = list(range(len(samples)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left, right = find(left), find(right)
        if left == right:
            return False
        parent[right] = left
        return True

    hashes = []
    base_ids = []
    for sample in samples:
        group_id, frame_number = _base_group(sample["image_path"])
        sample["base_group"] = group_id
        sample["frame_number"] = frame_number
        base_ids.append(group_id)
        hashes.append(_perceptual_hash(Path(sample["image_path"])))

    by_base = {}
    for index, group_id in enumerate(base_ids):
        by_base.setdefault(group_id, []).append(index)
    for indexes in by_base.values():
        head = indexes[0]
        for other in indexes[1:]:
            union(head, other)

    merges = 0
    hash_values = np.array(hashes, dtype=np.uint64)
    for start, value in enumerate(hash_values):
        rest = hash_values[start + 1 :]
        if rest.size == 0:
            continue
        distance = np.unpackbits((value ^ rest).view(np.uint8)).reshape(rest.size, -1).sum(axis=1)
        for offset in np.flatnonzero(distance <= 6):
            if union(start, start + 1 + int(offset)):
                merges += 1
    roots = {}
    for index, sample in enumerate(samples):
        root = find(index)
        roots.setdefault(root, []).append(sample["base_group"])
    root_name = {root: min(names) for root, names in roots.items()}
    for index, sample in enumerate(samples):
        sample["group_id"] = root_name[find(index)]
    return merges


def _group_records(samples):
    grouped = {}
    for sample in samples:
        grouped.setdefault(sample["group_id"], []).append(sample)
    records = []
    for group_id, members in grouped.items():
        areas = [0.0, 0.0, 0.0]
        for member in members:
            for index, area in enumerate(member.get("class_areas") or [0, 0, 0]):
                areas[index] += float(area)
        if sum(areas) > 0:
            largest = max(areas)
            winners = [index for index, area in enumerate(areas) if area == largest and area > 0]
        else:
            labels = [int(member["class_label"]) for member in members]
            winners = [max(set(labels), key=labels.count)]
        tied = len(winners) > 1 or any(member.get("label_tied") for member in members)
        records.append({
            "group_id": group_id,
            "class_label": int(winners[0]),
            "train_only": tied,
            "samples": members,
        })
    return records


def write_grouped_split(samples, manifest_dir: Path) -> dict:
    """70/15/15 by group. Writes a new folder and refuses to touch the old manifests."""
    manifest_dir = Path(manifest_dir)
    if manifest_dir.name == "split_manifests":
        raise RuntimeError(f"Refusing to overwrite the old split manifests: {manifest_dir}")
    merges = _assign_groups(samples)
    records = _group_records(samples)
    train_only = [record for record in records if record["train_only"]]
    splittable = [record for record in records if not record["train_only"]]
    labels = [record["class_label"] for record in splittable]
    seed = getattr(config, "SPLIT_SEED", 42)
    train_groups, test_groups = train_test_split(
        splittable, test_size=config.TEST_RATIO, random_state=seed, stratify=labels,
    )
    train_labels = [record["class_label"] for record in train_groups]
    train_groups, val_groups = train_test_split(
        train_groups,
        test_size=config.VAL_RATIO / (1.0 - config.TEST_RATIO),
        random_state=seed,
        stratify=train_labels,
    )
    train_groups = list(train_groups) + train_only

    def _images(groups):
        rows = []
        for group in groups:
            rows.extend(group["samples"])
        return rows

    train_s, val_s, test_s = _images(train_groups), _images(val_groups), _images(test_groups)
    train_frames = {
        (sample.get("dataset"), int(sample["frame_number"]))
        for sample in train_s
        if sample.get("frame_number") is not None
    }
    dropped = []

    def _keep(sample):
        number = sample.get("frame_number")
        if number is None:
            return True
        dataset = sample.get("dataset")
        if any(dataset == key[0] and abs(int(number) - key[1]) <= 30 for key in train_frames):
            dropped.append(sample)
            return False
        return True

    val_s = [sample for sample in val_s if _keep(sample)]
    test_s = [sample for sample in test_s if _keep(sample)]

    def _ids(rows, key):
        return {row[key] for row in rows}

    group_sets = [_ids(train_s, "group_id"), _ids(val_s, "group_id"), _ids(test_s, "group_id")]
    overlaps = (
        len(group_sets[0] & group_sets[1]),
        len(group_sets[0] & group_sets[2]),
        len(group_sets[1] & group_sets[2]),
    )
    manifest_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in (("train", train_s), ("val", val_s), ("test", test_s)):
        path = manifest_dir / f"{split_name}.json"
        if path.exists():
            raise RuntimeError(f"Refusing to overwrite grouped manifest: {path}")
        records_out = [
            {
                "source_id": row["source_id"],
                "group_id": row["group_id"],
                "class": config.CLASS_NAMES[int(row["class_label"])],
                "multi_label": row.get("multi_label", [0, 0, 0]),
                "dataset": row.get("dataset"),
                "seg_supervised": bool(row.get("seg_supervised", False)),
                "frame_number": row.get("frame_number"),
            }
            for row in rows
        ]
        path.write_text(json.dumps(records_out, indent=2), encoding="utf-8")
    dropped_path = manifest_dir / "dropped_frames.json"
    if dropped_path.exists():
        raise RuntimeError(f"Refusing to overwrite {dropped_path}")
    dropped_path.write_text(json.dumps([
        {"source_id": row["source_id"], "group_id": row["group_id"], "frame_number": row.get("frame_number")}
        for row in dropped
    ], indent=2), encoding="utf-8")
    return {
        "merges": merges,
        "train": train_s,
        "val": val_s,
        "test": test_s,
        "dropped": dropped,
        "group_overlaps": overlaps,
        "train_only_groups": len(train_only),
    }


def _assign_groups_v2(samples) -> dict:
    """50-frame blocks. A group joins another only through that group's first image."""
    bases = {}
    for sample in samples:
        group_id, frame_number = _base_group(sample["image_path"], block=50)
        sample["base_group"] = group_id
        sample["frame_number"] = frame_number
        bases.setdefault(group_id, []).append(sample)
    reps = []
    for group_id, members in bases.items():
        first = min(members, key=lambda sample: sample["source_id"])
        reps.append((first["source_id"], group_id, _perceptual_hash(Path(first["image_path"]))))
    reps.sort()
    linked = _link_first_image([(group_id, value) for _, group_id, value in reps])
    for sample in samples:
        sample["group_id"] = linked[sample["base_group"]]
    sizes = {}
    for sample in samples:
        sizes[sample["group_id"]] = sizes.get(sample["group_id"], 0) + 1
    return {
        "n_groups": len(sizes),
        "largest_group": max(sizes.values()) if sizes else 0,
    }


def _shares_by_cell(train_s, val_s, test_s):
    counts = {"train": {}, "val": {}, "test": {}}
    for name, rows in (("train", train_s), ("val", val_s), ("test", test_s)):
        for row in rows:
            key = (row.get("dataset"), config.CLASS_NAMES[int(row["class_label"])])
            counts[name][key] = counts[name].get(key, 0) + 1
    keys = set(counts["train"]) | set(counts["val"]) | set(counts["test"])
    max_dev = 0.0
    table = []
    for key in sorted(keys):
        n_train = counts["train"].get(key, 0)
        n_val = counts["val"].get(key, 0)
        n_test = counts["test"].get(key, 0)
        total = n_train + n_val + n_test
        if total == 0:
            continue
        shares = (n_train / total, n_val / total, n_test / total)
        targets = (0.70, 0.15, 0.15)
        devs = [abs(share - target) for share, target in zip(shares, targets)]
        max_dev = max(max_dev, max(devs))
        table.append({
            "dataset": key[0],
            "class": key[1],
            "n": total,
            "train": n_train,
            "val": n_val,
            "test": n_test,
            "train_share": shares[0],
            "val_share": shares[1],
            "test_share": shares[2],
            "max_dev": max(devs),
        })
    return max_dev, table


def _move_frame_guard(train_groups, val_groups, test_groups) -> int:
    """Move a whole group into train when one of its frames is within 30 of train."""
    moved = 0
    changed = True
    while changed:
        changed = False
        train_frames = [
            (sample.get("dataset"), int(sample["frame_number"]))
            for group in train_groups
            for sample in group["samples"]
            if sample.get("frame_number") is not None
        ]

        def too_close(group) -> bool:
            for sample in group["samples"]:
                number = sample.get("frame_number")
                if number is None:
                    continue
                dataset = sample.get("dataset")
                if any(dataset == key[0] and abs(int(number) - key[1]) <= 30 for key in train_frames):
                    return True
            return False

        for pool in (val_groups, test_groups):
            kept = []
            for group in pool:
                if too_close(group):
                    train_groups.append(group)
                    moved += 1
                    changed = True
                else:
                    kept.append(group)
            pool[:] = kept
    return moved


def write_grouped_split_v2(samples, manifest_dir: Path) -> dict:
    """Rebalanced grouped split. Does not write the v1 folder or drop images."""
    manifest_dir = Path(manifest_dir)
    if manifest_dir.name in {"split_manifests", "split_manifests_grouped"}:
        raise RuntimeError(f"Refusing to overwrite an existing split folder: {manifest_dir}")
    summary = _assign_groups_v2(samples)
    records = _group_records(samples)
    train_only = [record for record in records if record["train_only"]]
    splittable = [record for record in records if not record["train_only"]]
    labels = [record["class_label"] for record in splittable]
    best = None
    for seed in range(200):
        try:
            train_groups, test_groups = train_test_split(
                splittable, test_size=0.15, random_state=seed, stratify=labels,
            )
            train_labels = [record["class_label"] for record in train_groups]
            train_groups, val_groups = train_test_split(
                train_groups,
                test_size=0.15 / 0.85,
                random_state=seed,
                stratify=train_labels,
            )
        except ValueError:
            continue
        train_groups = list(train_groups) + list(train_only)
        val_groups = list(val_groups)
        test_groups = list(test_groups)
        moved = _move_frame_guard(train_groups, val_groups, test_groups)

        def _images(groups):
            rows = []
            for group in groups:
                rows.extend(group["samples"])
            return rows

        train_s, val_s, test_s = _images(train_groups), _images(val_groups), _images(test_groups)
        deviation, table = _shares_by_cell(train_s, val_s, test_s)
        if best is None or deviation < best["deviation"]:
            best = {
                "deviation": deviation,
                "seed": seed,
                "moved_groups": moved,
                "train": train_s,
                "val": val_s,
                "test": test_s,
                "table": table,
            }
    if best is None:
        raise RuntimeError("No seed from 0 to 199 produced a stratified group split.")
    manifest_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in (("train", best["train"]), ("val", best["val"]), ("test", best["test"])):
        path = manifest_dir / f"{split_name}.json"
        if path.exists():
            raise RuntimeError(f"Refusing to overwrite grouped manifest: {path}")
        payload = [
            {
                "source_id": row["source_id"],
                "group_id": row["group_id"],
                "class": config.CLASS_NAMES[int(row["class_label"])],
                "multi_label": row.get("multi_label", [0, 0, 0]),
                "dataset": row.get("dataset"),
                "country": _rdd_country(row["source_id"]),
                "seg_supervised": bool(row.get("seg_supervised", False)),
                "frame_number": row.get("frame_number"),
            }
            for row in rows
        ]
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    info_path = manifest_dir / "assignment.json"
    if info_path.exists():
        raise RuntimeError(f"Refusing to overwrite {info_path}")
    info_path.write_text(json.dumps({
        "seed": best["seed"],
        "max_deviation": best["deviation"],
        "n_groups": summary["n_groups"],
        "largest_group": summary["largest_group"],
        "moved_groups": best["moved_groups"],
        "table": best["table"],
    }, indent=2), encoding="utf-8")
    best.update(summary)
    return best


def _group_count_gap(count: int, total: int, ratio: float) -> float:
    """Distance from a split count to its share of the cell's groups."""
    return abs(count - ratio * total)


def _move_frame_guard_fast(train_groups, val_groups, test_groups) -> int:
    """Same rule as the 30-frame guard, with a set lookup for the seed search."""
    moved = 0
    changed = True
    while changed:
        changed = False
        frames = {}
        for group in train_groups:
            for sample in group["samples"]:
                number = sample.get("frame_number")
                if number is None:
                    continue
                frames.setdefault(sample.get("dataset"), set()).add(int(number))

        def too_close(group) -> bool:
            for sample in group["samples"]:
                number = sample.get("frame_number")
                if number is None:
                    continue
                pool = frames.get(sample.get("dataset"))
                if not pool:
                    continue
                number = int(number)
                if any((number + delta) in pool for delta in range(-30, 31)):
                    return True
            return False

        for pool in (val_groups, test_groups):
            kept = []
            for group in pool:
                if too_close(group):
                    train_groups.append(group)
                    moved += 1
                    changed = True
                else:
                    kept.append(group)
            pool[:] = kept
    return moved


def _cell_counts(groups):
    """Image counts, and the groups that contain at least one image of that class."""
    images, grouped = {}, {}
    for group in groups:
        touched = set()
        for sample in group["samples"]:
            key = (sample.get("dataset"), config.CLASS_NAMES[int(sample["class_label"])])
            images[key] = images.get(key, 0) + 1
            touched.add(key)
        for key in touched:
            grouped[key] = grouped.get(key, 0) + 1
    return images, grouped


def _balance_table(train_groups, val_groups, test_groups):
    """Group-count gaps and image-share gaps after the frame guard."""
    splits = {}
    image_counts = {}
    group_counts = {}
    for name, groups in (("train", train_groups), ("val", val_groups), ("test", test_groups)):
        images, grouped = _cell_counts(groups)
        splits[name] = (images, grouped)
        for key, count in images.items():
            image_counts.setdefault(key, {"train": 0, "val": 0, "test": 0})[name] = count
        for key, count in grouped.items():
            group_counts.setdefault(key, {"train": 0, "val": 0, "test": 0})[name] = count
    keys = set(image_counts) | set(group_counts)
    max_image = 0.0
    max_group = 0.0
    table = []
    for key in sorted(keys, key=lambda item: (str(item[0]), str(item[1]))):
        images = image_counts.get(key, {"train": 0, "val": 0, "test": 0})
        groups = group_counts.get(key, {"train": 0, "val": 0, "test": 0})
        n_images = images["train"] + images["val"] + images["test"]
        n_groups = groups["train"] + groups["val"] + groups["test"]
        if n_images:
            shares = (
                images["train"] / n_images,
                images["val"] / n_images,
                images["test"] / n_images,
            )
            image_devs = [abs(share - target) for share, target in zip(shares, (0.70, 0.15, 0.15))]
            image_dev = max(image_devs)
        else:
            shares = (0.0, 0.0, 0.0)
            image_dev = 0.0
        if n_groups:
            group_gaps = [
                _group_count_gap(groups[name], n_groups, ratio)
                for name, ratio in (("train", 0.70), ("val", 0.15), ("test", 0.15))
            ]
            group_gap = max(group_gaps)
        else:
            group_gaps = [0.0, 0.0, 0.0]
            group_gap = 0.0
        allowance = max(1.0, 0.02 * n_groups) if n_groups else 0.0
        max_image = max(max_image, image_dev)
        max_group = max(max_group, group_gap)
        table.append({
            "dataset": key[0],
            "class": key[1],
            "groups": n_groups,
            "g_train": groups["train"],
            "g_val": groups["val"],
            "g_test": groups["test"],
            "group_gap": group_gap,
            "group_allowance": allowance,
            "group_gaps": group_gaps,
            "n": n_images,
            "train": images["train"],
            "val": images["val"],
            "test": images["test"],
            "train_share": shares[0],
            "val_share": shares[1],
            "test_share": shares[2],
            "max_dev": image_dev,
        })
    return max_group, max_image, table


def _rule_excess(table, rule: str) -> float:
    """How far a split is outside the group rule. Zero means the rule passes."""
    excess = 0.0
    for row in table:
        if not row["groups"]:
            continue
        if rule == "1d":
            excess = max(excess, row["group_gap"] - row["group_allowance"])
            excess = max(excess, 3 - row["g_val"], 3 - row["g_test"])
        else:
            excess = max(excess, row["group_gap"] - 1.0)
    return max(0.0, excess)


def _rule_passes(table, rule: str) -> bool:
    return _rule_excess(table, rule) <= 1e-9


RULE_TEXT = {
    "1c": "within 1 group of 70/15/15, then image share within 7 points",
    "1d": (
        "group count within max(1 group, 2% of that cell's groups) of 70/15/15, "
        "at least 3 groups in val and at least 3 in test; "
        "then smallest maximum image-share deviation"
    ),
}


def _candidate_rank(item):
    return (
        0 if item["passed"] else 1,
        0 if item["groups_ok"] else 1,
        item["group_excess"],
        item["deviation"],
        item["seed"],
    )


def write_grouped_split_v3(samples, manifest_dir: Path, rule: str = "1c") -> dict:
    """Group-count search over seeds 0 to 999. Does not write v1 or v2."""
    manifest_dir = Path(manifest_dir)
    blocked = {"split_manifests", "split_manifests_grouped", "split_manifests_grouped_v2"}
    if manifest_dir.name in blocked:
        raise RuntimeError(f"Refusing to overwrite an existing split folder: {manifest_dir}")
    summary = _assign_groups_v2(samples)
    records = _group_records(samples)
    _base_images, base_groups = _cell_counts(records)
    print(f"Groups: {summary['n_groups']}  largest group: {summary['largest_group']}", flush=True)
    for key in sorted(base_groups, key=lambda item: (str(item[0]), str(item[1]))):
        print(
            f"  {key[0]} {key[1]}: {base_groups[key]} groups containing this class; "
            f"{_base_images.get(key, 0)} images",
            flush=True,
        )
    train_only = [record for record in records if record["train_only"]]
    splittable = [record for record in records if not record["train_only"]]
    labels = [record["class_label"] for record in splittable]
    best = None
    top = []
    n_group_pass = 0
    n_both_pass = 0
    for seed in range(1000):
        try:
            train_groups, test_groups = train_test_split(
                splittable, test_size=0.15, random_state=seed, stratify=labels,
            )
            train_labels = [record["class_label"] for record in train_groups]
            train_groups, val_groups = train_test_split(
                train_groups,
                test_size=0.15 / 0.85,
                random_state=seed,
                stratify=train_labels,
            )
        except ValueError:
            continue
        train_groups = list(train_groups) + list(train_only)
        val_groups = list(val_groups)
        test_groups = list(test_groups)
        moved = _move_frame_guard_fast(train_groups, val_groups, test_groups)
        group_gap, image_dev, table = _balance_table(train_groups, val_groups, test_groups)
        groups_ok = _rule_passes(table, rule)
        images_ok = True if rule == "1d" else image_dev <= 0.07 + 1e-12
        if groups_ok:
            n_group_pass += 1
        if groups_ok and images_ok:
            n_both_pass += 1
        candidate = {
            "seed": seed,
            "passed": groups_ok and images_ok,
            "groups_ok": groups_ok,
            "images_ok": images_ok,
            "group_gap": group_gap,
            "group_excess": _rule_excess(table, rule),
            "deviation": image_dev,
            "moved_groups": moved,
            "table": table,
        }
        top.append(candidate)
        top.sort(key=_candidate_rank)
        del top[3:]
        if candidate["passed"] and (best is None or image_dev < best["deviation"]):
            best = {
                **candidate,
                "train_groups": train_groups,
                "val_groups": val_groups,
                "test_groups": test_groups,
            }
        if seed % 100 == 0 or seed == 999:
            print(
                f"seed {seed}: group gap {group_gap:.3f}  "
                f"image deviation {image_dev * 100:.2f} points  "
                f"passing both {n_both_pass}",
                flush=True,
            )
    result = {
        "passed": best is not None,
        "n_groups": summary["n_groups"],
        "largest_group": summary["largest_group"],
        "seeds_searched": 1000,
        "seeds_passing_groups": n_group_pass,
        "seeds_passing_both": n_both_pass,
        "top": top,
    }
    if best is None:
        return result

    def _images(groups):
        rows = []
        for group in groups:
            rows.extend(group["samples"])
        return rows

    train_s = _images(best["train_groups"])
    val_s = _images(best["val_groups"])
    test_s = _images(best["test_groups"])
    manifest_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in (("train", train_s), ("val", val_s), ("test", test_s)):
        path = manifest_dir / f"{split_name}.json"
        if path.exists():
            raise RuntimeError(f"Refusing to overwrite grouped manifest: {path}")
        payload = [
            {
                "source_id": row["source_id"],
                "group_id": row["group_id"],
                "class": config.CLASS_NAMES[int(row["class_label"])],
                "multi_label": row.get("multi_label", [0, 0, 0]),
                "dataset": row.get("dataset"),
                "country": _rdd_country(row["source_id"]),
                "seg_supervised": bool(row.get("seg_supervised", False)),
                "frame_number": row.get("frame_number"),
            }
            for row in rows
        ]
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    info_path = manifest_dir / "assignment.json"
    if info_path.exists():
        raise RuntimeError(f"Refusing to overwrite {info_path}")
    info = {
        "seed": best["seed"],
        "rule": RULE_TEXT[rule],
        "max_group_gap": best["group_gap"],
        "max_image_deviation": best["deviation"],
        "n_groups": summary["n_groups"],
        "largest_group": summary["largest_group"],
        "moved_groups": best["moved_groups"],
        "seeds_searched": 1000,
        "seeds_passing_groups": n_group_pass,
        "seeds_passing_both": n_both_pass,
        "table": best["table"],
    }
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    result.update(info)
    result["train"] = train_s
    result["val"] = val_s
    result["test"] = test_s
    result["deviation"] = best["deviation"]
    result["group_gap"] = best["group_gap"]
    result["seed"] = best["seed"]
    result["moved_groups"] = best["moved_groups"]
    result["table"] = best["table"]
    return result


def _write_split_manifest(train_s, val_s, test_s) -> None:
    manifest_dir = Path(
        getattr(config, "SPLIT_MANIFEST_DIR", config.RESULTS_DIR / "split_manifests")
    )
    manifest_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in (("train", train_s), ("val", val_s), ("test", test_s)):
        path = manifest_dir / f"{split_name}.json"
        if path.exists():
            raise RuntimeError(f"Refusing to overwrite split manifest: {path}")
        records = [
            {
                "source_id": s.get("source_id", _source_id(s["image_path"])),
                "class": config.CLASS_NAMES[int(s["class_label"])],
                "seg_supervised": bool(s.get("seg_supervised", False)),
            }
            for s in rows
            if not s.get("seg_only", False)
        ]
        (manifest_dir / f"{split_name}.json").write_text(
            json.dumps(records, indent=2), encoding="utf-8"
        )


def _assert_source_disjoint(train_s, val_s, test_s) -> None:
    ids = []
    for rows in (train_s, val_s, test_s):
        ids.append({
            s.get("source_id", _source_id(s["image_path"]))
            for s in rows
            if not s.get("seg_only", False)
        })
    overlaps = {
        "train_val": ids[0] & ids[1],
        "train_test": ids[0] & ids[2],
        "val_test": ids[1] & ids[2],
    }
    counts = {name: len(values) for name, values in overlaps.items()}
    print(
        "  Source overlap train/val, train/test, val/test:",
        counts["train_val"], counts["train_test"], counts["val_test"],
    )
    if any(overlaps.values()):
        raise RuntimeError(f"Source-level data leakage detected: {counts}")


def split_source_samples(samples):
    """Stratify unique originals before training-only oversampling."""
    unique = {}
    for sample in samples:
        source_id = sample.get("source_id", _source_id(sample["image_path"]))
        if source_id in unique:
            if unique[source_id]["class_label"] != sample["class_label"]:
                raise ValueError(f"Conflicting labels for source image: {source_id}")
            continue
        sample["source_id"] = source_id
        unique[source_id] = sample

    originals = list(unique.values())
    labels = np.asarray([s["class_label"] for s in originals])
    if len(np.unique(labels)) < config.NUM_CLASSES:
        raise ValueError("Missing one or more crack classes before source-level split.")

    seed = getattr(config, "SPLIT_SEED", 42)
    train_s, test_s = train_test_split(
        originals,
        test_size=config.TEST_RATIO,
        random_state=seed,
        stratify=labels,
    )
    train_labels = [s["class_label"] for s in train_s]
    train_s, val_s = train_test_split(
        train_s,
        test_size=config.VAL_RATIO / (1.0 - config.TEST_RATIO),
        random_state=seed,
        stratify=train_labels,
    )
    _assert_source_disjoint(train_s, val_s, test_s)
    _write_split_manifest(train_s, val_s, test_s)
    return train_s, val_s, test_s


def resolve_source_splits(samples):
    """Load authoritative manifests when valid; otherwise build them once."""
    manifest_dir = Path(
        getattr(config, "SPLIT_MANIFEST_DIR", config.RESULTS_DIR / "split_manifests")
    )
    paths = {name: manifest_dir / f"{name}.json" for name in ("train", "val", "test")}
    lookup = {
        s.get("source_id", _source_id(s["image_path"])): s
        for s in samples
    }
    if all(path.exists() for path in paths.values()):
        try:
            manifest_ids = {}
            records_by_split = {}
            for name, path in paths.items():
                records = json.loads(path.read_text(encoding="utf-8"))
                records_by_split[name] = records
                manifest_ids[name] = [r["source_id"] for r in records]
            id_sets = {name: set(ids) for name, ids in manifest_ids.items()}
            if (
                len(id_sets["train"] & id_sets["val"]) == 0
                and len(id_sets["train"] & id_sets["test"]) == 0
                and len(id_sets["val"] & id_sets["test"]) == 0
                and set().union(*id_sets.values()) == set(lookup)
                and all(len(ids) == len(set(ids)) for ids in manifest_ids.values())
            ):
                require_v3 = os.environ.get("STEP3_REQUIRE_V3") == "1"
                resolved_lists = []
                for name in ("train", "val", "test"):
                    bucket = []
                    for record in records_by_split[name]:
                        sample = lookup[record["source_id"]]
                        if require_v3:
                            expected = config.CLASS_NAMES[int(sample["class_label"])]
                            if record.get("class") != expected:
                                raise RuntimeError(
                                    f"Label mismatch for {record['source_id']}: "
                                    f"manifest {record.get('class')} sample {expected}"
                                )
                            sample["group_id"] = record["group_id"]
                            sample["country"] = record.get("country") or _rdd_country(record["source_id"]) or ""
                            if record.get("dataset"):
                                sample["dataset"] = record["dataset"]
                        bucket.append(sample)
                    resolved_lists.append(bucket)
                resolved = tuple(resolved_lists)
                _assert_source_disjoint(*resolved)
                print(f"Loaded authoritative source split: {manifest_dir}")
                return resolved
            if os.environ.get("STEP3_REQUIRE_V3") == "1":
                raise RuntimeError(
                    f"Refusing to build a split. {manifest_dir} does not match the collected images."
                )
            print("[WARN] Split manifests do not match current sources; rebuilding.")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if os.environ.get("STEP3_REQUIRE_V3") == "1":
                raise RuntimeError(f"Refusing to build a split. Manifests at {manifest_dir} are unreadable: {exc}") from exc
            print(f"[WARN] Invalid split manifests ({exc}); rebuilding.")
    if os.environ.get("STEP3_REQUIRE_V3") == "1":
        raise RuntimeError(f"Refusing to build a split. Manifests missing in {manifest_dir}.")
    return split_source_samples(samples)


# ---------------------------------------------------------------------------
# Dataset / DataLoader
# ---------------------------------------------------------------------------

def _step4_windows(width: int, height: int, tile: int = 512, overlap: int = 64):
    """512-pixel windows at native resolution. Stride is tile minus overlap."""
    stride = tile - overlap

    def starts(length: int) -> list[int]:
        if length <= tile:
            return [0]
        positions = list(range(0, length - tile + 1, stride))
        last = length - tile
        if positions[-1] != last:
            positions.append(last)
        return positions

    windows = []
    for y0 in starts(height):
        for x0 in starts(width):
            windows.append((x0, y0, min(width, x0 + tile), min(height, y0 + tile)))
    return windows


def _expand_step4_tiles(samples: list[dict]) -> list[dict]:
    """Replace a training image whose longer side exceeds 1024 with its crack tiles."""
    expanded = []
    tiled_images = 0
    kept_tiles = 0
    dropped_tiles = 0
    for sample in samples:
        width, height = sample["orig_size"]
        if max(width, height) <= 1024:
            expanded.append(sample)
            continue
        mask = sample["seg_mask"]
        if mask.shape[0] != height or mask.shape[1] != width:
            fitted = Image.fromarray((mask > 0.5).astype(np.uint8) * 255).resize(
                (width, height), resample=Image.NEAREST
            )
            mask = (np.array(fitted) > 0).astype(np.float32)
        tiled_images += 1
        for x0, y0, x1, y1 in _step4_windows(width, height):
            crop = mask[y0:y1, x0:x1]
            areas = [0.0, 0.0, 0.0]
            multi = [0, 0, 0]
            boxes, labels = [], []
            for box, label in zip(sample.get("boxes_xyxy", []), sample.get("box_labels", [])):
                ix0, iy0 = max(float(box[0]), x0), max(float(box[1]), y0)
                ix1, iy1 = min(float(box[2]), x1), min(float(box[3]), y1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                areas[int(label)] += (ix1 - ix0) * (iy1 - iy0)
                multi[int(label)] = 1
                boxes.append([float(box[0]) - x0, float(box[1]) - y0, float(box[2]) - x0, float(box[3]) - y0])
                labels.append(int(label))
            has_mask = bool(crop.size) and bool((crop > 0.5).any())
            if sum(multi) == 0 and not has_mask:
                dropped_tiles += 1
                continue
            if sum(areas) > 0:
                class_label = max(range(3), key=lambda index: areas[index])
            else:
                class_label = int(sample["class_label"])
                multi = list(sample.get("multi_label", [0, 0, 0]))
            tile = dict(sample)
            tile["tile_box"] = (x0, y0, x1, y1)
            tile["class_label"] = int(class_label)
            tile["multi_label"] = multi
            tile["boxes_xyxy"] = boxes
            tile["box_labels"] = labels
            tile["seg_mask"] = np.array(crop, dtype=np.float32, copy=True)
            tile["orig_size"] = (x1 - x0, y1 - y0)
            tile["seg_supervised"] = bool(sample.get("seg_supervised", False) and has_mask)
            expanded.append(tile)
            kept_tiles += 1
    print(
        f"Step 4 tiles: {tiled_images} images with a side over 1024 px, "
        f"{kept_tiles} crack tiles kept, {dropped_tiles} empty tiles dropped"
    )
    print(f"Step 4 training rows after tiling: {len(expanded)}")
    return expanded


def _expand_step9_crack500_tiles(samples: list[dict]) -> list[dict]:
    """Tile CRACK500 training images whose longer side exceeds 1024 into native 512 tiles."""
    expanded = []
    tiled_images = 0
    kept_tiles = 0
    dropped_tiles = 0
    for sample in samples:
        width, height = sample["orig_size"]
        if not sample.get("seg_only") or max(width, height) <= 1024:
            expanded.append(sample)
            continue
        mask = sample["seg_mask"]
        if mask.shape[0] != height or mask.shape[1] != width:
            fitted = Image.fromarray((mask > 0.5).astype(np.uint8) * 255).resize(
                (width, height), resample=Image.NEAREST
            )
            mask = (np.array(fitted) > 0).astype(np.float32)
        tiled_images += 1
        for x0, y0, x1, y1 in _step4_windows(width, height, tile=512, overlap=0):
            crop = mask[y0:y1, x0:x1]
            if not bool(crop.size) or not bool((crop > 0.5).any()):
                dropped_tiles += 1
                continue
            tile = dict(sample)
            tile["tile_box"] = (x0, y0, x1, y1)
            tile["seg_mask"] = np.array(crop, dtype=np.float32, copy=True)
            tile["orig_size"] = (x1 - x0, y1 - y0)
            tile["boxes_xyxy"] = []
            tile["box_labels"] = []
            expanded.append(tile)
            kept_tiles += 1
    print(
        f"Step 9 CRACK500 tiles: {tiled_images} images with a side over 1024 px, "
        f"{kept_tiles} native 512 tiles kept, {dropped_tiles} empty tiles dropped"
    )
    print(f"Step 9 CRACK500 rows after tiling: {len(expanded)}")
    return expanded


class MultiTaskCrackDataset(Dataset):
    def __init__(self, samples, augment: bool = False):
        self.samples = samples
        self.augment = augment
        self.val_transform = _get_transforms(augment=False)

    def __len__(self):
        return len(self.samples)

    def _joint_augment(self, image: Image.Image, seg_pil: Image.Image):
        """
        Apply IDENTICAL geometric transforms to both image and mask.
        Color/noise transforms are applied to the image only.
        This is CRITICAL: without this, mask-image misalignment makes
        segmentation unlearnable (randomly rotated image vs unrotated mask).
        """
        aug_cfg = config.AUGMENTATION_CONFIG
        sz = (config.IMAGE_SIZE, config.IMAGE_SIZE)

        # 1. Random resized crop - same crop window for both
        i, j, h, w = T.RandomResizedCrop.get_params(
            image, scale=(aug_cfg["random_crop_scale_min"], 1.0), ratio=(0.9, 1.1))
        image   = TF.resized_crop(image,   i, j, h, w, sz)
        seg_pil = TF.resized_crop(seg_pil, i, j, h, w, sz,
                                  interpolation=T.InterpolationMode.NEAREST)

        # 2. Random rotation - same angle for both
        angle = T.RandomRotation.get_params([-aug_cfg["rotation"], aug_cfg["rotation"]])
        image   = TF.rotate(image,   angle)
        seg_pil = TF.rotate(seg_pil, angle)

        # 3. Random horizontal flip - same decision for both
        if random.random() < 0.5:
            image   = TF.hflip(image)
            seg_pil = TF.hflip(seg_pil)

        # 4. Color jitter - image only (mask must stay binary)
        jitter = T.ColorJitter(brightness=aug_cfg["brightness"],
                               contrast=aug_cfg["contrast"])
        image = jitter(image)

        # 5. To tensor
        image_t = TF.to_tensor(image)
        mask_arr = np.array(seg_pil, dtype=np.float32) / 255.0
        seg_t = torch.from_numpy(mask_arr[None, :, :])

        # 6. Gaussian noise - image only (before normalise)
        sigma = aug_cfg.get("gaussian_noise_sigma", 0.05)
        image_t = (image_t + torch.randn_like(image_t) * sigma).clamp(0.0, 1.0)

        # 7. ImageNet normalise - image only
        image_t = TF.normalize(image_t, config.NORMALIZE_MEAN, config.NORMALIZE_STD)

        return image_t, seg_t

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = Image.open(s["image_path"]).convert("RGB")
        tile_box = s.get("tile_box")
        if tile_box is not None:
            image = image.crop(tuple(tile_box))
        seg_pil = Image.fromarray((s["seg_mask"] * 255).astype(np.uint8), mode="L")

        if self.augment:
            image_t, seg_mask_tensor = self._joint_augment(image, seg_pil)
        else:
            image_t = self.val_transform(image)
            seg_pil = seg_pil.resize(
                (config.IMAGE_SIZE, config.IMAGE_SIZE), resample=Image.NEAREST)
            seg_mask_tensor = torch.from_numpy(
                (np.array(seg_pil, dtype=np.float32) / 255.0)[None, :, :]
            )

        boxes = _resize_boxes_xyxy(
            s["boxes_xyxy"], s["orig_size"][0], s["orig_size"][1],
            config.IMAGE_SIZE, config.IMAGE_SIZE,
        )
        if boxes:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            box_labels_tensor = torch.tensor(s["box_labels"], dtype=torch.long)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            box_labels_tensor = torch.zeros((0,), dtype=torch.long)

        return {
            "source_id":      s.get("source_id", _source_id(s["image_path"])),
            "image_path":     s["image_path"],
            "orig_w":         int(s["orig_size"][0]),
            "orig_h":         int(s["orig_size"][1]),
            "image":          image_t,
            "class_label":    torch.tensor(s["class_label"],               dtype=torch.long),
            "old_class_label": torch.tensor(
                s.get("old_class_label", s["class_label"]), dtype=torch.long
            ),
            "dataset":        s.get("dataset", ""),
            "country":        s.get("country") or "",
            "group_id":       s.get("group_id", ""),
            "boxes":          boxes_tensor,
            "box_labels":     box_labels_tensor,
            "seg_mask":       seg_mask_tensor,
            "seg_only":       torch.tensor(s.get("seg_only", False),       dtype=torch.bool),
            "seg_supervised": torch.tensor(s.get("seg_supervised", False), dtype=torch.bool),
            "multi_label":    torch.tensor(s.get("multi_label", [0, 0, 0]), dtype=torch.float32),
        }


def multitask_collate_fn(batch):
    return {
        "source_ids":     [item["source_id"]                    for item in batch],
        "image_paths":    [item.get("image_path", "")          for item in batch],
        "orig_w":         [int(item.get("orig_w", 0))          for item in batch],
        "orig_h":         [int(item.get("orig_h", 0))          for item in batch],
        "datasets":       [item.get("dataset", "")             for item in batch],
        "countries":      [item.get("country") or ""           for item in batch],
        "group_ids":      [item.get("group_id", "")            for item in batch],
        "images":         torch.stack([item["image"]          for item in batch], dim=0),
        "class_labels":   torch.stack([item["class_label"]    for item in batch], dim=0),
        "old_labels":     torch.stack([item["old_class_label"] for item in batch], dim=0),
        "boxes":          [item["boxes"]                      for item in batch],
        "box_labels":     [item["box_labels"]                 for item in batch],
        "seg_masks":      torch.stack([item["seg_mask"]       for item in batch], dim=0),
        "seg_only":       torch.stack([item["seg_only"]       for item in batch], dim=0),
        "multi_labels":   torch.stack([item["multi_label"]    for item in batch], dim=0),
        "seg_supervised": torch.stack([item["seg_supervised"] for item in batch], dim=0),
    }


def _is_rcd_sample(sample: dict) -> bool:
    p = sample["image_path"].lower()
    return "rcd" in p or "iium" in p


def get_seg_push_data_loaders(
    batch_size: int | None = None,
    use_balanced: bool | None = None,
    rcd_only_train: bool | None = None,
):
    """
    Segmentation-focused loaders: train on RCD real masks + CRACK500 (no RDD in train).
    Val/test splits stay on full multitask set for fair comparison.
    """
    batch_size = batch_size or getattr(config, "SEG_PUSH_BATCH", 4)
    if use_balanced is None:
        use_balanced = getattr(config, "SEG_PUSH_USE_BALANCED_SUBSET", False)
    rcd_only_train = (
        getattr(config, "SEG_PUSH_RCD_ONLY_TRAIN", True)
        if rcd_only_train is None
        else rcd_only_train
    )

    print("\n" + "=" * 60)
    print("SEG PUSH - RCD + CRACK500 training (RDD excluded from train)")
    print("=" * 60)

    samples = collect_multitask_samples()
    seg_only_samples = collect_seg_only_samples()
    train_s, val_s, test_s = resolve_source_splits(samples)
    if use_balanced:
        train_s = apply_paper_balanced_subset(train_s)

    if rcd_only_train:
        before = len(train_s)
        train_s = [s for s in train_s if _is_rcd_sample(s) and s.get("seg_supervised")]
        print(f"  Train filtered to RCD + real masks: {before} -> {len(train_s)}")

    train_s = train_s + seg_only_samples

    print(f"\nSeg-push split:")
    print(f"  Train: {len(train_s)}  (RCD real-mask + CRACK500 seg-only)")
    print(f"  Val:   {len(val_s)}")
    print(f"  Test:  {len(test_s)}")

    pin_memory = config.DEVICE.type == "cuda"
    kw = dict(num_workers=config.NUM_WORKERS, pin_memory=pin_memory,
              collate_fn=multitask_collate_fn)
    train_loader = DataLoader(
        MultiTaskCrackDataset(train_s, augment=config.USE_AUGMENTATION),
        batch_size=batch_size, shuffle=True, **kw)
    val_loader = DataLoader(
        MultiTaskCrackDataset(val_s, augment=False),
        batch_size=batch_size, shuffle=False, **kw)
    test_loader = DataLoader(
        MultiTaskCrackDataset(test_s, augment=False),
        batch_size=batch_size, shuffle=False, **kw)

    print(f"  Batches: train={len(train_loader)} val={len(val_loader)} test={len(test_loader)}")
    return train_loader, val_loader, test_loader, None


def _parse_step1d_image_counts(log_path: Path) -> dict:
    """Image counts from the step 1d table: (dataset, class) -> train/val/test."""
    if not log_path.is_file():
        raise RuntimeError(f"Missing step 1d log: {log_path}")
    expected = {}
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 12:
            continue
        if parts[0] not in ("rcd_iium", "rdd_2022"):
            continue
        if parts[1] not in ("alligator", "longitudinal", "transverse"):
            continue
        expected[(parts[0], parts[1])] = {
            "train": int(parts[9]),
            "val": int(parts[10]),
            "test": int(parts[11]),
        }
    if len(expected) != 6:
        raise RuntimeError(f"Could not read 6 class rows from {log_path}")
    return expected


def _confirm_step3_split(train_s, val_s, test_s) -> None:
    """Stop unless this process loaded v3 seed 776 and the step 1d image counts."""
    manifest_dir = Path(config.SPLIT_MANIFEST_DIR).resolve()
    assignment = json.loads((manifest_dir / "assignment.json").read_text(encoding="utf-8"))
    seed = int(assignment["seed"])
    print(f"SPLIT MANIFEST {manifest_dir}")
    print(f"SPLIT SEED {seed}")
    if manifest_dir.name != "split_manifests_grouped_v3" or seed != 776:
        raise RuntimeError(f"Wrong split: {manifest_dir} seed {seed}")
    log_path = Path(os.environ.get(
        "STEP3_COUNT_LOG",
        str(manifest_dir.parent / "step1d_checks.log"),
    ))
    expected = _parse_step1d_image_counts(log_path)
    splits = {"train": train_s, "val": val_s, "test": test_s}
    print("Class counts per dataset per split:")
    mismatches = []
    for split_name, bucket in splits.items():
        counts = {}
        for sample in bucket:
            key = (sample["dataset"], config.CLASS_NAMES[int(sample["class_label"])])
            counts[key] = counts.get(key, 0) + 1
        for key in sorted(expected):
            got = counts.get(key, 0)
            want = expected[key][split_name]
            print(f"  {split_name:5} {key[0]:12} {key[1]:14} {got:5d}  log {want:5d}")
            if got != want:
                mismatches.append(f"{split_name} {key[0]} {key[1]} got {got} log {want}")
    if mismatches:
        raise RuntimeError("Class counts do not match step1d_checks.log: " + "; ".join(mismatches))
    print(f"Class counts match {log_path}")


def _cap_crack500(seg_only_samples, train_s, step3: bool):
    """Match CRACK500 rows to the real-mask RCD training images. Train set only."""
    if step3:
        real_rcd = [
            sample for sample in train_s
            if sample.get("seg_supervised")
            and not sample.get("seg_only", False)
            and sample.get("dataset") == "rcd_iium"
        ]
        cap = len(real_rcd)
        print(f"CRACK500 cap = real-mask RCD training images = {cap}")
        print("CRACK500 subset seed 42, the same rows for Phase A and every SegFormer run")
    else:
        real_typed = [
            sample for sample in train_s
            if sample.get("seg_supervised") and not sample.get("seg_only", False)
        ]
        cap = max(len(real_typed), 1)
    if len(seg_only_samples) > cap:
        rng = random.Random(config.SPLIT_SEED)
        seg_only_samples = list(seg_only_samples)
        rng.shuffle(seg_only_samples)
        print(f"  CRACK500 capped to real-mask train count: {len(seg_only_samples)} -> {cap}")
        seg_only_samples = seg_only_samples[:cap]
    if step3:
        used = {}
        for sample in seg_only_samples:
            name = sample.get("crack500_split", "")
            used[name] = used.get(name, 0) + 1
        print(f"CRACK500 used in training: {len(seg_only_samples)}")
        for name in ("traindata", "traincrop", "valdata", "valcrop"):
            print(f"CRACK500 used {name}: {used.get(name, 0)}")
    return seg_only_samples


def load_protocol_splits(samples):
    """Row split for the base-paper protocol. The same source image may appear in more than one split."""
    manifest_dir = Path(config.SPLIT_MANIFEST_DIR).resolve()
    if manifest_dir.name != "split_manifests_mdpi_protocol":
        raise RuntimeError(f"Protocol loader refused {manifest_dir}")
    assignment = json.loads((manifest_dir / "assignment.json").read_text(encoding="utf-8"))
    if int(assignment["seed"]) != 42:
        raise RuntimeError(f"Protocol split seed is {assignment.get('seed')}, expected 42")
    lookup = {}
    for sample in samples:
        source_id = sample.get("source_id", _source_id(sample["image_path"]))
        sample["source_id"] = source_id
        lookup[source_id] = sample
    loaded = []
    for name in ("train", "val", "test"):
        records = json.loads((manifest_dir / f"{name}.json").read_text(encoding="utf-8"))
        bucket = []
        for record in records:
            source = lookup.get(record["source_id"])
            if source is None:
                raise RuntimeError(f"Protocol row is not in the journal image pool: {record['source_id']}")
            expected = config.CLASS_NAMES[int(source["class_label"])]
            if record.get("class") != expected:
                raise RuntimeError(
                    f"Protocol label mismatch for {record['source_id']}: "
                    f"manifest {record.get('class')} sample {expected}"
                )
            row = dict(source)
            row["source_id"] = f"{record['row_id']}|{record['source_id']}"
            row["protocol_source"] = record["source_id"]
            row["row_id"] = record["row_id"]
            row["group_id"] = record.get("group_id") or ""
            row["country"] = record.get("country") or ""
            if record.get("dataset"):
                row["dataset"] = record["dataset"]
            bucket.append(row)
        loaded.append(bucket)
    leak = assignment.get("leakage") or {}
    print(f"PROTOCOL MANIFEST {manifest_dir}")
    print("PROTOCOL SEED 42")
    print(f"PROTOCOL rows train {len(loaded[0])} val {len(loaded[1])} test {len(loaded[2])}")
    print(
        "PROTOCOL test rows that share a source image with train: "
        f"{leak.get('test_rows_sharing_train_source')}"
    )
    return tuple(loaded)


def get_data_loaders(batch_size: int = config.BATCH_SIZE):
    samples = collect_multitask_samples()

    # Load segmentation-only samples (e.g. CRACK500 with real binary masks)
    # These are appended to the training set only - not val/test.
    protocol = os.environ.get("STEP5C_PROTOCOL") == "1"
    step3 = os.environ.get("STEP3_REQUIRE_V3") == "1"
    if protocol and step3:
        raise RuntimeError("Step 5c must not load the v3 split")
    seg_only_samples = collect_seg_only_samples(official_train_val_only=step3 or protocol)

    # The v3 path splits unique originals first. The protocol path balances to
    # 10,000 rows and then splits those rows, so a source image can cross partitions.
    if protocol:
        train_s, val_s, test_s = load_protocol_splits(samples)
    else:
        train_s, val_s, test_s = resolve_source_splits(samples)
        if step3:
            _confirm_step3_split(train_s, val_s, test_s)
        else:
            train_s = apply_paper_balanced_subset(train_s)
        _assert_source_disjoint(train_s, val_s, test_s)

    use_old_cap = (
        getattr(config, "FINE_TUNE", False)
        or getattr(config, "SEGFORMER", False)
        or getattr(config, "CRACK_SCAN", False)
        or getattr(config, "SEGFORMER_CA", False)
    )
    if step3 or protocol or use_old_cap:
        seg_only_samples = _cap_crack500(seg_only_samples, train_s, step3=step3 or protocol)
    if os.environ.get("STEP9_CRACK500_TILES") == "1":
        seg_only_samples = _expand_step9_crack500_tiles(seg_only_samples)

    # Append seg-only samples to training set only
    train_s = train_s + seg_only_samples
    if os.environ.get("STEP4_TILE") == "1":
        train_s = _expand_step4_tiles(train_s)

    print(f"\nDataset split (70/15/15) + seg-only:")
    print(f"  Train: {len(train_s)} images  ({len(seg_only_samples)} seg-only)")
    print(f"  Val:   {len(val_s)} images")
    print(f"  Test:  {len(test_s)} images")

    pin_memory = config.DEVICE.type == "cuda"
    train_ds = MultiTaskCrackDataset(train_s, augment=config.USE_AUGMENTATION)
    val_ds   = MultiTaskCrackDataset(val_s,   augment=False)
    test_ds  = MultiTaskCrackDataset(test_s,  augment=False)

    kw = dict(num_workers=config.NUM_WORKERS, pin_memory=pin_memory,
              collate_fn=multitask_collate_fn)
    shuffle_kwargs = {}
    if os.environ.get("STEP3_SEED"):
        shuffle_gen = torch.Generator()
        shuffle_gen.manual_seed(int(os.environ["STEP3_SEED"]))
        shuffle_kwargs["generator"] = shuffle_gen
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **shuffle_kwargs, **kw)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **kw)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, **kw)

    class_counts = np.bincount(
        np.array([
            s["class_label"] for s in train_s if not s.get("seg_only", False)
        ]),
        minlength=config.NUM_CLASSES,
    )
    total = class_counts.sum()
    class_weights = torch.tensor(
        [total / max(config.NUM_CLASSES * max(c, 1), 1) for c in class_counts],
        dtype=torch.float32,
    )
    boost = float(getattr(config, "TRANSVERSE_WEIGHT_BOOST", 1.0))
    if boost != 1.0 and class_weights.numel() >= 3:
        class_weights[2] = class_weights[2] * boost
        print(f"  Transverse loss weight x{boost:.1f}: {class_weights.tolist()}")

    if getattr(config, "USE_BALANCED_TYPED_SAMPLER", False):
        inverse = [1.0 / max(int(c), 1) for c in class_counts]
        seg_weight = 0.25 * (sum(inverse) / max(len(inverse), 1))
        sample_weights = [
            seg_weight if s.get("seg_only", False) else inverse[int(s["class_label"])]
            for s in train_s
        ]
        rank = int(os.environ.get("LOCAL_RANK", "0"))
        generator = torch.Generator()
        sampler_seed = int(os.environ.get("STEP3_SEED", str(config.SPLIT_SEED)))
        generator.manual_seed(sampler_seed + rank)
        sampler = torch.utils.data.WeightedRandomSampler(
            sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator,
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=False, sampler=sampler, **kw
        )
        print("  Train sampler: class-balanced, training images only")

    print(f"\nDataLoaders created (batch size {batch_size}):")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")
    print(f"  Test batches:  {len(test_loader)}")

    return train_loader, val_loader, test_loader, class_weights


if __name__ == "__main__":
    print("Testing multi-task data loading pipeline...")
    tl, vl, tsl, cw = get_data_loaders(batch_size=4)
    batch = next(iter(tl))
    print("\n[OK] Sample batch shapes:")
    print(f"  images:       {tuple(batch['images'].shape)}")
    print(f"  class_labels: {tuple(batch['class_labels'].shape)}")
    print(f"  seg_masks:    {tuple(batch['seg_masks'].shape)}")
    print(f"  boxes[0]:     {tuple(batch['boxes'][0].shape)}")
    print(f"  class_weights:{cw.tolist()}")
