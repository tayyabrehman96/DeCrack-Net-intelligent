"""Desktop settings for the journal weights. Training config stays in code/."""

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
WEIGHTS = REPO / "weights"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["alligator", "longitudinal", "transverse"]
MM_PER_PIXEL = 1.5
SEVERITY_LABELS = ["Hairline", "Low", "Moderate", "High", "Severe"]
SEVERITY_WIDTH_MM = [
    (0.0, 0.5),
    (0.5, 2.0),
    (2.0, 5.0),
    (5.0, 12.0),
    (12.0, 1e6),
]
PCI_SEVERITY_DEDUCT = {1: 5, 2: 12, 3: 22, 4: 38, 5: 55}
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]

YOLO_WEIGHT = WEIGHTS / "yolo11s_rcd_rdd_seed42.pt"
SEG_WEIGHT = WEIGHTS / "segformer_b2_maskonly_seed42.pt"
SEG_CONFIG = WEIGHTS / "mit_b2_config.json"

MASK_THRESHOLD = 0.45
YOLO_CONF = 0.001
DISPLAY_CONF = 0.25
YOLO_IMGSZ = 640
SEG_SIZE = 512
