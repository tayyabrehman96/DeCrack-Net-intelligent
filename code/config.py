"""
Configuration for paper reproduction:
Ashraf et al. (2024) - Multi-task pavement crack detection/classification/segmentation
Constr. Mater. 2024, 4, 659-680
"""

import os

import torch
from pathlib import Path

# ==================== PATHS ====================
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# Fresh journal run: own weights and results, so the workshop checkpoints
# in models/ are never overwritten. Set only by the server launch script.
JOURNAL_FRESH = os.environ.get("JOURNAL_FRESH") == "1"
if JOURNAL_FRESH:
    MODELS_DIR = MODELS_DIR / "journal_fresh"
    RESULTS_DIR = RESULTS_DIR / "journal_fresh"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ==================== DEVICE ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ==================== DATASET ====================
# Paper datasets (Table 1):
#   RCD-IIUM : 2210 images, ALL used - typed polygon annotations (alligator/longitudinal/transverse)
#   RDD2020  : 26,336 available, 2000 used - typed YOLO (D00=long, D10=trans, D20=alligator)
#   CRACK500 : EXCLUDED - generic "crack" class 0, no crack type labels -> label noise
#   road_anomaly: EXCLUDED - Pothole/Speedbump/Crack labels, not crack types
DATASET_NAME = "paper_three_dataset"
# Classification datasets (typed crack labels):
#   RCD-IIUM: Roboflow polygon annotations (0=alligator, 1=longitudinal, 2=transverse)
#   RDD2020:  YOLO bbox (D00=long, D10=trans, D20=alligator); D40/potholes skipped
DATASET_NAMES = ["rcd_iium", "rdd_2022"]
DATASET_PATHS = [DATA_DIR / name for name in DATASET_NAMES]

# Segmentation-only datasets (real pixel masks, no reliable crack type labels):
#   CRACK500: binary crack/no-crack masks, class = generic "crack"
#   These samples contribute to segmentation loss ONLY - classification loss is masked out.
SEG_ONLY_DATASET_NAMES = ["crack_500"]
SEG_ONLY_DATASET_PATHS = [DATA_DIR / name for name in SEG_ONLY_DATASET_NAMES]
DATASET_PATH = DATA_DIR

RCD_IIUM_REPO_URL = (
    "https://github.com/ArselanAshraf/RCD-IIUM-Road-Crack-Detection-Dataset-"
)
RCD_IIUM_URL = (
    "https://drive.google.com/drive/folders/1a1e-cTXoQpmzEXd4Uj4z9mAPJnmRGUbd?usp=sharing"
)

# Per-dataset image cap (paper Table 1: RCD-IIUM all 2210, RDD 2000 used).
# RDD cap is critical - without it 26k+ RDD images swamp the training set.
DATASET_MAX_IMAGES = {
    "rdd_2022": 2000,   # paper: 2000 from RDD2020
    "rcd_iium": None,   # paper: all 2210 RCD-IIUM images
}

# Data split ratios (70/15/15)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SPLIT_SEED = 42
# Split unique source images before any balancing/augmentation.  This is
# required for leakage-free evaluation; oversampling is training-only.
LEAKAGE_FREE_SPLIT = True
SPLIT_MANIFEST_DIR = Path(
    os.environ.get("SPLIT_MANIFEST_DIR", str(RESULTS_DIR / "split_manifests"))
)
SPLIT_MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

# Image settings
IMAGE_SIZE = 224
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]

# ==================== MODEL ====================
# Paper architecture (Section 3):
#   Backbone  : ResNet-50 (shared) + FPN
#   Attention : Vision Transformer after FPN
#   Detection : RetinaNet-style head on P3, focal loss
#   Classify  : ResNet-34 branch on fused features, cross-entropy
#   Segment   : U-Net decoder with FPN skip connections, Dice loss
MODEL_NAME = "paper_rn50_fpn_transformer_rn34cls_unet_source_split"
BASE_MODEL = "multitask_resnet50_fpn_transformer"
# One trainable network: backbone, type, boxes, and the CTAG mask head.
CONSOLIDATED_MODEL = False
if JOURNAL_FRESH:
    CONSOLIDATED_MODEL = True
    MODEL_NAME = "consolidated_rn50_fpn_transformer_ctag"

CLASS_NAMES = ["alligator", "longitudinal", "transverse"]
NUM_CLASSES = len(CLASS_NAMES)

# Balanced subset (Table 2): augmented to 10,000 images total
# Source-safe revision: retain every unique training original once. Class
# imbalance is handled by training-only loss weights, not duplicated rows.
USE_PAPER_BALANCED_SUBSET = False
PAPER_CLASS_COUNTS = {
    "alligator": 3200,
    "longitudinal": 3600,
    "transverse": 3200,
}
BALANCED_SUBSET_SEED = 42
TASK_MODE = "multitask"

# FPN / Transformer settings
ENCODER_CHANNELS = [256, 512, 1024, 2048]
FPN_OUT_CHANNELS = 256
ATTENTION_SIZE = 14      # Transformer runs at this spatial resolution to save memory

# ==================== TRAINING (Table 5) ====================
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4       # Effective batch size 16 on memory-constrained GPU
NUM_EPOCHS = 150
LEARNING_RATE = 3e-4        # Reduced from 1e-3 - 1e-3 caused ±20% epoch-to-epoch F1 swings
WEIGHT_DECAY = 1e-4         # Lighter decay to avoid under-fitting
WARMUP_EPOCHS = 10          # Longer warmup for stable start with complex joint loss
GRAD_CLIP_NORM = 0.5        # Tighter clip (was 1.0) to reduce gradient spikes

OPTIMIZER = "adam"
LOSS_FUNCTION = "joint"

FOCAL_LOSS_GAMMA = 2.0      # Paper: 2.0
DETECTION_CONF_THRESHOLD = 0.25
DETECTION_NMS_IOU = 0.5

# Learning rate scheduler - cosine annealing, eta_min matches paper LR decay (0.0001)
USE_SCHEDULER = True
SCHEDULER_TYPE = "cosine"
SCHEDULER_ETA_MIN = 1e-5    # Floor = LR/30; paper's 1e-4 was relative to their 1e-3 LR
LR_DECAY_STEPS = 30         # Used only if SCHEDULER_TYPE == "step"
LR_DECAY_FACTOR = 0.1

# ==================== LOSS WEIGHTS (Eq.13) ====================
# L = λ1*L_detection + λ2*L_classification + λ3*L_segmentation
# Paper (Table 5): detection=0.5, classification=0.3, segmentation=0.7
# Proxy bbox masks are now excluded from seg loss (seg_supervised flag),
# so we can use the paper's weights directly without phased training.
PAPER_LOSS_WEIGHTS = {
    "detection": 0.5,
    "classification": 0.3,
    "segmentation": 0.7,
}
BOX_LOSS_WEIGHT = 0.2       # Weight on box regression within detection loss

# Segmentation combined loss: dice_weight*dice + (1-dice_weight)*bce
SEG_DICE_WEIGHT = 0.7
SEG_BCE_WEIGHT = 0.3

SEGMENTATION_MASK_MODE = "auto"
USE_BOX_PROXY_MASKS_IF_MISSING = True
SEGMENTATION_EMPTY_MASK_VALUE = 0.0

# Segmentation binarisation - tuned on val set before final test (reduces over-segmentation)
SEG_THRESHOLD_DEFAULT = 0.5
TUNE_SEG_THRESHOLD = True
SEG_THRESHOLD_MIN = 0.30
SEG_THRESHOLD_MAX = 0.85
SEG_THRESHOLD_STEP = 0.05

# ==================== PHASE A REFINEMENT (post-training, existing checkpoint) ====================
# Stage II: Mask-Guided Segmentation Refinement (MGSR) - high-res decoder fine-tune
PHASE_A_SEG_FINETUNE_SIZE = 384       # thin cracks need more pixels than 224
PHASE_A_SEG_FINETUNE_EPOCHS = 40
PHASE_A_SEG_FINETUNE_LR = 5e-5
PHASE_A_SEG_FINETUNE_BATCH = 8        # smaller batch for 384px VRAM

# Stage III: Inference Calibration Stack (ICS)
PHASE_A_USE_TTA = True                # horizontal flip average (mask-safe)
PHASE_A_USE_MULTISCALE = False        # disabled - zoom/crop misaligns GT masks at eval
PHASE_A_MULTISCALE = [1.0]
PHASE_A_USE_MORPH = True              # opening/closing removes FP blobs
PHASE_A_MORPH_KERNEL = 3

# Tversky loss for MGSR (alpha>beta penalises false positives -> higher precision)
TVERSKY_ALPHA = 0.7
TVERSKY_BETA = 0.3

# ==================== PHASE B - CTAG-Seg (novelty) ====================
# Task-Decoupled Inference: cls/det @ 224px (frozen JMTP), seg @ 384px (trainable)
PHASE_B_METHOD_NAME = "CTAG-Seg"
PHASE_B_SEG_SIZE = 384
PHASE_B_SEG_EPOCHS = 60
PHASE_B_SEG_LR = 1e-4
PHASE_B_SEG_BATCH = 1
PHASE_B_GRAD_ACCUM_STEPS = 8  # Effective batch size 8 with limited free VRAM
PHASE_B_SEG_WEIGHT_DECAY = 1e-5
PHASE_B_USE_GT_CLASS_CONDITIONING = True   # GT class FiLM during train; predicted at eval
PHASE_B_BOUNDARY_LOSS_WEIGHT = 0.15
PHASE_B_ASPP_RATES = (6, 12, 18)
PHASE_B_CHECKPOINT_NAME = "ctag_seg_source_split_best"
PHASE_B_BASE_CHECKPOINT = MODELS_DIR / f"{MODEL_NAME}_best.pt"

# Loss weights for CTAG seg training
PHASE_B_LOSS_WEIGHTS = {
    "dice": 0.35,
    "tversky": 0.30,
    "focal_bce": 0.20,
    "boundary": 0.15,
}

# ==================== SEG PUSH - target higher Dice / IoU / Precision ====================
# Train on best-quality masks only (RCD-IIUM polygons + CRACK500), higher resolution.
SEG_PUSH_SIZE = 512
SEG_PUSH_EPOCHS = 80
SEG_PUSH_BATCH = 4
SEG_PUSH_LR = 5e-5
SEG_PUSH_RCD_ONLY_TRAIN = True       # exclude RDD from seg push training (weak bbox masks)
SEG_PUSH_USE_BALANCED_SUBSET = False # use all RCD real-mask images, not 10k oversample
SEG_PUSH_CHECKPOINT_NAME = "ctag_seg_push_best"
SEG_PUSH_TVERSKY_ALPHA = 0.75        # higher -> better precision
SEG_PUSH_ENSEMBLE_CTAG_WEIGHT = 0.65 # JMTP + CTAG blend on val
SEG_PUSH_MIN_COMPONENT_AREA = 40

# ==================== AUTOMATED ASSESSMENT (AGMA - no civil engineer labels) ====================
# Ground sampling distance: mm per pixel (adjust per camera setup; document in thesis)
MM_PER_PIXEL = 1.5
SEVERITY_LABELS = ["Hairline", "Low", "Moderate", "High", "Severe"]
# ASTM-style width bands (mm): level 1..5
SEVERITY_WIDTH_MM = [
    (0.0, 0.5),
    (0.5, 2.0),
    (2.0, 5.0),
    (5.0, 12.0),
    (12.0, 1e6),
]
# Simplified PCI deduct by severity level (1-5)
PCI_SEVERITY_DEDUCT = {1: 5, 2: 12, 3: 22, 4: 38, 5: 55}
ASSESSMENT_OUTPUT_DIR = RESULTS_DIR / "assessments"
ASSESSMENT_OUTPUT_DIR.mkdir(exist_ok=True)

# Local free LLM reports (Ollama - https://ollama.com, no API key)
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_TEXT_MODEL = "qwen3.5:4b"  # ollama pull qwen3.5:4b  (CPU-friendly)

# ==================== DATA AUGMENTATION (Section 3.1) ====================
USE_AUGMENTATION = True
AUGMENTATION_CONFIG = {
    "rotation": 10,             # controlled angle; ±10° for all classes
    "brightness": 0.2,
    "contrast": 0.2,            # contrast adjustment (Eq.3)
    "horizontal_flip": True,
    "vertical_flip": False,
    "random_crop_scale_min": 0.8,  # random cropping scale (Section 3.1)
    "gaussian_noise_sigma": 0.05,  # Gaussian noise injection (Eq.2)
}

# ==================== CLASS IMBALANCE ====================
USE_WEIGHTED_SAMPLER = False
USE_CLASS_WEIGHTS = True

# ==================== TRAINING FEATURES ====================
EARLY_STOPPING = True
EARLY_STOPPING_PATIENCE = 25          # More patience - LR 3e-4 converges slower
EARLY_STOPPING_MIN_DELTA = 1e-4
if JOURNAL_FRESH:
    # The journal run finishes 150 epochs unless the operator stops it.
    EARLY_STOPPING = False

# 384px fine-tune of the consolidated checkpoint. Does not replace the 224px run.
FINE_TUNE = os.environ.get("FINE_TUNE") == "1"
TRANSVERSE_WEIGHT_BOOST = 1.0
USE_BALANCED_TYPED_SAMPLER = False
if FINE_TUNE:
    IMAGE_SIZE = 384
    BATCH_SIZE = 2
    GRAD_ACCUM_STEPS = 8
    NUM_EPOCHS = 40
    LEARNING_RATE = 1e-4
    WARMUP_EPOCHS = 1
    SCHEDULER_ETA_MIN = 1e-6
    # Run all 40 epochs. A per-epoch early-stop sync between the GPUs
    # deadlocked the last two-GPU attempt.
    EARLY_STOPPING = False
    EARLY_STOPPING_PATIENCE = 8
    CONSOLIDATED_MODEL = True
    MODEL_NAME = "consolidated_rn50_fpn_transformer_ctag_384"
    TRANSVERSE_WEIGHT_BOOST = 2.0
    USE_BALANCED_TYPED_SAMPLER = True
    if int(os.environ.get("WORLD_SIZE", "1")) >= 2:
        # Two GPUs, batch 2 each, accumulation 4: same effective batch of 16.
        GRAD_ACCUM_STEPS = 4

# SegFormer-B2: hierarchical transformer for the crack mask, plus a 3-class head.
# Own weight folder, so the 224px and 384px checkpoints are left untouched.
SEGFORMER = os.environ.get("SEGFORMER") == "1"
if SEGFORMER:
    IMAGE_SIZE = int(os.environ.get("SEGFORMER_IMAGE_SIZE", "512"))
    BATCH_SIZE = int(os.environ.get("SEGFORMER_BATCH", "1"))
    GRAD_ACCUM_STEPS = int(os.environ.get("SEGFORMER_ACCUM", "8"))
    NUM_EPOCHS = 40
    LEARNING_RATE = 6e-5
    WEIGHT_DECAY = 0.01
    WARMUP_EPOCHS = 2
    SCHEDULER_ETA_MIN = 1e-6
    OPTIMIZER = "adamw"
    EARLY_STOPPING = False
    CONSOLIDATED_MODEL = False
    MODEL_NAME = "segformer_b2_mask_cls"
    TRANSVERSE_WEIGHT_BOOST = 2.0
    USE_BALANCED_TYPED_SAMPLER = True
    PAPER_LOSS_WEIGHTS = {
        "detection": 0.0,
        "classification": 1.0,
        "segmentation": 1.0,
    }
    MODELS_DIR = MODELS_DIR / "segformer"
    RESULTS_DIR = RESULTS_DIR / "segformer"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"SegFormer-B2: {IMAGE_SIZE}px  batch {BATCH_SIZE}  "
        f"accum {GRAD_ACCUM_STEPS}  -> {MODELS_DIR}"
    )

# Crack-direction scans (row, column, diagonal) plus a 3-class head.
# Separate folder, so SegFormer and the ResNet checkpoints stay as they are.
CRACK_SCAN = os.environ.get("CRACK_SCAN") == "1"
if CRACK_SCAN:
    IMAGE_SIZE = int(os.environ.get("CRACK_SCAN_IMAGE_SIZE", "512"))
    BATCH_SIZE = int(os.environ.get("CRACK_SCAN_BATCH", "2"))
    GRAD_ACCUM_STEPS = int(os.environ.get("CRACK_SCAN_ACCUM", "4"))
    NUM_EPOCHS = 40
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 0.01
    WARMUP_EPOCHS = 2
    SCHEDULER_ETA_MIN = 1e-6
    OPTIMIZER = "adamw"
    EARLY_STOPPING = False
    CONSOLIDATED_MODEL = False
    SEGFORMER = False
    MODEL_NAME = "crack_dir_scan"
    TRANSVERSE_WEIGHT_BOOST = 2.0
    USE_BALANCED_TYPED_SAMPLER = True
    PAPER_LOSS_WEIGHTS = {
        "detection": 0.0,
        "classification": 1.0,
        "segmentation": 1.0,
    }
    MODELS_DIR = MODELS_DIR / "crack_scan"
    RESULTS_DIR = RESULTS_DIR / "crack_scan"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"Crack-direction scan: {IMAGE_SIZE}px  batch {BATCH_SIZE}  "
        f"accum {GRAD_ACCUM_STEPS}  epochs {NUM_EPOCHS}  -> {MODELS_DIR}"
    )

# SegFormer plus coordinate attention and a centerline loss.
# Own folder, so the finished SegFormer checkpoint is not overwritten.
SEGFORMER_CA = os.environ.get("SEGFORMER_CA") == "1"
if SEGFORMER_CA:
    SEGFORMER = True
    CRACK_SCAN = False
    IMAGE_SIZE = int(os.environ.get("SEGFORMER_IMAGE_SIZE", "512"))
    BATCH_SIZE = int(os.environ.get("SEGFORMER_BATCH", "2"))
    GRAD_ACCUM_STEPS = int(os.environ.get("SEGFORMER_ACCUM", "4"))
    NUM_EPOCHS = 70
    LEARNING_RATE = 6e-5
    WEIGHT_DECAY = 0.01
    WARMUP_EPOCHS = 2
    SCHEDULER_ETA_MIN = 1e-6
    OPTIMIZER = "adamw"
    EARLY_STOPPING = False
    CONSOLIDATED_MODEL = False
    MODEL_NAME = "segformer_b2_coord_att"
    TRANSVERSE_WEIGHT_BOOST = 2.0
    USE_BALANCED_TYPED_SAMPLER = True
    PAPER_LOSS_WEIGHTS = {
        "detection": 0.0,
        "classification": 1.0,
        "segmentation": 1.0,
    }
    MODELS_DIR = MODELS_DIR / "segformer_ca"
    RESULTS_DIR = RESULTS_DIR / "segformer_ca"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"SegFormer + coordinate attention: {IMAGE_SIZE}px  batch {BATCH_SIZE}  "
        f"accum {GRAD_ACCUM_STEPS}  epochs {NUM_EPOCHS}  -> {MODELS_DIR}"
    )

# SegFormer with a direction mix on every stage and a type head that sees
# across-road, along-road, and diagonal energy. Own folder.
SEGFORMER_DIR = os.environ.get("SEGFORMER_DIR") == "1"
if SEGFORMER_DIR:
    SEGFORMER = True
    # The earlier direction run also used coordinate attention. Step 3 does not.
    SEGFORMER_CA = os.environ.get("SEGFORMER_DIR_WITH_CA", "1") == "1"
    CRACK_SCAN = False
    IMAGE_SIZE = int(os.environ.get("SEGFORMER_IMAGE_SIZE", "512"))
    BATCH_SIZE = int(os.environ.get("SEGFORMER_BATCH", "2"))
    GRAD_ACCUM_STEPS = int(os.environ.get("SEGFORMER_ACCUM", "4"))
    NUM_EPOCHS = 40
    LEARNING_RATE = 6e-5
    WEIGHT_DECAY = 0.01
    WARMUP_EPOCHS = 2
    SCHEDULER_ETA_MIN = 1e-6
    OPTIMIZER = "adamw"
    EARLY_STOPPING = False
    CONSOLIDATED_MODEL = False
    MODEL_NAME = "segformer_b2_direction"
    TRANSVERSE_WEIGHT_BOOST = 2.0
    USE_BALANCED_TYPED_SAMPLER = True
    PAPER_LOSS_WEIGHTS = {
        "detection": 0.0,
        "classification": 1.0,
        "segmentation": 1.0,
    }
    MODELS_DIR = MODELS_DIR / "segformer_dir"
    RESULTS_DIR = RESULTS_DIR / "segformer_dir"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"SegFormer + direction mix: {IMAGE_SIZE}px  batch {BATCH_SIZE}  "
        f"accum {GRAD_ACCUM_STEPS}  epochs {NUM_EPOCHS}  -> {MODELS_DIR}"
    )

# Step 3 trains on the v3 split only. These overrides do not change other runs.
if os.environ.get("STEP3_PHASE_A") == "1":
    NUM_EPOCHS = 100
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 5e-4
    BATCH_SIZE = 4
    GRAD_ACCUM_STEPS = 4
    IMAGE_SIZE = 224
    OPTIMIZER = "adam"
    WARMUP_EPOCHS = 1
    SCHEDULER_ETA_MIN = 1e-4
    EARLY_STOPPING = False
    TRANSVERSE_WEIGHT_BOOST = 1.0
    USE_BALANCED_TYPED_SAMPLER = False
    SEG_DICE_WEIGHT = 0.7
    SEG_BCE_WEIGHT = 0.3
    STEP3_PAPER_SEG_LOSS = True
    CONSOLIDATED_MODEL = True
    MODEL_NAME = "phase_a_v3"
    if os.environ.get("PHASE_A_LR"):
        LEARNING_RATE = float(os.environ["PHASE_A_LR"])
    if os.environ.get("PHASE_A_WARMUP"):
        WARMUP_EPOCHS = int(os.environ["PHASE_A_WARMUP"])
    if os.environ.get("PHASE_A_EPOCHS"):
        NUM_EPOCHS = int(os.environ["PHASE_A_EPOCHS"])
    if os.environ.get("PHASE_A_CLIP"):
        GRAD_CLIP_NORM = float(os.environ["PHASE_A_CLIP"])
else:
    STEP3_PAPER_SEG_LOSS = False

_step3_run = os.environ.get("STEP3_RUN_DIR")
if _step3_run:
    MODELS_DIR = Path(_step3_run) / "models"
    RESULTS_DIR = Path(_step3_run) / "results"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Step 3 output: { _step3_run }")

if os.environ.get("STEP10_MASK_ONLY") == "1":
    PAPER_LOSS_WEIGHTS = {
        "detection": 0.0,
        "classification": 0.0,
        "segmentation": 1.0,
    }
    print("Step 10 mask only: classification loss is off. The checkpoint is the best validation RCD Dice.")

if os.environ.get("STEP4_MODEL_NAME"):
    MODEL_NAME = os.environ["STEP4_MODEL_NAME"]
STEP4_MULTILABEL = os.environ.get("STEP4_MULTILABEL") == "1"
STEP4_TILE = os.environ.get("STEP4_TILE") == "1"

SAVE_BEST_MODEL = True
SAVE_CHECKPOINT_INTERVAL = 5
SAVE_LATEST_CHECKPOINT = True

NUM_WORKERS = 4

# ==================== LOGGING ====================
LOG_INTERVAL = 10
VALIDATE_INTERVAL = 1
PLOT_RESULTS = True

# ==================== MULTI-GPU ====================
# Disabled - DataParallel causes CUDA misaligned-address crashes on this host.
USE_MULTI_GPU = False
NUM_GPUS = torch.cuda.device_count()
print(f"Number of GPUs available: {NUM_GPUS}")
print(f"Multi-GPU training: {USE_MULTI_GPU}")

# ==================== PAPER TARGET METRICS (Table 12 - With Transformer) ====================
PAPER_TARGET_METRICS = {
    "detection_precision": 94.3,
    "detection_recall": 95.1,
    "detection_f1": 94.4,
    "detection_iou": 93.2,
    "classification_precision": 94.8,
    "classification_recall": 94.2,
    "classification_f1": 94.5,
    "segmentation_iou": 92.3,
    "segmentation_dice": 94.7,
    "segmentation_precision": 91.5,
    "segmentation_recall": 90.7,
}
