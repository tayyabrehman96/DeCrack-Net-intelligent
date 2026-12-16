# TRACE-Pave v2

RoadPav is the desktop application. TRACE-Pave v2 is the journal engine behind it: **YOLO11-s** assigns the crack type and the boxes, and **SegFormer-B2** (mask only) assigns the crack pixels.

This repository is the code, the frozen result tables, the grouped split, the two seed-42 weights, and the desktop application. The manuscript is not included. The earlier workshop system is published separately and is not this release.

## Run the application

```bat
pip install -r requirements.txt
cd desktop
python roadpav_desktop.py
```

Full steps, including the virtual environment, are in [docs/RUN_DESKTOP.md](docs/RUN_DESKTOP.md).

## What is in the repository

| Path | Contents |
|---|---|
| `desktop/` | Gradio survey. Upload one image. Mask, boxes, PCI, and a maintenance line. |
| `weights/` | `yolo11s_rcd_rdd_seed42.pt` and `segformer_b2_maskonly_seed42.pt` |
| `code/` | Training and data code (`train.py`, `data_loader.py`, `model_segformer.py`, `config.py`) |
| `results/final/` | Frozen comparison tables and `final_numbers.json` |
| `results/split_manifests_grouped_v3/` | Train, validation, and test lists, grouped split, seed 776 |
| `docs/REPRODUCE.md` | How to retrain, and the wall-clock times of the runs that produced these weights |

The SegFormer file is larger than GitHub's 100 MB limit, so both weights are stored with Git LFS. After cloning, install Git LFS and run `git lfs pull` if the `.pt` files are still pointer text.

## Reading a score

Clean-split figures stored with the weight card, grouped split seed 776:

| Output | Score |
|---|---|
| Crack type F1 | 80.9 |
| Dice | 78.5 |
| mAP@0.5 | 41.0 |

Every other number is in `results/final/final_numbers.json` with its split, count, metric, seed, and source file. Width in the desktop uses 1.5 mm per pixel. That scale is not a field calibration.

## Reproduce

Dataset links and the folder layout are in [DATASETS.md](DATASETS.md). Training commands are in [docs/REPRODUCE.md](docs/REPRODUCE.md).

The mask model:

```bat
cd code
set SEGFORMER=1
set SEGFORMER_BACKBONE=nvidia/mit-b2
set STEP10_MASK_ONLY=1
set STEP4_MODEL_NAME=segformer_b2_maskonly
set SPLIT_MANIFEST_DIR=..\results\split_manifests_grouped_v3
python train.py
```

YOLO11-s is trained with Ultralytics at image size 640 for 100 epochs on the same split. The three seeds took 0.875 h, 0.875 h, and 0.856 h.
