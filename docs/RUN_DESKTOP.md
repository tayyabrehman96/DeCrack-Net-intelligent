# Run the desktop application

The application is RoadPav. The engine is TRACE-Pave v2: YOLO11-s for crack type and boxes, SegFormer-B2 for the crack mask.

## Install

From the repository root, with Python 3.10 or newer:

```bash
python -m venv .venv
```

Windows:

```bat
.venv\Scripts\activate
pip install -r requirements.txt
cd desktop
python roadpav_desktop.py
```

Linux or macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
cd desktop
python roadpav_desktop.py
```

The window opens at `http://127.0.0.1:7860`.

On Windows you can also double-click `desktop/run_desktop.bat` after the packages are installed.

## What a survey does

1. Upload one pavement photograph. The image is not resized before the models run.
2. YOLO11-s runs at 640 px, confidence 0.001. The crack type is the class of the highest box. Class order is alligator, longitudinal, transverse.
3. A box is drawn only when its confidence is at least 0.25. The type still uses the highest box when that box is below 0.25 and the mask contains a crack.
4. SegFormer-B2 runs at 512 px with ImageNet normalization. The mask threshold is 0.45.
5. If the highest box is missing or below 0.25 and the mask finds no crack, the reading is "No crack found."
6. Width, PCI, and the maintenance line use a fixed 1.5 mm per pixel. That scale is not a surveyed calibration. Change it with the slider only when you know the photograph scale.

The first launch loads both weights. On a CPU that takes about half a minute. Later surveys reuse the loaded models.

## Weights

| File | Role |
|---|---|
| `weights/yolo11s_rcd_rdd_seed42.pt` | YOLO11-s, seed 42, RCD+RDD |
| `weights/segformer_b2_maskonly_seed42.pt` | SegFormer-B2 mask, seed 42 |
| `weights/mit_b2_config.json` | MiT-B2 architecture, so the mask model loads without a download |
| `weights/model_card.json` | Thresholds and the clean-split scores printed with the weights |
