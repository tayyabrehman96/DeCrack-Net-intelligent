<p align="center">
  <a href="#about">About</a> ·
  <a href="#start">Start</a> ·
  <a href="#view">View</a> ·
  <a href="#review">Review</a> ·
  <a href="#machine">Machine</a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white">
  <img alt="Ultralytics" src="https://img.shields.io/badge/Ultralytics-8.4.220-111F68?style=for-the-badge">
  <img alt="Transformers" src="https://img.shields.io/badge/Transformers-5.23.0-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black">
  <img alt="Gradio" src="https://img.shields.io/badge/Gradio-F97316?style=for-the-badge">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white">
</p>

<p align="center">
  <img alt="Operating system" src="https://img.shields.io/badge/OS-Ubuntu%2026.04.1%20LTS-E95420?style=for-the-badge&logo=ubuntu&logoColor=white">
  <img alt="CPU" src="https://img.shields.io/badge/CPU-Xeon%20W--2275-0071C5?style=for-the-badge&logo=intel&logoColor=white">
  <img alt="RAM" src="https://img.shields.io/badge/RAM-123%20GiB-1F6FEB?style=for-the-badge">
  <img alt="GPU" src="https://img.shields.io/badge/GPU-2×%20Quadro%20RTX%204000-76B900?style=for-the-badge&logo=nvidia&logoColor=white">
</p>

# TRACE-Pave v2

RoadPav is the desktop application. TRACE-Pave v2 is the journal engine: **YOLO11-s** reads the crack type and the boxes, and **SegFormer-B2 trained for masks only** reads the crack pixels. Width, PCI, and the maintenance line are a fixed rule on those outputs.

This repository holds the training code, the grouped split, the frozen result tables, the two seed-42 weights, and the desktop application. The comparison target is Ashraf et al., *Construction Materials* 2024, 4, 659–680.

## About

This work has been carried out at [Department of Information Engineering and Computer Science and Mathematics](https://www.disim.univaq.it) , [Università degli Studi dell'Aquila](https://www.univaq.it) , L'Aquila, Italy.
| | |
|---|---|
| **Tayyab Rehman** | Ph.D. researcher and corresponding author. Department of Information Engineering, Computer Science and Mathematics (DISIM), Università degli Studi dell'Aquila, Via Vetoio, 67100 L'Aquila, Italy. [tayyab.rheman@graduate.univaq.it](mailto:tayyab.rheman@graduate.univaq.it) |
| **Giovanni De Gasperis** | Professor and advisor. Department of Information Engineering, Computer Science and Mathematics (DISIM), Università degli Studi dell'Aquila, Via Vetoio, 67100 L'Aquila, Italy. [giovanni.degasperis@univaq.it](mailto:giovanni.degasperis@univaq.it) |

The work was done at DISIM, Università degli Studi dell'Aquila. The manuscript is not in this repository. The earlier workshop system is a separate repository and uses a different pair of models.

## Start

Python 3.10 or newer. After cloning, pull the weights, install, and open the console.

```bat
git lfs install
git lfs pull
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd desktop
python roadpav_desktop.py
```

The page is `http://127.0.0.1:7860`. On Linux or macOS, activate with `source .venv/bin/activate`. `git lfs pull` is required: without it the `.pt` files are pointer text.

Score one photograph from `desktop/` without opening the window:

```python
from PIL import Image
from journal_engine import JournalEngine

engine = JournalEngine()
report = engine.predict(Image.open("road.jpg").convert("RGB"))
print(report["classification"]["class"], report["classification"]["confidence_pct"])
print(report["maintenance"]["maintenance_action"])
```

Training commands are under [Restart the study](#restart-the-study).

## View

RoadPav, journal edition, December 2026. The photograph is a field image. YOLO11-s supplies the crack type from the highest box. SegFormer-B2 supplies the red mask. PCI, severity, and the maintenance line use a fixed 1.5 mm per pixel. That scale is not a field calibration, and the treatment line is illustrative.

![RoadPav survey console. A longitudinal crack is marked in red on the distress map. PCI reads 41.4, coverage 2.42 percent, severity L5, maintenance full-depth reclamation.](docs/figures/roadpav_dashboard.png)

## Review

Clean grouped split, seed 776. Ours is YOLO11-s for type and boxes, and SegFormer-B2 mask-only for pixels. The full tables, intervals, and source files are in [Results](#results).

| Check | Ours | Base method rebuilt |
|---|---:|---:|
| Crack-type F1, n=563 | **80.9 ± 1.0** | 61.6 |
| Dice, pooled (per image) | **87.1 (78.5)** | 73.8 (64.2) |
| Detection mAP@0.5, n=297 | **41.0 ± 1.3** | 34.4 |
| Time, one image, idle GPU | 51.6 ms | 18.5 ms |
| Parameters | **36.8 M** | 58.7 M |

## Machine

GitHub’s language bar counts file types in the repository. It shows Python because the code is Python. The training stack and the machine are these.

| | |
|---|---|
| Language | Python 3.10+ |
| Frameworks | PyTorch, torchvision, Ultralytics 8.4.220, Hugging Face Transformers 5.23.0, Gradio, OpenCV, Pillow, NumPy |
| Operating system | Ubuntu 26.04.1 LTS |
| CPU | Intel Xeon W-2275 @ 3.30 GHz, 28 logical processors |
| Memory | 123 GiB |
| GPU | Two NVIDIA Quadro RTX 4000, 8 GB each, one job on each card |
| Desktop station | CPU or CUDA. The screenshot above was taken on CPU. |

## On this page

1. [Three views](#three-views) — data, training, and one survey
2. [Stack](#stack) — libraries and the versions used on the training machine
3. [Code you can run](#code-you-can-run)
4. [Datasets](#datasets) — counts and both splits
5. [Models](#models) — YOLO11-s, SegFormer-B2, Phase A, RetinaNet
6. [Results](#results) — fair split, protocol, CRACK500
7. [Run the desktop](#run-the-desktop)
8. [Restart the study](#restart-the-study)
9. [Repository map](#repository-map)

## Three views

The study is three short pictures. The first is the data. The second is training and the validation choice. The third is one survey in the desktop.

**1. Data.** RCD and RDD feed both splits. CRACK500 is an external mask test only.

```mermaid
flowchart LR
  RCD[RCD-IIUM · 1,871] --> G[Grouped split · seed 776]
  RDD[RDD2022 · 2,000] --> G
  RCD --> P[Protocol split · seed 42]
  RDD --> P
  C500[CRACK500 · 1,124] --> EXT[External mask test]
```

**2. Training.** The grouped split trains four models. Validation picks the pair that ships.

```mermaid
flowchart LR
  G[Grouped split] --> YOLO[YOLO11-s]
  G --> B2[SegFormer-B2]
  G --> PA[Phase A]
  G --> RN[RetinaNet]
  YOLO --> CH[Validation choice]
  B2 --> CH
  CH --> SHIP[Seed-42 weights]
```

On the grouped validation set the type winner is YOLO11-s (macro F1 81.0 versus SegFormer 78.3, n=504). The mask winner is SegFormer-B2 (Dice 80.15 versus B3 79.78, n=209, three seeds).

**3. One survey.** The photograph is not resized before the models. YOLO names the type. SegFormer paints the mask. A rule writes PCI and the maintenance line.

```mermaid
flowchart LR
  IMG[Photograph] --> YOLO[YOLO11-s · 640]
  IMG --> B2[SegFormer-B2 · 512]
  YOLO --> TYPE[Highest box]
  B2 --> MASK[Mask · threshold 0.45]
  TYPE --> RULE[PCI and maintenance]
  MASK --> RULE
  RULE --> APP[RoadPav]
```

The shipped files are `weights/yolo11s_rcd_rdd_seed42.pt` and `weights/segformer_b2_maskonly_seed42.pt`.

## Stack

| Layer | Library | Role in this repo |
|---|---|---|
| Language | Python 3.10+ | Training, scoring, and the desktop |
| Tensors | PyTorch, torchvision | SegFormer, Phase A, image normalize |
| Detection | Ultralytics 8.4.220 on the training machine | YOLO11-s train and predict |
| Encoder | Hugging Face Transformers 5.23.0 on the training machine | MiT-B2 / SegFormer |
| Desktop | Gradio | Upload, survey page, reports |
| Images | OpenCV, Pillow, NumPy | Masks, boxes, geometry |
| Tables | the CSV and JSON files in `results/final/` | Frozen scores, no extra dashboard |

`requirements.txt` asks for those packages at the minimum versions that load the weights. The two version numbers above are what the training server actually ran.

## Code you can run

Score one image with the shipped weights. From `desktop/`:

```python
from PIL import Image
from journal_engine import JournalEngine

engine = JournalEngine()
report = engine.predict(Image.open("road.jpg").convert("RGB"))

print(report["classification"]["class"], report["classification"]["confidence_pct"])
print("coverage %", report["segmentation"]["coverage_pct"])
print(report["maintenance"]["maintenance_action"])
for box in report["boxes"]:
    print(box["class"], round(box["confidence"], 3), box["xyxy"])
```

The same two calls the engine makes, if you want them without the PCI rule:

From the repository root, the box call on its own:

```python
from ultralytics import YOLO

yolo = YOLO("weights/yolo11s_rcd_rdd_seed42.pt")
pred = yolo.predict("road.jpg", imgsz=640, conf=0.001, verbose=False)[0]
if pred.boxes is None or len(pred.boxes) == 0:
    print("no box")
else:
    best = max(pred.boxes, key=lambda b: float(b.conf[0]))
    print(int(best.cls[0]), float(best.conf[0]), best.xyxy[0].tolist())
```

From `code/`, so `model_segformer.py` imports:

```python
import os
os.environ["SEGFORMER_CONFIG"] = "../weights/mit_b2_config.json"

import torch
from model_segformer import SegFormerCrackModel

model = SegFormerCrackModel(num_classes=3, pretrained=False)
state = torch.load("../weights/segformer_b2_maskonly_seed42.pt", map_location="cpu", weights_only=False)
model.load_state_dict(state, strict=True)
model.eval()
```

Open the survey page:

```bat
cd desktop
python roadpav_desktop.py
```

Train the mask model again, from `code/`, after the images are in `code/data/` and the split lists are the ones in this repo:

```bat
set SEGFORMER=1
set SEGFORMER_BACKBONE=nvidia/mit-b2
set STEP10_MASK_ONLY=1
set STEP4_MODEL_NAME=segformer_b2_maskonly
set SEGFORMER_IMAGE_SIZE=512
set SEGFORMER_BATCH=2
set SEGFORMER_ACCUM=8
set SPLIT_MANIFEST_DIR=..\results\split_manifests_grouped_v3
python train.py --val-only
python train.py
```

`--val-only` scores the validation split. `python train.py` trains. `--eval-only` scores a saved checkpoint. YOLO11-s is trained with Ultralytics at 640 px for 100 epochs, not with `train.py`. The full environment for Phase A is in [Restart the study](#restart-the-study).

## Datasets

Raw images are not in this repository. Download them from the publishers and keep their licences. Paths and class maps are in [DATASETS.md](DATASETS.md). The loader is `code/data_loader.py`.

| Dataset | What it supplies | Images in this study | Classes | Where to get it |
|---|---|---:|---|---|
| RCD-IIUM | Image, crack type, polygon mask | 1,871 local Roboflow files (the base paper lists 2,210) | 0 alligator, 1 longitudinal, 2 transverse | [GitHub](https://github.com/ArselanAshraf/RCD-IIUM-Road-Crack-Detection-Dataset-) |
| RDD2022 | Image and YOLO boxes. D40 potholes are dropped. | 2,000 after the D00/D10/D20 filter and the cap (the base paper used RDD2020) | D00 longitudinal, D10 transverse, D20 alligator | [Kaggle](https://www.kaggle.com/datasets/aliabdelmenam/rdd-2022) |
| CRACK500 | Binary crack mask. No type label, so it never trains the type head. | 1,124 official test images for the external check | crack / background | [Kaggle](https://www.kaggle.com/datasets/pauldavid22/crack50020220509t090436z001) |

RDD class ids inside a YOLO label file are not the same order as RCD. The loader maps both onto alligator / longitudinal / transverse before any model sees them.

### Grouped split, seed 776

This is the split used to choose the models and to report the fair test. A group is one source photograph. Augmented copies and near-duplicate frames stay in the same partition, so a test image is not a transformed copy of a training image. The search tried 1,000 seeds. Seed 776 is the one that kept every class within the group allowance and the image-share band. There are 2,364 groups. The largest group has 74 images. Ten groups were moved to meet the rule. The lists are `results/split_manifests_grouped_v3/train.json`, `val.json`, and `test.json`.

Counts below are images. The triple is train / validation / test.

| Set | Alligator | Longitudinal | Transverse | Total |
|---|---:|---:|---:|---:|
| RCD-IIUM | 958 (737 / 82 / 139) | 750 (550 / 103 / 97) | 163 (109 / 24 / 30) | 1,871 |
| RDD2022 | 686 (487 / 103 / 96) | 914 (639 / 133 / 142) | 400 (282 / 59 / 59) | 2,000 |
| Both | 1,644 | 1,664 | 563 | 3,871 |

Test crack-type n is 563 (266 RCD + 297 RDD). Mask scores use the 266 RCD test images that have a real polygon. RDD has no pixel mask, so it is not in the Dice table. Validation crack-type n is 504. Validation RCD masks n is 209.

Local layout:

```text
code/data/rcd_iium/
code/data/rdd_2022/
code/data/crack_500/
```

### Protocol split, seed 42

This split repeats the published setup: images are augmented to 10,000 rows, then the rows are split at random. Train 7,000, validation 1,500, test 1,500. Of the 1,500 test rows, 1,232 share a source image with training. Those numbers describe that protocol. They are not the fair benchmark. On that protocol the validation crack-type winner is SegFormer-B2 (macro F1 95.06 versus YOLO 91.83, n=1,500). The held-out test was not re-scored after that choice. On the grouped split the validation winner is YOLO (81.0 versus 78.3, n=504). The desktop ships the grouped-split winner.

## Models

Three classes in every head: alligator, longitudinal, transverse.

### YOLO11-s — crack type and boxes

| Item | Value |
|---|---|
| Code | Ultralytics YOLO11-s. Training is not `train.py`. |
| Start | COCO `yolo11s.pt` |
| Input | 640 px, the original file, no pre-resize in the desktop |
| Schedule | 100 epochs, seeds 42, 1, and 2, on RCD+RDD |
| Type rule | Class of the single highest box. The predict confidence is 0.001, so a weak box can still name the type. |
| Drawn box | Confidence at least 0.25 |
| Empty case | If the top box is missing or below 0.25 and the mask has no crack pixels, the reading is "no crack" |
| Parameters | 9,428,953 |
| Time | 14.12 ms per image, batch 1, fp32, idle Quadro RTX 4000, 500 timed images after 100 warmup |
| Wall clock | Seed 42: 0.875 h. Seed 1: 0.875 h. Seed 2: 0.856 h. Ultralytics timer at epoch 100. |
| File | `weights/yolo11s_rcd_rdd_seed42.pt` |

On the grouped test set the YOLO pipeline returned a box at confidence 0.001 for every image (fallback count 0 of 563).

### SegFormer-B2 mask-only — crack pixels

| Item | Value |
|---|---|
| Encoder | MiT-B2, ImageNet, four stages, channels 64, 128, 320, 512 |
| Decoder | All-MLP SegFormer head. Each stage is projected to 768 channels, fused, and upsampled to the input size. |
| Class head in the file | Present (`cls_head`, 381 tensors in total: 364 encoder, 13 decoder, 4 class). The desktop does not use it. Type comes from YOLO. |
| Loss | Segmentation only. Classification and detection weights are 0 (`STEP10_MASK_ONLY=1`). |
| Input | 512×512, bilinear resize, ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` |
| Threshold | 0.45, chosen on validation. The stored value is 0.44999999999999996. |
| Why B2 | Grouped validation RCD Dice, mean of seeds 42, 1, 2, n=209: B2 80.15, B3 79.78. The per-image Dice difference B3−B2 includes zero. |
| Parameters | 27,349,956 |
| Time | 37.43 ms per image, same idle-GPU measurement as YOLO |
| File | `weights/segformer_b2_maskonly_seed42.pt` plus `weights/mit_b2_config.json` |

Together the two networks are 36,778,909 parameters and 51.55 ms per image on one idle Quadro RTX 4000. An earlier timing taken while the other GPU was busy (14.24 / 38.01 / 52.26 ms) is kept in `final_numbers.json` and is not the idle figure.

### Phase A — the rebuilt base-method row

ResNet-50 backbone, FPN, a ViT on the FPN map, a ResNet-34 classification branch, and a U-Net decoder. Input 224 px. The final run is Adam, learning rate 3×10⁻⁴, warmup 5 epochs, 100 epochs, batch 4, gradient clip 1.0. The detection head regresses one averaged box. It is not a RetinaNet, and it is not the detection number in the tables. Parameters 58,721,677. Time 18.49 ms at 224 px on the same idle GPU. The training log for this 100-epoch run spans 5 h 9 min; the 100 epoch bars inside the log sum to 4 h 51 min. A 150-epoch check picked epoch 112 and gained 0.97 on the validation composite (65.51 versus 64.54), so the 100-epoch checkpoint stayed and was not scored again on the test set.

### RetinaNet — the detection baseline

ResNet-50-FPN. The row in the fair table is the COCO-initialized run with horizontal flip, 100 epochs, seeds 42, 1, and 2. Confidence for that F1 was chosen on validation. Other RetinaNet runs (ImageNet 30 epochs, ImageNet SGD, ImageNet Adam, COCO 30 epochs) are note rows in `results/final/final_results.md`. Their log-file wall times:

| Run | Wall span of the log |
|---|---|
| ImageNet, 30 epochs, seed 42 | 1 h 51 min, including one failed start in the same file |
| ImageNet, SGD, 100 epochs, seed 42 | 5 h 01 min |
| ImageNet, Adam, 100 epochs, seed 42 | 4 h 45 min |
| COCO, 30 epochs, seed 42 | 1 h 38 min |
| COCO, flip, 100 epochs, seed 42 | 2 h 48 min after the 30-epoch log closed (the file itself was opened earlier) |
| COCO, flip, seeds 1 and 2 | 8 h 48 min in one log, about 4 h 24 min each |

## Results

Percentages. Higher is better except time. "Ours" on the clean split is YOLO11-s for type and boxes, and SegFormer-B2 mask-only for pixels, mean ± sample standard deviation over seeds 42, 1, and 2. The base method on the clean split is Phase A for type and masks, and the COCO-flip RetinaNet for detection. Intervals are 1,000-draw group bootstraps. Full precision and the file each number came from are in `results/final/final_numbers.json`. The table the manuscript uses is `results/final/main_comparison_table.csv`.

### Main comparison

| Task | Metric | Published base paper | Base method, their protocol | Ours, their protocol | Base method, clean split | Ours, clean split | Gain on the clean split |
|---|---|---:|---:|---:|---:|---:|---|
| Crack type | F1 | 94.5 | 85.2 | **94.5** | 61.6 | **80.9 ± 1.0** | **+19.3** (12.9 to 25.8) |
| Crack type | Accuracy | 94.5 from their Fig. 5, all 10,000 rows | 85.1 | **94.5** | 66.4 | **82.8 ± 0.8** | **+16.3** (11.7 to 21.3) |
| Crack type | Transverse F1 | 96.8 | 86.9 | **94.5** | 38.5 | **73.3 ± 2.4** | **+34.8** |
| Detection | F1 | 94.4 | not run | 93.4 on all 10,000 rows | 42.3 | **46.1 ± 0.5** | **+3.7** (1.0 to 6.4) |
| Detection | mAP@0.5 | — | not run | **95.5** on all 10,000 rows | 34.4 | **41.0 ± 1.3** | **+6.6** (3.3 to 10.0) |
| Segmentation | Dice, pooled (per image) | 94.7 | 69.9 (65.0) | 92.3 (86.9) | 73.8 (64.2) | **87.1 (78.5)** | **+13.3 pooled, +14.3 per image** (9.8 to 20.0) |
| Speed | ms / image, batch 1 | 135 on an RTX 3090 | 18.5 | 51.6 | 18.5 | 51.6 | 33.1 ms slower |
| Size | Parameters | not reported | 58.7 M | **36.8 M** | 58.7 M | **36.8 M** | 21.9 M smaller |

Background pixel accuracy is not a crack score. About 85% of an RCD image is background, so an empty mask already looks accurate. The published Dice 94.7 and IoU 92.3 sit above the ceiling implied by that paper's own precision 91.5 and recall 90.7.

Held-out protocol accuracy, n=1,500, seed 42, largest-area label, rows true and columns predicted in order alligator, longitudinal, transverse:

| Model | Accuracy | Per-class recall | Confusion |
|---|---:|---|---|
| Phase A | 85.1 | 86.0 / 80.9 / 89.2 | [[429, 50, 20], [54, 450, 52], [10, 38, 397]] |
| SegFormer-B2 | 94.5 | 97.4 / 93.2 / 92.8 | [[486, 10, 3], [25, 518, 13], [4, 28, 413]] |

<details>
<summary><b>Fair test, grouped split</b> — type, mask, and detection tables</summary>

### Fair test, grouped split

Crack type, macro F1, n=563. Phase A is seed 42. The other two columns are three seeds.

| Slice | n | Phase A | SegFormer-B2 | YOLO pipeline |
|---|---:|---:|---:|---:|
| All | 563 | 61.6 | 77.7 ± 1.4 | 80.9 ± 1.0 |
| RCD | 266 | 72.2 | 85.1 ± 1.8 | 92.5 ± 0.4 |
| RDD | 297 | 51.2 | 70.9 ± 1.7 | 72.7 ± 1.8 |

YOLO minus Phase A, macro F1: 19.30, interval 12.86 to 25.80. YOLO minus SegFormer-B2: 3.19, interval −0.10 to 7.14. McNemar tests, one per seed, are in `results/final/final_results.md`.

Per-class F1 on the same 563 images:

| Model | Alligator | Longitudinal | Transverse |
|---|---:|---:|---:|
| Phase A | 76.3 | 69.9 | 38.5 |
| SegFormer-B2 | 86.2 ± 1.3 | 81.3 ± 1.7 | 65.5 ± 3.8 |
| YOLO pipeline | 86.1 ± 0.3 | 83.2 ± 1.1 | 73.3 ± 2.4 |

Masks, 266 RCD test polygons. Per-image Dice is the mean of each image. Pooled Dice is one score from the summed pixels.

| Metric | Phase A | SegFormer-B2 |
|---|---:|---:|
| Dice, per image | 64.2 | 73.6 ± 0.7 |
| Dice, pooled | 73.8 | 82.5 ± 0.8 |
| IoU, per image | 51.6 | 61.4 ± 0.9 |
| IoU, pooled | 58.5 | 70.3 ± 1.1 |

The main-comparison Dice 87.1 (78.5) is the clean-split figure used in the summary table. The block above is the same test, reported as mean ± std in `final_results.md`. Both files are the frozen record. Read the `source` field in `final_numbers.json` before quoting a third decimal.

Detection, RDD test, n=297, three seeds. F1 uses each seed's validation-chosen confidence.

| Model | F1 at chosen confidence | F1 at 0.50 | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| YOLO11-s | 46.1 ± 0.5 | 36.1 ± 0.7 | 41.0 ± 1.3 | 17.5 ± 0.4 |
| RetinaNet, COCO flip | 42.3 ± 0.5 | 40.5 ± 3.1 | 34.4 ± 0.5 | 14.4 ± 0.3 |

Per-class detection F1 and per-country tables are in `results/final/final_results.md`.

</details>

<details>
<summary><b>CRACK500 external test</b> — 1,124 images, seed 42</summary>

### CRACK500, external, n=1,124, seed 42, pixel tolerance 0

Name overlap with the training images was checked. The verdict is **name match only, no overlap**.

| Model | Threshold from validation | Per-image F1 | Pooled F1 | Pooled ODS | ODS threshold | OIS |
|---|---:|---:|---:|---:|---:|---:|
| SegFormer-B2, the shipped mask model | 0.71 | 71.04 | 74.47 | 74.48 | 0.69 | 74.53 |
| SegFormer-B2 trained on CRACK500 only | 0.52 | 70.41 | 74.16 | 74.17 | 0.56 | 74.16 |

The Step 12 ODS, which maximises mean per-image F1 (B2 71.06 at 0.67), is a different number and is stored beside these. Do not swap them.

</details>

## Run the desktop

Python 3.10 or newer.

```bat
git lfs install
git lfs pull
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd desktop
python roadpav_desktop.py
```

On Linux or macOS, activate with `source .venv/bin/activate`. The page is `http://127.0.0.1:7860`. After a clone, `git lfs pull` is required: without it the `.pt` files are pointer text and the app will not load.

`desktop/run_desktop.bat` creates a virtual environment and installs the same requirements. Details of the survey rules are in [docs/RUN_DESKTOP.md](docs/RUN_DESKTOP.md).

## Restart the study

A new machine can repeat the fair benchmark from the public data and the split lists in this repository. The training machine was an Intel Xeon W-2275 (28 logical processors), 123 GiB RAM, Ubuntu 26.04.1 LTS, and two Quadro RTX 4000 8 GB cards, one job on each card.

### 1. Code and weights

```bash
git clone https://github.com/tayyabrehman96/DeCrack-Net-intelligent.git
cd DeCrack-Net-intelligent
git lfs install
git lfs pull
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Images

Download RCD-IIUM, RDD2022, and CRACK500 from the links above. Place them in `code/data/rcd_iium`, `code/data/rdd_2022`, and `code/data/crack_500`. Do not re-draw the split. Point the loader at the lists already in the repo:

```bash
export SPLIT_MANIFEST_DIR="$PWD/results/split_manifests_grouped_v3"
```

Windows `cmd`:

```bat
set SPLIT_MANIFEST_DIR=%CD%\results\split_manifests_grouped_v3
```

### 3. Mask model

From `code/`:

```bat
set SEGFORMER=1
set SEGFORMER_BACKBONE=nvidia/mit-b2
set STEP10_MASK_ONLY=1
set STEP4_MODEL_NAME=segformer_b2_maskonly
set SEGFORMER_IMAGE_SIZE=512
set SEGFORMER_BATCH=2
set SEGFORMER_ACCUM=8
set SPLIT_MANIFEST_DIR=..\results\split_manifests_grouped_v3
python train.py
```

`SEGFORMER=1` builds SegFormer-B2. `STEP10_MASK_ONLY=1` turns the classification and detection losses off. The checkpoint to keep is the best validation RCD Dice. The first run downloads `nvidia/mit-b2`. Score the test split once, after the validation choice is fixed. Seeds 1 and 2 are the same command with the seed flag your run directory uses (`STEP3_SEED` in the experiment notes). The shipped file is seed 42.

### 4. YOLO11-s

Ultralytics, image size 640, 100 epochs, the same grouped lists, seeds 42, 1, and 2, starting from COCO `yolo11s.pt`. Predict at confidence 0.001 and take the highest box. The three finished runs took 0.875 h, 0.875 h, and 0.856 h.

### 5. Phase A baseline

```bat
set STEP3_PHASE_A=1
set PHASE_A_LR=0.0003
set PHASE_A_WARMUP=5
set PHASE_A_EPOCHS=100
set SPLIT_MANIFEST_DIR=..\results\split_manifests_grouped_v3
python train.py
```

### 6. Read a number back

Open `results/final/final_numbers.json`. Each entry has the split, the count, the metric, the seed, and the file it was copied from. `results/final/main_comparison_table.csv` is the summary table. `results/final/final_results.md` has the per-class, per-country, and McNemar tables.

Command-level notes for the same steps are also in [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Repository map

| Path | What it is |
|---|---|
| `desktop/` | RoadPav survey application |
| `weights/` | Seed-42 YOLO11-s, seed-42 SegFormer-B2, MiT-B2 config, model card |
| `code/` | `train.py`, `data_loader.py`, `model_segformer.py`, `model.py`, `config.py` |
| `results/final/` | Frozen tables and `final_numbers.json` |
| `results/split_manifests_grouped_v3/` | Train, validation, and test lists, seed 776 |
| `DATASETS.md` | Download links and class maps |
| `docs/RUN_DESKTOP.md` | Install and survey rules |
| `docs/REPRODUCE.md` | Retrain commands and wall-clock times |
| `docs/figures/roadpav_dashboard.png` | Survey console in [View](#view) |
