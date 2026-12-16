# Reproduce the journal runs

The numbers in `results/final/` are the frozen journal results. A reviewer can read them without retraining. Retraining needs the public datasets, the grouped split, and a GPU.

## Machine the runs used

The training machine was `mamp.aquila.infn.it`:

- CPU: Intel Xeon W-2275 @ 3.30 GHz, 28 logical processors
- RAM: 123 GiB
- OS: Ubuntu 26.04.1 LTS
- GPUs: two Quadro RTX 4000, 8 GB each. One job per GPU.

## Datasets

Raw images are not in this repository. Download them from the links in `DATASETS.md` and place them under `code/data/` as `rcd_iium`, `rdd_2022`, and `crack_500`.

The journal selection split is the grouped split, seed 776:

```text
results/split_manifests_grouped_v3/train.json
results/split_manifests_grouped_v3/val.json
results/split_manifests_grouped_v3/test.json
```

Point the code at that folder:

```bash
set SPLIT_MANIFEST_DIR=..\results\split_manifests_grouped_v3
```

On Linux, use `export SPLIT_MANIFEST_DIR=...`.

## Final system

Crack type and boxes: YOLO11-s, 100 epochs, seeds 42, 1, and 2, images of RCD and RDD. The shipped weight is seed 42.

Mask: SegFormer-B2, mask loss only, 512 px, seed 42. The validation choice was B2 over B3 on the grouped validation set (mean RCD Dice 80.15 versus 79.78, n=209, seeds 42, 1, 2).

Clean-split scores stored with the weight card: crack-type F1 80.9, Dice 78.5, mAP@0.5 41.0. Each score in `results/final/final_numbers.json` names its split, n, metric, and source file.

## Wall-clock time read from the logs

YOLO11-s, from the Ultralytics timer at epoch 100:

| Seed | Time |
|---|---|
| 42 | 0.875 h |
| 1 | 0.875 h |
| 2 | 0.856 h |

RetinaNet logs have no timer. These are log-file creation to last write:

| Run | Span |
|---|---|
| 30 epochs, seed 42 | 1 h 51 min |
| 100 epochs, SGD, seed 42 | 5 h 01 min |
| 100 epochs, Adam, seed 42 | 4 h 45 min |
| COCO, 30 epochs, seed 42 | 1 h 38 min |
| COCO flip, 100 epochs, seed 42 | file lifetime 4 h 26 min; 2 h 48 min after the 30-epoch log closed |
| COCO flip, seeds 1 and 2 | 8 h 48 min together, about 4 h 24 min each |

Base-MTL v3, Phase A, learning rate 0.0003, 100 epochs, warmup 5: the training log spans 5 h 9 min. The 100 epoch bars inside that log sum to 4 h 51 min.

## Train the mask model

From `code/`, after the data and the split manifest are in place:

```bash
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

`SEGFORMER=1` selects SegFormer-B2 in `config.py`. `STEP10_MASK_ONLY=1` turns classification and detection loss off. The best checkpoint is the best validation RCD Dice.

The encoder starts from `nvidia/mit-b2`. The first training run downloads that weight. The desktop does not need the download: `weights/mit_b2_config.json` builds the same network and `segformer_b2_maskonly_seed42.pt` fills it.

## Train YOLO11-s

YOLO training uses Ultralytics, not `train.py`. The journal run was YOLO11-s, image size 640, 100 epochs, on the same grouped split. The three seed times above are that run. The shipped file is `weights/yolo11s_rcd_rdd_seed42.pt`.

## Phase A baseline

```bash
set STEP3_PHASE_A=1
set PHASE_A_LR=0.0003
set PHASE_A_WARMUP=5
set PHASE_A_EPOCHS=100
set SPLIT_MANIFEST_DIR=..\results\split_manifests_grouped_v3
python train.py
```

Phase A regresses one averaged box. It is the baseline row, not the detector used in the desktop.

## Check a saved number

Open `results/final/final_numbers.json`. Every entry has `split`, `n`, `metric`, `seed`, and `source`. The comparison table is `results/final/main_comparison_table.csv`.
